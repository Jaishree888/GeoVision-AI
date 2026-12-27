"""Run from the project root: streamlit run app.py"""
import os
import json
from pathlib import Path
import time
import pandas as pd
from PIL import Image
import streamlit as st
from dotenv import load_dotenv

from geovision.vision import demo_result, load_example, load_model, predict, CLASSES, PALETTE
from geovision.retrieval import read_documents, Retriever
from geovision.assistant import answer_question, image_answer, is_local_ollama

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="GeoVision AI", page_icon="🛰️", layout="wide")
st.title("GeoVision AI")
st.caption("CNV-MUNet • Aerial segmentation • Evidence-grounded research assistant")

@st.cache_resource(show_spinner=False)
def get_index(backend, signature):
    return Retriever(read_documents(ROOT / "knowledge"), backend=backend)

@st.cache_resource(show_spinner=False)
def get_model(checkpoint, config, signature):
    return load_model(checkpoint, config)

def signature(paths):
    return tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.is_file())

with st.sidebar:
    st.header("Workspace settings")
    local_ollama = is_local_ollama()
    local = local_ollama or (ROOT / ".env").is_file()
    vision_mode = "Saved CNV-MUNet predictions"
    backend = "offline"
    if local:
        vision_mode = st.radio("Image analysis", ["Saved CNV-MUNet predictions","Real LoveDA checkpoint","Synthetic demo"], help="Saved predictions are real precomputed validation examples; live inference requires CUDA.")
        backend = st.selectbox("Retrieval backend", ["offline","semantic"],
                           format_func=lambda x: "Offline (TF-IDF)" if x=="offline" else "Sentence Transformers + FAISS")
    search_mode = st.radio("Retrieval strategy", ["hybrid","vector","bm25"], format_func=str.title)
    k = st.slider("Passages", 1, 10, 5)
    if local_ollama:
        key = "ollama"
        llm_model = os.getenv("OPENAI_MODEL") or "qwen2.5:3b"
        st.success(f"Local Ollama · {llm_model}")
        st.caption("Answer generation: local model · no paid API key required.")
        st.caption("Question, retrieved text and selected statistics stay on your local Ollama server. The image is not sent.")
    elif local:
        key = st.text_input("OpenAI API key (optional)", type="password", help="Or use OPENAI_API_KEY in your local .env file.") or os.getenv("OPENAI_API_KEY")
        llm_model = os.getenv("OPENAI_MODEL","gpt-4.1-mini")
        st.caption(f"Answer generation: {llm_model if key else 'off · retrieval only'}")
        st.caption("With a key, the question, statistics and retrieved text go to the configured API provider; the image is not sent.")
    else:
        key = llm_model = None
        st.info("Public demo · CPU · retrieval only")
        st.caption("Search the paper with TF-IDF and BM25. Image answers use calculated pixel statistics. No LLM or live segmentation runs here.")
    st.divider()
    papers = sorted((ROOT/"knowledge").glob("*.pdf"))
    st.caption(f"Knowledge base: {len(papers)} PDF(s)")
    for p in papers:
        st.caption(p.name)

if st.session_state.get("vision_mode") != vision_mode:
    st.session_state["vision_mode"] = vision_mode
    st.session_state.pop("analysis", None)
    st.session_state.pop("last_upload", None)
    st.session_state.pop("answer", None)
    st.session_state.pop("selected_example", None)

seg_tab, ask_tab, metrics_tab = st.tabs(["Image analysis", "Ask GeoVision", "Model evaluation"])
with seg_tab:
    if vision_mode == "Saved CNV-MUNet predictions":
        st.success("Actual CNV-MUNet outputs — generated on Kaggle using the newly trained checkpoint. No live GPU inference is performed in this mode.")
        st.caption("LoveDA · RSIDEA, Wuhan University · [Academic use only, commercial use prohibited](https://github.com/Junjue-Wang/LoveDA#license)")
        paths = sorted((ROOT/"examples").glob("example_*.npz"))
        if not paths:
            st.warning("No saved predictions available. Use another mode or add the prediction examples.")
        else:
            selected = st.selectbox("Validation image", paths, format_func=lambda p: p.stem.replace("_"," ").title())
            if st.session_state.get("selected_example") != str(selected):
                st.session_state.pop("analysis",None)
                st.session_state.pop("answer",None)
                try:
                    st.session_state.analysis = load_example(selected)
                    st.session_state.selected_example = str(selected)
                except Exception as exc:
                    st.error(f"Could not load saved example: {exc}")
            if seg_saved := st.session_state.get("analysis"):
                st.caption(f'Input: {seg_saved.provenance["source_image"]} · Dataset-wide checkpoint mIoU: {seg_saved.provenance["checkpoint_validation_miou"]:.2%}')
    elif vision_mode == "Synthetic demo":
        st.info("Synthetic demonstration only. No trained model or real aerial image was used.")
        if "analysis" not in st.session_state:
            st.session_state.analysis = demo_result()
    else:
        checkpoint = ROOT/"checkpoints"/"best_model.pth"
        config = ROOT/"checkpoints"/"model_config.json"
        upload = st.file_uploader("Upload RGB aerial image", type=["png","jpg","jpeg","tif","tiff"])
        if upload is not None:
            import hashlib
            fingerprint = hashlib.sha256(upload.getvalue()).hexdigest()
        else:
            fingerprint = None
        if st.session_state.get("last_upload") != fingerprint:
            st.session_state.last_upload = fingerprint
            st.session_state.pop("analysis",None)
            st.session_state.pop("answer",None)
        if not checkpoint.exists():
            st.warning("Place the trusted LoveDA weights at checkpoints/best_model.pth. Saved predictions work without them.")
        tta = st.checkbox("Three-pass test-time augmentation (slower)")
        if st.button("Run segmentation", type="primary", disabled=upload is None or not checkpoint.exists()):
            st.session_state.pop("analysis",None)
            st.session_state.pop("answer",None)
            try:
                with st.spinner("Running CNV-MUNet on CUDA…"):
                    model = get_model(str(checkpoint), str(config) if config.exists() else None, signature([checkpoint,config]))
                    image = Image.open(upload)
                    st.session_state.analysis = predict(model,image,tta=tta)
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
    seg = st.session_state.get("analysis")
    if seg:
        data = seg.evidence()
        non_background = [s for s in data["class_statistics"] if s["class"] != "background"]
        dominant = max(non_background,key=lambda r:r["pixels"])
        a,b,c = st.columns(3)
        a.metric("Dominant non-background class", dominant["class"].title() if dominant["pixels"] else "None")
        b.metric("Mean max-softmax", f'{data["mean_max_softmax"]:.1%}')
        c.metric("Pixels below 0.60 confidence", f'{data["low_confidence_pixel_percent"]:.1f}%')
        cols = st.columns(4)
        for col, img, caption in zip(cols, [seg.image,seg.color_mask(),seg.overlay(),seg.uncertainty_map()],
                                     ["Synthetic schematic" if seg.demo else "RGB input (512×512)","Class mask","Overlay","Confidence (dark = lower)"]):
            col.image(img, caption=caption, width="stretch")
        legend = "  ".join(f'<span style="display:inline-block;margin-right:14px"><span style="color:rgb({r},{g},{b});font-size:20px">■</span> {name}</span>'
                         for name,(r,g,b) in zip(CLASSES,PALETTE))
        st.markdown(legend, unsafe_allow_html=True)
        st.caption("Predicted pixel proportions are not surveyed land area. Max-softmax is uncalibrated, not accuracy.")
        frame = pd.DataFrame(data["class_statistics"])
        l,r = st.columns([1,1])
        with l:
            st.subheader("Land-cover distribution")
            st.bar_chart(frame.set_index("class")["percent"])
        with r:
            st.subheader("Class statistics")
            st.dataframe(frame, hide_index=True, width="stretch")
        st.download_button("Export class statistics (CSV)", frame.to_csv(index=False), file_name="class_statistics.csv", mime="text/csv")
    else:
        st.caption("An image is not required for document-only research questions.")

with ask_tab:
    st.subheader("Ask a question about the model or land cover")
    seg = st.session_state.get("analysis")
    include_image = st.checkbox("Include current image statistics", value=True, disabled=seg is None)
    if seg and include_image:
        st.caption("Evidence includes " + ("synthetic demonstration data." if seg.demo else "the current predicted pixel statistics."))
    question = st.text_area("Question", placeholder="How does the CNN-to-Mamba bridge work?", height=95)
    if st.button("Retrieve and answer", type="primary", disabled=not question.strip()):
        st.session_state.pop("answer",None)
        try:
            with st.spinner("Retrieving evidence…"):
                started=time.perf_counter()
                stats = seg.evidence() if seg and include_image else None
                response = image_answer(question, stats)
                chunks = []
                retrieval_ms = None
                if response is None:
                    index = get_index(backend, signature(papers))
                    chunks = index.search(question, mode=search_mode, k=k)
                    retrieval_ms = (time.perf_counter() - started) * 1000
                    response = answer_question(question, chunks, stats, api_key=key, model=llm_model)
                st.session_state.answer=(question,response,chunks,retrieval_ms,stats,backend,search_mode)
        except Exception as exc:
            st.error(f"Couldn't complete the question: {exc}")
    if saved:=st.session_state.get("answer"):
        old_q,response,chunks,ms,stats,used_backend,used_mode=saved
        st.markdown("**Question:** " + old_q)
        if ms is not None:
            st.caption(f"{used_backend.title()} · {used_mode.title()} · {len(chunks)} passages · {ms:.0f} ms (includes cold indexing if applicable)")
        if response.insufficient:
            st.warning(response.text)
        else:
            st.markdown(response.text)
        uses_image = stats and "[M]" in response.text
        if uses_image or (response.generated and response.references):
            st.markdown("**Sources referenced**")
            if uses_image:
                st.write("[M] Image class statistics", stats.get("source", ""))
            for ref, chunk in response.references:
                st.write(f"[{ref}] {chunk.source}, PDF page {chunk.page}")
        if stats:
            with st.expander("Image evidence [M]"):
                st.json(stats)
        if ms is not None:
            st.subheader("Retrieved passages")
            for i,chunk in enumerate(chunks,1):
                with st.expander(f"[S{i}] {chunk.source} · PDF page {chunk.page} · chunk {chunk.number}"):
                    st.write(chunk.text)
            if not chunks:
                st.info("No passages matched this query. Rephrase or add relevant PDFs.")
            st.caption("Citation IDs are checked automatically; claim-level support still needs human verification.")

with metrics_tab:
    st.subheader("New CNV-MUNet training run")
    path = ROOT / "checkpoints" / "metrics.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        epochs = report["epochs"]
        best = next(e for e in epochs if e["epoch"] == report["best_epoch"])
        a,b,c=st.columns(3)
        a.metric("Best validation mIoU", f'{report["best_miou"]:.2%}')
        b.metric("Validation pixel accuracy", f'{best["val_accuracy"]:.2%}')
        c.metric("Best epoch", f'{best["epoch"]} / {len(epochs)}')
        st.caption(report["validation"] + " · Corrected official label mapping")
        st.line_chart(pd.DataFrame([{"epoch":e["epoch"],"Train mIoU (%)":100*e["train_miou"],
                                     "Validation mIoU (%)":100*e["val_miou"]} for e in epochs]).set_index("epoch"))
        st.subheader("Best checkpoint · per-class IoU")
        st.bar_chart(pd.DataFrame({"class":list(best["val_iou_per_class"]),
                                   "IoU (%)":[None if v is None else v*100 for v in best["val_iou_per_class"].values()]}).set_index("class"))
        st.caption("These metrics come from the supplied 3-epoch training log; not measured by the app. The historical paper result (55.22%) belongs to an earlier experimental setup and is not claimed for this checkpoint.")
        with st.expander("Model configuration"):
            st.json(report["model_config"])
    else:
        st.info("Add your training metrics.json to checkpoints/.")
