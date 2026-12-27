"""Local GeoVision HTTP interface. Run with python -m uvicorn api:app."""
import base64
from functools import cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from geovision import assistant, vision
from geovision.retrieval import Chunk, Retriever, read_documents

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
EXAMPLES = ROOT / "examples"
WEIGHTS = ROOT / "checkpoints" / "best_model.pth"
MAX_BYTES = 10 * 1024 * 1024
gpu_lock = Lock()
app = FastAPI(title="GeoVision AI")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    example_id: str | None = Field(None, pattern=r"^example_[A-Za-z0-9_-]+$", max_length=100)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    k: int = Field(default=5, ge=1, le=10, strict=True)


class Evidence(BaseModel):
    source: str
    provenance: dict | None
    size: list[int]
    class_statistics: list[dict]
    mean_max_softmax: float
    low_confidence_pixel_percent: float
    caveat: str


class Prediction(BaseModel):
    evidence: Evidence
    mask_png_base64: str


class Answer(BaseModel):
    text: str
    generated: bool
    insufficient: bool
    references: dict[str, Chunk]
    evidence: Evidence | None


def example_paths():
    return {p.stem: p for p in sorted(EXAMPLES.glob("example_*.npz"))
            if all(f.is_file() and not f.is_symlink() for f in (p, p.with_suffix(".json")))}


def saved(example_id):
    path = example_paths().get(example_id)
    if path is None:
        raise HTTPException(404, "Unknown example.")
    try:
        return vision.load_example(path)
    except Exception as exc:
        raise HTTPException(500, "Cannot load saved prediction.") from exc


def prediction(result):
    png = BytesIO()
    Image.fromarray(result.color_mask()).save(png, format="PNG")
    return Prediction(evidence=result.evidence(),
                      mask_png_base64=base64.b64encode(png.getvalue()).decode("ascii"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "assistant": "ollama" if assistant.is_local_ollama() else "retrieval"}


@app.get("/examples")
def examples() -> list[str]:
    return list(example_paths())


@app.get("/examples/{id}")
def example(id: str) -> Prediction:
    return prediction(saved(id))


@cache
def index():
    return Retriever(read_documents(ROOT / "knowledge"), backend="offline")


@app.post("/ask")
def ask(request: Question) -> Answer:
    stats = saved(request.example_id).evidence() if request.example_id else None
    result = assistant.image_answer(request.question, stats)
    if result is None:
        try:
            chunks = index().search(request.question, mode=request.mode, k=request.k)
        except Exception as exc:
            raise HTTPException(503, "Knowledge base unavailable.") from exc
        try:
            # No provider key is passed. Only configured local Ollama can generate.
            result = assistant.answer_question(request.question, chunks, stats)
        except Exception as exc:
            raise HTTPException(502, "Local assistant failed.") from exc
    return Answer(text=result.text, generated=result.generated, insufficient=result.insufficient,
                  references=dict(result.references), evidence=stats)


@cache
def model():
    config = WEIGHTS.with_name("model_config.json")
    return vision.load_model(WEIGHTS, config if config.is_file() else None)


def read_image(file):
    if file.content_type not in {"image/png", "image/jpeg", "image/tiff"}:
        raise HTTPException(415, "Expected PNG, JPEG or TIFF.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds 10 MiB.")
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "TIFF"]) as image:
            if image.width * image.height > 16_000_000:
                raise HTTPException(413, "Image exceeds 16 megapixels.")
            if image.get_format_mimetype() != file.content_type:
                raise HTTPException(415, "Image type does not match Content-Type.")
            image.load()
            return image.copy()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image too large.") from exc
    except (OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise HTTPException(400, "Invalid PNG, JPEG or TIFF image.") from exc


@app.post("/segment")
def segment(file: UploadFile, tta: bool = False) -> Prediction:
    """Run live inference with server-managed weights only."""
    image = read_image(file)
    with gpu_lock:
        try:
            result = vision.predict(model(), image, tta=tta)
        except Exception as exc:
            raise HTTPException(503, "Live inference requires compatible CUDA, vision dependencies "
                                "and a trusted checkpoint.") from exc
    return prediction(result)
