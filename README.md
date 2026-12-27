<div align="center">

# 🛰️ GeoVision AI

### From aerial imagery to explainable land-cover intelligence

**CNV-MUNet · Semantic Segmentation · Hybrid Retrieval · Evidence-Grounded Q&A**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LoveDA](https://img.shields.io/badge/LoveDA-7%20Classes-16A34A?style=for-the-badge)
![RAG](https://img.shields.io/badge/RAG-Hybrid%20Retrieval-7C3AED?style=for-the-badge)
![FAISS](https://img.shields.io/badge/FAISS-Optional%20Semantic%20Search-0891B2?style=for-the-badge)

[**Overview**](#-overview) · [**Architecture**](#-system-architecture) · [**Results**](#-model-performance) · [**Get started**](#-quick-start) · [**Evaluation**](#-retrieval-evaluation)

</div>

---

## 🌍 Overview

GeoVision AI transforms aerial images into interpretable land-cover predictions and provides a research assistant that retrieves relevant evidence from technical documents.

This project extends **CNV-MUNet: A Hybrid Pretrained ConvNeXt and Vision Mamba Architecture for Aerial Semantic Segmentation**, a research collaboration, into an interactive application. The original segmentation architecture is retained; hybrid retrieval and optional LLM-based question answering form a separate explanation layer.

Instead of stopping at a segmentation mask, GeoVision AI enables users to explore **what the model predicts, how much of each land-cover class is present, where predictions are uncertain, and what the research literature says about the model**.

| 🛰️ Computer vision | 📚 Retrieval & generation | 📊 Analytics |
| :--- | :--- | :--- |
| Seven-class land-cover segmentation | PDF ingestion and page-level citations | Color-coded masks and overlays |
| ConvNeXt-Tiny + Vision Mamba | TF-IDF, BM25 and optional FAISS | Per-class pixel proportions |
| Precomputed or CUDA-based inference | Reciprocal rank fusion | Confidence maps and CSV export |
| Multi-scale feature extraction | Optional LLM-generated explanations | Training and retrieval evaluation |

> **Try it without a GPU or API key.** The public source supports a synthetic image-analysis demo and local text retrieval from PDFs you provide. Real saved predictions, trained weights and the research PDF are separate private assets.

---

## 🧭 System architecture

```mermaid
flowchart TD
    A["RGB aerial image"] --> B["CNV-MUNet<br/>Semantic segmentation"]
    B --> C["Class mask + overlay"]
    B --> D["Pixel statistics + confidence"]
    Q["User question"] --> R["Hybrid retrieval"]
    P["Research PDFs"] --> I["Page-aware chunks"]
    I --> R
    R --> E["Ranked evidence passages"]
    E --> G["Evidence assembly"]
    D -->|"Optional image context"| G
    Q --> G
    G --> L["Optional LLM generation"]
    L --> V["Citation-ID validation"]
    G -->|"No API key"| O["Retrieval-only result"]
    C --> U["Streamlit dashboard"]
    D --> U
    V --> U
    O --> U

    classDef input fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E,stroke-width:2px;
    classDef vision fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:2px;
    classDef retrieval fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef ai fill:#FFEDD5,stroke:#EA580C,color:#7C2D12,stroke-width:2px;
    classDef output fill:#CCFBF1,stroke:#0D9488,color:#134E4A,stroke-width:2px;
    class A,Q,P input;
    class B,C,D vision;
    class I,R,E retrieval;
    class G,L,V,O ai;
    class U output;
```

The two pipelines are independent: **vision produces predictions**, while **retrieval supplies evidence for explanations**. RAG does not modify the segmentation mask or improve its measured mIoU.

---

## 🧠 CNV-MUNet architecture

The model combines ConvNeXt's local feature extraction with Vision Mamba's state-space processing to capture spatial context across multiple resolutions.

```mermaid
flowchart TD
    X["RGB input<br/>3 × 512 × 512"] --> CNN["Pretrained ConvNeXt-Tiny"]
    CNN --> C0["C0<br/>96 × 128 × 128"]
    CNN --> C1["C1<br/>192 × 64 × 64"]
    CNN --> C2["C2<br/>384 × 32 × 32"]
    CNN --> C3["C3<br/>768 × 16 × 16"]

    C0 --> B0["CNN-to-Mamba bridge"]
    C1 --> B1["CNN-to-Mamba bridge"]
    C2 --> B2["CNN-to-Mamba bridge"]
    C3 --> B3["CNN-to-Mamba bridge"]

    B0 --> S0["Windowed SS2D<br/>128 × 128"]
    B1 --> S1["Windowed SS2D<br/>64 × 64"]
    B2 --> S2["Global SS2D<br/>32 × 32"]
    B3 --> S3["Global SS2D<br/>16 × 16"]

    S3 --> BT["CrossScan BiMamba<br/>Row + column processing"]
    BT --> D2["PatchExpand + Mamba<br/>32 × 32"]
    S2 -. "Skip" .-> D2
    D2 --> D1["PatchExpand + Mamba<br/>64 × 64"]
    S1 -. "Skip" .-> D1
    D1 --> D0["PatchExpand + Mamba<br/>128 × 128"]
    S0 -. "Skip" .-> D0
    D0 --> H["Segmentation head<br/>7 × 512 × 512"]
    H --> Y["Per-pixel class prediction"]

    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A;
    classDef green fill:#DCFCE7,stroke:#16A34A,color:#14532D;
    classDef purple fill:#F3E8FF,stroke:#9333EA,color:#581C87;
    classDef amber fill:#FEF3C7,stroke:#D97706,color:#78350F;
    classDef pink fill:#FCE7F3,stroke:#DB2777,color:#831843;
    classDef teal fill:#CCFBF1,stroke:#0D9488,color:#134E4A;
    class X,CNN,C0,C1,C2,C3 blue;
    class B0,B1,B2,B3 green;
    class S0,S1,S2,S3 purple;
    class BT amber;
    class D2,D1,D0 pink;
    class H,Y teal;
```

*High-level view of the seven-class LoveDA configuration. The bridge projects each scale to 96-dimensional tokens; the decoder uses gated bidirectional Mamba blocks with skip fusion.*

| Component | Purpose |
| :--- | :--- |
| **ConvNeXt-Tiny** | Extracts hierarchical spatial features at four resolutions. |
| **CNN-to-Mamba bridge** | Depthwise and pointwise convolutions, flattening and normalization convert CNN features to tokens. |
| **Windowed / global SS2D** | Models spatial dependencies with four-direction scanning; windowed processing is used at high resolutions. |
| **CrossScan bottleneck** | Processes the deepest features along rows and columns and fuses them. |
| **Mamba decoder** | Upsamples features and combines encoder skip connections to recover spatial detail. |
| **Final head** | Produces seven logits per pixel. |

### 🗺️ Land-cover classes

| ![Background](https://img.shields.io/badge/Background-000000?style=flat-square) | ![Building](https://img.shields.io/badge/Building-FF0000?style=flat-square) | ![Road](https://img.shields.io/badge/Road-FFFF00?style=flat-square) | ![Water](https://img.shields.io/badge/Water-0000FF?style=flat-square) |
| :---: | :---: | :---: | :---: |
| ![Barren](https://img.shields.io/badge/Barren-9F81B7?style=flat-square) | ![Forest](https://img.shields.io/badge/Forest-00FF00?style=flat-square) | ![Agricultural](https://img.shields.io/badge/Agricultural-FFC380?style=flat-square) | **7 classes** |

---

## 📚 Hybrid retrieval & RAG

GeoVision AI combines complementary search strategies so that a query can benefit from both exact technical terminology and, with the optional semantic backend, contextual similarity.

```mermaid
flowchart TD
    P["Authorized research PDF"] --> CH["Page-aware text chunks<br/>180 words · 40 overlap"]
    CH --> V["Vector index<br/>TF-IDF offline OR<br/>MiniLM embeddings + FAISS"]
    CH --> K["BM25 keyword index"]
    Q["Question"] --> V
    Q --> K
    V --> F["Reciprocal rank fusion"]
    K --> F
    F --> T["Top-k passages<br/>PDF page references"]
    T --> C["Context + question"]
    M["Optional image statistics"] --> C
    C --> A{"LLM configured?"}
    A -->|"Yes"| L["Answer + citations<br/>Citation-ID validation"]
    A -->|"No"| R["Retrieved evidence<br/>No API requests"]

    classDef input fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E;
    classDef embedding fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95;
    classDef keyword fill:#FCE7F3,stroke:#DB2777,color:#831843;
    classDef fusion fill:#FEF3C7,stroke:#D97706,color:#78350F;
    classDef evidence fill:#DCFCE7,stroke:#16A34A,color:#14532D;
    class P,Q,CH,M input;
    class V embedding;
    class K keyword;
    class F,T fusion;
    class C,A,L,R evidence;
```

| Retrieval mode | How it works |
| :--- | :--- |
| **Vector** | TF-IDF similarity offline, or normalized MiniLM embeddings + FAISS with the semantic backend. |
| **BM25** | Keyword ranking, useful for exact terms such as SS2D, ConvNeXt and mIoU. |
| **Hybrid** | Reciprocal rank fusion combines both ranked lists without comparing raw scores directly. |

**Grounding measures:** page-level document citations, optional image-statistics evidence, explicit abstention when evidence is insufficient, and citation-ID validation. Valid citation IDs do not alone prove that every generated claim is faithful.

---

## 📈 Model performance

<div align="center">

![mIoU](https://img.shields.io/badge/Validation%20mIoU-49.82%25-16A34A?style=for-the-badge)
![Accuracy](https://img.shields.io/badge/Pixel%20accuracy-69.31%25-2563EB?style=for-the-badge)
![Epochs](https://img.shields.io/badge/Training-3%20epochs-EA580C?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Validation%20images-1669-7C3AED?style=for-the-badge)

</div>

Results from the **fresh LoveDA retraining run for GeoVision AI**, measured on its full validation split, with void pixels ignored and no test-time augmentation.

```mermaid
flowchart LR
    E1["Epoch 1<br/>mIoU 39.66%<br/>Accuracy 59.00%"] --> E2["Epoch 2<br/>mIoU 46.32%<br/>Accuracy 63.74%"]
    E2 --> E3["Epoch 3 · Best<br/>mIoU 49.82%<br/>Accuracy 69.31%"]
    classDef first fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A;
    classDef second fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95;
    classDef best fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:3px;
    class E1 first;
    class E2 second;
    class E3 best;
```

| Epoch | Training mIoU | Validation mIoU | Validation accuracy |
| :---: | ---: | ---: | ---: |
| 1 | 30.51% | 39.66% | 59.00% |
| 2 | 45.08% | 46.32% | 63.74% |
| **3** | **51.46%** | **49.82%** | **69.31%** |

### Per-class IoU · Epoch 3

| Land cover | IoU | Visual comparison (0–100%) |
| :--- | ---: | :--- |
| Background | 50.43% | ![50.43%](https://img.shields.io/badge/50.43%25-475569?style=flat-square) `██████████░░░░░░░░░░` |
| Building | 58.98% | ![58.98%](https://img.shields.io/badge/58.98%25-DC2626?style=flat-square) `████████████░░░░░░░░` |
| Road | 52.74% | ![52.74%](https://img.shields.io/badge/52.74%25-CA8A04?style=flat-square) `███████████░░░░░░░░░` |
| Water | 67.59% | ![67.59%](https://img.shields.io/badge/67.59%25-2563EB?style=flat-square) `██████████████░░░░░░` |
| Barren | 20.92% | ![20.92%](https://img.shields.io/badge/20.92%25-9333EA?style=flat-square) `████░░░░░░░░░░░░░░░░` |
| Forest | 40.13% | ![40.13%](https://img.shields.io/badge/40.13%25-16A34A?style=flat-square) `████████░░░░░░░░░░░░` |
| Agricultural | 57.93% | ![57.93%](https://img.shields.io/badge/57.93%25-EA580C?style=flat-square) `████████████░░░░░░░░` |

Source: [checkpoint training metrics](checkpoints/metrics.json).

> The original research paper reports results from earlier experiments. The numbers above are from the application's new three-epoch checkpoint, not a reproduction of the paper's final performance.

---

## 🔎 Retrieval evaluation

The offline backend was evaluated on **10 manually labeled research questions**, retrieving the top five passages from the research paper.

| Strategy (offline backend) | Hit@5 | Page recall@5 | MRR |
| :--- | ---: | ---: | ---: |
| TF-IDF | 100% | 95% | 0.8033 |
| BM25 | 100% | 95% | 0.8083 |
| **Hybrid (RRF)** | **100%** | **95%** | **0.8200** |

- **Hit@5:** fraction of queries with at least one relevant page retrieved.
- **Page recall@5:** coverage of relevant PDF pages.
- **MRR:** how early the first relevant chunk appears in the ranking.

[Evaluation report](evaluation/offline-results.json) · [Per-question results](evaluation/offline-per-question.csv) · [Benchmark questions](evaluation/questions.json)

This small, retrieval-only benchmark is a smoke test, not statistical evidence of superiority. Learned semantic retrieval and generated-answer quality have not yet been measured.

---

## 🖥️ Application modes

| Mode | GPU required? | What to expect |
| :--- | :---: | :--- |
| **Synthetic demo** | No | Explore the dashboard with explicitly synthetic data. No trained model is used. |
| **Saved CNV-MUNet predictions** | No | Inspect actual precomputed LoveDA validation predictions when the private example bundles are supplied. |
| **Real LoveDA checkpoint** | Yes | Upload an RGB image for new inference using the compatible trained checkpoint and CUDA environment. |

The dashboard includes image analysis, a question-and-answer workspace and model evaluation.

Example questions to try with an appropriate research PDF:

- How does the CNN-to-Mamba bridge work?
- Why does CNV-MUNet use windowed SS2D at higher resolutions?
- What are the reported LoveDA and Potsdam results?
- Which predicted land-cover class occupies the largest pixel proportion in the selected image?

---

## 🚀 Quick start

### 1 · Clone and install

Use **Python 3.11 or 3.12** and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Jaishree888/GeoVision-AI.git
cd GeoVision-AI
uv venv --python 3.11
uv pip install -r requirements.txt
uv run --no-project streamlit run app.py
```

Open `http://localhost:8501` in your browser. On a fresh public clone, select **Synthetic demo** in the sidebar: the default saved-prediction mode needs locally supplied examples.

### 2 · Enable document retrieval (no API key required)

1. Create a `knowledge/` folder in the project root.
2. Add a text-based PDF you have permission to use.
3. Restart the app if necessary, select **Offline (TF-IDF)** and **Hybrid**, then ask a question in **Ask GeoVision**.

Without an LLM key, the app retrieves and displays evidence rather than generating answers. No paid API is needed for this mode.

### 3 · Optional: semantic embeddings

```bash
uv pip install -r requirements-semantic.txt
```

Restart the app and choose **Sentence Transformers + FAISS**. The first run requires downloading the embedding model (`all-MiniLM-L6-v2`). If initialization fails, use the offline backend.

### 4 · Optional: generated answers

Copy `.env.example` to `.env` and configure:

```dotenv
OPENAI_API_KEY=your_own_api_key
OPENAI_MODEL=gpt-4.1-mini
```

Remote generation uses your API credits. Never commit your real key. With generation enabled, the question, retrieved text and selected statistics are sent to the configured provider; the image itself is not sent.

<details>
<summary><b>⚙️ Enable actual trained-model inference</b></summary>

The Mamba architecture requires a compatible NVIDIA CUDA environment with the relevant custom kernels. Linux/WSL2 or the known-good Kaggle training environment is recommended; CPU-only Windows is suitable for the synthetic and saved-example modes instead.

1. Supply the trusted LoveDA checkpoint at `checkpoints/best_model.pth`.
2. Supply its matching `checkpoints/model_config.json`. Use the seven-class model configuration, not Potsdam weights.
3. Install CUDA-compatible PyTorch and matching dependencies from the training environment:

   ```bash
   python -m pip install -r requirements-vision.txt
   python -m pip install causal-conv1d --no-build-isolation
   python -m pip install mamba-ssm --no-build-isolation
   ```

4. Launch Streamlit from that environment, select **Real LoveDA checkpoint**, upload an image and run segmentation.

The checkpoint loading path uses strict state-dictionary matching and restricted weights-only loading. Only use trusted model artifacts. Live CUDA inference in the app has not yet been verified.

To use saved predictions instead, place authorized matching `example_*.npz` and `example_*.json` bundles in `examples/`. This requires no GPU.

</details>

---

## 🗂️ Repository structure

```text
GeoVision-AI/
├── app.py                       # Streamlit dashboard
├── geovision/
│   ├── model.py                 # CNV-MUNet model architecture
│   ├── vision.py                # Inference, masks and statistics
│   ├── retrieval.py             # PDF ingestion, search and rank fusion
│   └── assistant.py             # Grounded answers and citation checks
├── checkpoints/
│   ├── metrics.json             # Measured training results
│   └── model_config.example.json
├── evaluation/
│   ├── questions.json           # Hand-labeled retrieval queries
│   ├── offline-results.json
│   └── offline-per-question.csv
├── tests/
│   └── test_project.py
├── evaluate.py                  # Retrieval benchmark
├── evaluate_answers.py          # Optional answer review
├── requirements.txt
├── requirements-semantic.txt
├── requirements-vision.txt
└── .env.example
```

The public source excludes trained weights, private PDFs, real validation examples and credentials. These exclusions are intentional.

## 🧪 Testing

```bash
uv run --no-project python -m unittest discover -s tests -v
uv run --no-project python evaluate.py --backend offline --k 5
```

The full local suite passed **17 tests** with the original private assets available. Tests that require those assets and the original paper-specific retrieval benchmark need the matching local PDF and/or example bundles; they cannot all be reproduced from source alone. Optional semantic retrieval and live LLM generation are not verified end to end.

## 🛠️ Technology stack

| Layer | Technologies |
| :--- | :--- |
| Deep learning | PyTorch, timm, ConvNeXt, Vision Mamba, CUDA |
| Document processing | PyPDF, page-aware overlapping chunks |
| Retrieval | scikit-learn, TF-IDF, BM25, Sentence Transformers, FAISS, RRF |
| Generation | OpenAI SDK (optional) |
| Interface & analysis | Streamlit, NumPy, Pandas, Pillow |
| Training & development | Kaggle, Python, Git, uv |

## 🎯 Scope & limitations

- Segmentation predictions and pixel proportions are not verified geographic measurements.
- Max-softmax confidence is **not calibrated accuracy**.
- RAG provides evidence for explanations, not better segmentation performance.
- Full checkpoint inference in the application, learned semantic search and live LLM generation still require end-to-end verification.
- The project intentionally focuses on the research-to-app workflow rather than advanced GIS, deployment infrastructure or authentication.

## 👩‍💻 Research & project credits

GeoVision AI is a portfolio application by **Jaishree Jaiswal**, building on the collaborative CNV-MUNet research by **Mainak Bandyopadhyay, Jaishree Jaiswal and Sanya Bharti**.

Research: *CNV-MUNet: A Hybrid Pretrained ConvNeXt and Vision Mamba Architecture for Aerial Semantic Segmentation.*

The project uses the LoveDA dataset for its documented model training and validation. Research materials and data-derived artifacts are not redistributed in the public source unless authorized.

---

<div align="center">

**GeoVision AI**

Bridging aerial semantic segmentation and evidence-grounded AI assistance.

[GitHub repository](https://github.com/Jaishree888/GeoVision-AI)

</div>
