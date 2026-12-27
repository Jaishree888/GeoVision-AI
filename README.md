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

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-16A34A?style=for-the-badge&logo=streamlit&logoColor=white)](https://geovision-ai-jaishree.streamlit.app/)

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

> **Try it without a GPU or API key.** The CPU demo opens with real saved predictions and searches the included paper.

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
    G -->|"Generation disabled"| O["Retrieval-only result"]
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

## 🚀 Quick start

For Streamlit Community Cloud, select the branch containing the nine authorized files, choose `app.py` and Python 3.12, and leave secrets and provider variables unset. The root `requirements.txt` supplies the CPU dependencies.

To run the same demo locally in a clean environment, use

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Public demo

Select one of four saved LoveDA validation images. Each NPZ bundle in `examples/` has matching JSON metadata. Explore masks, overlays and confidence maps or export class statistics as CSV. Pixel shares describe predictions, not surveyed area. Max-softmax scores are uncalibrated.

- With image statistics enabled, ask “Which land-cover class occupies the largest predicted pixel percentage in this image?” Supported questions use deterministic calculations marked [M].
- Ask “How does the CNN-to-Mamba bridge work?” to retrieve passages and page numbers from `knowledge/CNV-MUNet-paper.pdf`. Hybrid search combines TF-IDF and BM25.
- The public demo has no uploads, live inference, semantic model downloads, key entry or LLM generation. It runs independently of FastAPI and Ollama.

### Local Ollama

Run Ollama locally, pull the model with `ollama pull qwen2.5:3b`, and put these settings in an untracked root `.env` file. Restart the app or API.

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=qwen2.5:3b
```

The OpenAI SDK connects to local Ollama without a paid key. Generation uses the question, retrieved text and optional image statistics. The RGB image stays out of the prompt. Direct image calculations bypass generation. Cloud hosting cannot reach Ollama on a visitor’s computer.

A local `.env` file also exposes the synthetic demo, optional provider settings and advanced controls. Semantic retrieval requires `requirements-semantic.txt`. Live inference requires CUDA, `requirements-vision.txt` and trusted local weights at `checkpoints/best_model.pth`. Keep weights, credentials, private configuration and additional data out of Git.

### Local FastAPI

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn api:app --reload
```

Open [interactive API docs](http://127.0.0.1:8000/docs). The API uses offline search and supports local Ollama generation.

| Method and path | Purpose |
| --- | --- |
| GET `/health` | Check service health |
| GET `/examples` | List saved IDs |
| GET `/examples/{id}` | Read a saved prediction and statistics |
| POST `/ask` | Send JSON such as `{"question":"What is SS2D?","example_id":"example_1","mode":"hybrid","k":5}`. Only the question is required. |
| POST `/segment` | Submit multipart `file` with optional query flag `tta=true`. Requires local weights and CUDA. |

## Testing

**42 tests passed** on Python 3.12. With the API dependencies installed, run the suite and optional offline benchmark.

```bash
python -m unittest discover -s tests -v
python evaluate.py --backend offline --k 5
```

The tests use saved assets and mocks for external integrations. They do not establish live Ollama quality or verify GPU inference.

## 👩‍💻 Research & project credits

GeoVision AI is a portfolio application by **Jaishree Jaiswal**, building on the collaborative CNV-MUNet research by **Mainak Bandyopadhyay, Jaishree Jaiswal and Sanya Bharti**.

Research: *CNV-MUNet: A Hybrid Pretrained ConvNeXt and Vision Mamba Architecture for Aerial Semantic Segmentation.*

### LoveDA attribution and terms

Junjue Wang, Zhuo Zheng, Ailong Ma, Xiaoyan Lu and Yanfei Zhong. *LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation*, NeurIPS 2021.

LoveDA data and copyright belong to RSIDEA, Wuhan University. The [LoveDA license notice](https://github.com/Junjue-Wang/LoveDA#license) limits images and annotations to academic use and prohibits commercial use. [Google Earth usage terms](https://about.google/brand-resource-center/products-and-services/geo-guidelines/) also apply. Permission to share the four validation examples and CNV-MUNet paper grants no additional rights to the underlying material.
