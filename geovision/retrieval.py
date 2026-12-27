"""Page-aware ingestion, dense retrieval, BM25 and reciprocal-rank fusion."""
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
def tokenize(text):
    return TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    number: int
    text: str

    @property
    def id(self):
        return f"{self.source}:p{self.page}:c{self.number}"


def read_documents(folder, size=180, overlap=40):
    """Keep chunks within page boundaries so citations remain inspectable."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk overlap must be smaller than a positive size.")
    from pypdf import PdfReader
    chunks = []
    for path in sorted(Path(folder).glob("*.pdf")):
        reader = PdfReader(path)
        for page, obj in enumerate(reader.pages, 1):
            words = (obj.extract_text() or "").split()
            start = 0
            while start < len(words):
                end = min(start + size, len(words))
                chunks.append(Chunk(path.name, page, 1 + start // (size-overlap), " ".join(words[start:end])))
                if end == len(words):
                    break
                start += size-overlap
    if not chunks:
        raise ValueError("No readable PDF text in knowledge/. Add text-based PDFs; scanned PDFs need OCR.")
    return chunks


class BM25:
    def __init__(self, texts, k1=1.5, b=.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs])
        self.avg = max(float(self.lengths.mean()), 1)
        self.k1, self.b = k1, b
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1+(len(self.docs)-n+.5)/(n+.5)) for t,n in df.items()}

    def scores(self, query):
        scores = np.zeros(len(self.docs))
        norm = self.k1*(1-self.b + self.b*self.lengths/self.avg)
        for term in set(tokenize(query)):
            tf = np.array([d[term] for d in self.docs])
            scores += self.idf.get(term,0)*tf*(self.k1+1)/(tf+norm)
        return scores


def reciprocal_rank_fusion(rankings, constant=60):
    scores = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1/(constant+rank)
    return sorted(scores, key=lambda idx: (-scores[idx], idx))


class Retriever:
    def __init__(self, chunks, backend="semantic", embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
        if not chunks:
            raise ValueError("Cannot index an empty corpus.")
        self.chunks = chunks
        self.backend = backend
        texts = [c.text for c in chunks]
        self.bm25 = BM25(texts)
        if backend == "semantic":
            import faiss
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(embedding_model, device="cpu")
            vectors = self.encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(np.ascontiguousarray(vectors))
        elif backend == "offline":
            # Explicit lexical fallback: no semantic embedding claim.
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.encoder = TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)
            self.index = self.encoder.fit_transform(texts)
        else:
            raise ValueError("Backend must be semantic or offline.")

    def _vector_rank(self, query, limit):
        if self.backend == "semantic":
            q = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
            scores, ids = self.index.search(np.ascontiguousarray(q), limit)
            return [int(i) for score,i in zip(scores[0],ids[0]) if i >= 0 and score > 0]
        scores = (self.index @ self.encoder.transform([query]).T).toarray().ravel()
        return [int(i) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]

    def search(self, query, mode="hybrid", k=5):
        if not query.strip() or k < 1:
            return []
        if mode not in {"vector","bm25","hybrid"}:
            raise ValueError("Unknown search mode.")
        limit = min(len(self.chunks), max(20, k*3))
        dense = self._vector_rank(query, limit) if mode != "bm25" else []
        sparse = []
        if mode != "vector":
            scores = self.bm25.scores(query)
            sparse = [int(i) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]
        ranking = dense if mode == "vector" else sparse if mode == "bm25" else reciprocal_rank_fusion([dense,sparse])
        return [self.chunks[i] for i in ranking[:k]]
