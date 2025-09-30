import os, json, numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import joblib

INDEX_DIR = os.path.join("app", "data", "index")
VEC_PATH  = os.path.join(INDEX_DIR, "embeddings.npy")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")
KNN_PATH  = os.path.join(INDEX_DIR, "knn.pkl")

EMBEDDING_MODEL_NAME = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_model: SentenceTransformer | None = None
_knn: NearestNeighbors | None = None
_meta: List[Dict] | None = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model

def load_index() -> Tuple[NearestNeighbors, List[Dict]]:
    """Loads KNN index and metadata built by scripts/ingest.py"""
    global _knn, _meta
    if _knn is None or _meta is None:
        if not (os.path.exists(KNN_PATH) and os.path.exists(META_PATH)):
            raise RuntimeError("Index not found. Run: python scripts\\ingest.py")
        _knn  = joblib.load(KNN_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            _meta = json.load(f)
    return _knn, _meta  # type: ignore

def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_model()
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb, dtype="float32")

def search(query: str, top_k: int = 5) -> List[Dict]:
    knn, meta = load_index()
    q_emb = embed_texts([query])

    # Cap neighbors safely
    n_samples_meta = len(meta)
    n_samples_fit = getattr(knn, "n_samples_fit_", n_samples_meta)
    safe_k = min(top_k, n_samples_meta, n_samples_fit)

    if safe_k <= 0:
        return []

    distances, indices = knn.kneighbors(q_emb, n_neighbors=safe_k, return_distance=True)

    results: List[Dict] = []
    for d, idx in zip(distances[0], indices[0]):
        m = meta[int(idx)]
        sim = float(1.0 - float(d))
        results.append({
            "source_id": str(idx),
            "title": m["title"],
            "path": m["path"],
            "text": m["text"],
            "score": sim
        })
    return results