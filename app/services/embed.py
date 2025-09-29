import os
import faiss
import json
import numpy as np
from typing import List, Tuple, Dict
from sentence_transformers import SentenceTransformer

INDEX_DIR = os.path.join("app", "data", "index")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH  = os.path.join(INDEX_DIR, "metadata.json")
EMBEDDING_MODEL_NAME = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_model = None
_index = None
_meta  = None

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model

def load_index() -> Tuple[faiss.IndexFlatIP, List[Dict]]:
    global _index, _meta
    if _index is None:
        if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
            raise RuntimeError("Index not found. Run scripts/ingest.py first to build the FAISS index.")
        _index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            _meta = json.load(f)
    return _index, _meta

def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_model()
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(emb, dtype="float32")

def search(query: str, top_k: int = 5) -> List[Dict]:
    index, meta = load_index()
    q_emb = embed_texts([query])
    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        m = meta[idx]
        results.append({
            "source_id": str(idx),
            "title": m["title"],
            "path": m["path"],
            "text": m["text"],
            "score": float(score),
        })
    return results