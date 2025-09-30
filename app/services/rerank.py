from typing import List, Dict
from sentence_transformers import CrossEncoder

# Lightweight, fast reranker
_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

def rerank(query: str, hits: List[Dict], top_k: int = 4) -> List[Dict]:
    if not hits:
        return []
    re = get_reranker()
    pairs = [(query, h["text"]) for h in hits]
    scores = re.predict(pairs)
    for h, s in zip(hits, scores):
        h["re_score"] = float(s)
    hits = sorted(hits, key=lambda x: x["re_score"], reverse=True)[:top_k]
    return hits