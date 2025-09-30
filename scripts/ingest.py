import os, json, numpy as np
from typing import List, Dict
from tqdm import tqdm
from pypdf import PdfReader
from sklearn.neighbors import NearestNeighbors
import joblib

from app.services.embed import embed_texts, INDEX_DIR, META_PATH, VEC_PATH, KNN_PATH

CORPUS_DIR = os.path.join("app", "data", "corpus")

def load_pdf(path: str) -> str:
    text = []
    try:
        reader = PdfReader(path)
        for p in reader.pages:
            t = p.extract_text() or ""
            text.append(t.strip())
    except Exception as e:
        print(f"[WARN] Could not parse PDF {path}: {e}")
    return "\n".join(text)

def load_txt(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception as e:
        print(f"[WARN] Could not read TXT {path}: {e}")
        return ""

def chunk(text: str, max_chars: int = 1000, overlap: int = 150) -> List[str]:
    """
    Safe deterministic chunker that cannot loop forever, even on very small docs.
    """
    if not text:
        return []
    text = " ".join(text.split())  # collapse weird whitespace
    chunks: List[str] = []
    start = 0
    L = len(text)
    # Clamp overlap so it never exceeds max_chars-1
    overlap = max(0, min(overlap, max_chars - 1))
    while start < L:
        end = min(start + max_chars, L)
        seg = text[start:end].strip()
        if seg:
            chunks.append(seg)
        if end >= L:
            break
        # move start forward; never allow start >= end
        nxt = end - overlap
        if nxt <= start:
            nxt = end  # ensure progress
        start = nxt
    return chunks

def gather() -> List[Dict]:
    docs: List[Dict] = []
    if not os.path.isdir(CORPUS_DIR):
        os.makedirs(CORPUS_DIR, exist_ok=True)

    files = [fn for fn in os.listdir(CORPUS_DIR) if os.path.isfile(os.path.join(CORPUS_DIR, fn))]
    if not files:
        print(f"[ERROR] No files in {CORPUS_DIR}. Add PDFs/TXT/MD and re-run.")
        return docs

    for fn in files:
        path = os.path.join(CORPUS_DIR, fn)
        ext = os.path.splitext(fn)[1].lower()
        try:
            if ext == ".pdf":
                raw = load_pdf(path)
            elif ext in (".txt", ".md"):
                raw = load_txt(path)
            else:
                print(f"[SKIP] {fn} (unsupported extension)")
                continue

            cks = chunk(raw, max_chars=1000, overlap=150)
            if not cks:
                print(f"[WARN] No text found in {fn}, skipping.")
                continue

            for i, ck in enumerate(cks):
                docs.append({
                    "title": f"{fn} - chunk {i+1}",
                    "path": path.replace("\\", "/"),
                    "text": ck
                })

        except Exception as e:
            print(f"[WARN] Error reading {fn}: {e}")
            continue

    return docs

def main():
    os.makedirs(INDEX_DIR, exist_ok=True)
    docs = gather()
    if not docs:
        raise SystemExit("No valid documents found. Populate app/data/corpus and re-run.")

    texts = [d["text"] for d in docs]
    print(f"[INFO] Embedding {len(texts)} chunks...")
    emb = embed_texts(texts).astype("float32")

    print("[INFO] Training NearestNeighbors (cosine)...")
    knn = NearestNeighbors(metric="cosine")
    knn.fit(emb)

    print("[INFO] Saving index and metadata...")
    np.save(VEC_PATH, emb)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    joblib.dump(knn, KNN_PATH)

    print(f"[OK] Built KNN index with {emb.shape[0]} chunks")
    print(f" - embeddings: {VEC_PATH}")
    print(f" - metadata  : {META_PATH}")
    print(f" - knn model : {KNN_PATH}")

if __name__ == "__main__":
    main()