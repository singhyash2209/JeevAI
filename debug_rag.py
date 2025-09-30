from app.services.embed import load_index, search
from app.services.rag import answer

_, meta = load_index()
print("Docs in index:", len(meta))

# ask for more than exist to prove it clamps
reply, hits = answer("test query about sleep and anxiety", top_k=3)
print("Returned hits:", len(hits))
print([h["title"] for h in hits])
print("\nReply:\n", reply[:600], "...")
