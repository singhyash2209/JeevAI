import os
from typing import List, Dict, Tuple
from app.services.embed import search, load_index
from app.services.llm import generate
from app.services.rerank import rerank

PERSONA_PATH = os.path.join("app", "resources", "persona.md")
with open(PERSONA_PATH, "r", encoding="utf-8") as f:
    _persona = f.read().strip()

TEMPLATE = """You are JeevAI, a warm mental health companion.
ROLE: empathetic, supportive, never diagnostic.
TASK: reply in simple, clear language with practical steps.
Always end with 3 next steps.

Evidence you can use:
{context}

User:
{user}

Reply format:
1) Acknowledgement
2) What I'm hearing
3) Guidance (with short technique names + [citations])
4) Next 3 steps
"""

def build_context(chunks: List[Dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        snippet = c['text'][:700].replace("\n", " ")
        lines.append(f"[{i}] {c['title']}: {snippet}")
    return "\n".join(lines)

def answer(user_msg: str, top_k: int = 5) -> Tuple[str, List[Dict]]:
    _, meta = load_index()
    max_docs = len(meta)
    if max_docs == 0:
        return "I couldn’t find anything in my knowledge base.", []

    requested = top_k * 2
    safe_k = min(requested, max_docs)

    raw_hits = search(user_msg, top_k=safe_k)
    if not raw_hits:
        return "I couldn’t find anything in my knowledge base.", []

    try:
        hits = rerank(user_msg, raw_hits, top_k=min(top_k, len(raw_hits)))
    except Exception:
        hits = raw_hits[:min(top_k, len(raw_hits))]

    prompt = TEMPLATE.format(
        persona=_persona,
        context=build_context(hits) if hits else "(no context found)",
        user=user_msg
    )
    reply = generate(prompt)
    return reply, hits