import os
from typing import List, Dict
from app.services.embed import search
from app.services.llm import generate

PERSONA_PATH = os.path.join("app", "resources", "persona.md")
with open(PERSONA_PATH, "r", encoding="utf-8") as f:
    _persona = f.read().strip()

TEMPLATE = """You are JeevAI.

Persona:
{persona}

Context (evidence from vetted sources):
{context}

User:
{user}

Instructions:
1) Use the context first. If uncertain, say what you don't know.
2) Offer supportive, non-judgmental, practical coping steps.
3) Encourage professional help; do NOT diagnose.
4) Keep it concise. End with 1–3 actionable next steps.
"""

def build_context(chunks: List[Dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        lines.append(f"[{i}] {c['title']} :: {c['text'][:700]}")  # trim for token budget
    return "\n\n".join(lines)

def answer(user_msg: str, top_k: int = 5) -> tuple[str, List[Dict]]:
    hits = search(user_msg, top_k=top_k)
    prompt = TEMPLATE.format(
        persona=_persona,
        context=build_context(hits) if hits else "(no context)",
        user=user_msg
    )
    reply = generate(prompt)
    return reply, hits