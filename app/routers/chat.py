from fastapi import APIRouter
from app.models.schemas import ChatRequest, ChatResponse, Source
from app.services.safety import detect_red_flags, helpline_banner
from app.services.rag import answer
from transformers import pipeline

# lightweight emotion classifier (downloads once)
_emotions = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", return_all_scores=True)

router = APIRouter(prefix="/api")

@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Detect red flags first
    flags = detect_red_flags(req.message)
    if flags:
        # Do not proceed with normal generation; return safety banner and a gentle nudge
        banner = helpline_banner(req.country_code)
        msg_lines = ["I’m really glad you reached out. Your safety matters more than anything right now.\n"]
        for b in banner:
            msg_lines.append(f"- **{b['label']}** — {b['message']}")
        msg_lines.append("\nI’m not a crisis service, but I want you to get immediate, real-world help.")
        return ChatResponse(
            reply="\n".join(msg_lines),
            emotions=["distress"],
            red_flags=flags,
            sources=[]
        )

    # RAG flow
    reply, hits = answer(req.message, top_k=req.top_k)

    # Emotions (top 2)
    scores = _emotions(req.message)[0]
    top = sorted(scores, key=lambda x: x["score"], reverse=True)[:2]
    emo = [t["label"] for t in top]

    return ChatResponse(
        reply=reply,
        emotions=emo,
        red_flags=[],
        sources=[Source(source_id=h["source_id"], title=h["title"], path=h["path"], score=h["score"]) for h in hits]
    )