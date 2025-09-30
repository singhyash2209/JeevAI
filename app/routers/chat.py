from fastapi import APIRouter
from app.models.schemas import ChatRequest, ChatResponse, Source
from app.services.safety import detect_red_flags, helpline_banner
from app.services.rag import answer
import logging

router = APIRouter(prefix="/api")

# --- Emotion model: load lazily and tolerate failures ---
_emotions_pipe = None
_emotions_error = None

def get_emotions():
    global _emotions_pipe, _emotions_error
    if _emotions_pipe is None and _emotions_error is None:
        try:
            from transformers import pipeline
            _emotions_pipe = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                return_all_scores=True,
            )
        except Exception as e:
            _emotions_error = f"emotion_model_unavailable: {e}"
            logging.exception(_emotions_error)
    return _emotions_pipe

def detect_emotions(text: str):
    pipe = get_emotions()
    if pipe is None:
        return []
    try:
        scores = pipe(text)[0]
        top = sorted(scores, key=lambda x: x["score"], reverse=True)[:2]
        return [t["label"] for t in top]
    except Exception as e:
        logging.exception(f"emotion_inference_failed: {e}")
        return []

@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Robust handler:
    - crisis flags short-circuit to helplines
    - retrieval+generation wrapped in try/except
    - emotions are best-effort
    """
    try:
        # 1) Safety first
        flags = detect_red_flags(req.message or "")
        if flags:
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

        # 2) RAG (best effort)
        try:
            reply, hits = answer(req.message, top_k=req.top_k)
        except Exception as e:
            logging.exception(f"rag_failed: {e}")
            # Minimal fallback reply
            reply = (
                "I’m here with you. I couldn’t reach my knowledge base just now, "
                "so I’ll share general coping ideas:\n\n"
                "• Slow, even breaths for 60–90 seconds\n"
                "• Name 3 things you can see/hear/feel (grounding)\n"
                "• Write one small next step you can take\n\n"
                "If this keeps happening, please try again in a moment."
            )
            hits = []

        # 3) Emotions (best effort)
        emo = detect_emotions(req.message or "")

        return ChatResponse(
            reply=reply,
            emotions=emo,
            red_flags=[],
            sources=[Source(source_id=h.get("source_id",""), title=h.get("title",""), path=h.get("path",""), score=float(h.get("score",0.0))) for h in hits]
        )

    except Exception as e:
        # Final catch-all so API never 500s
        logging.exception(f"chat_handler_failed: {e}")
        return ChatResponse(
            reply=(
                "I’m here with you. Something unexpected went wrong on my side.\n"
                "Try again in a moment. If you’re in danger, please use local emergency services."
            ),
            emotions=[],
            red_flags=[],
            sources=[]
        )