import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

MODEL_NAME = os.getenv("HF_GENERATION_MODEL", "google/flan-t5-base")

_MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "320"))
_TEMPERATURE = float(os.getenv("GEN_TEMP", "0.7"))  # warmer, more human

_tokenizer = None
_model = None
_pipe = None

def get_pipe():
    global _pipe, _model, _tokenizer
    if _pipe is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        _pipe = pipeline(
            "text2text-generation",
            model=_model,
            tokenizer=_tokenizer,
        )
    return _pipe

def generate(prompt: str) -> str:
    pipe = get_pipe()
    out = pipe(
        prompt,
        max_new_tokens=_MAX_NEW_TOKENS,
        do_sample=True,        # ✅ turn on sampling
        temperature=_TEMPERATURE,
        top_p=0.9              # ✅ nucleus sampling
    )
    return out[0]["generated_text"].strip()