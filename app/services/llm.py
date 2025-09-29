import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

MODEL_NAME = os.getenv("HF_GENERATION_MODEL", "google/flan-t5-base")
_max_new_tokens = 256

_tokenizer = None
_model = None
_pipe = None

def get_pipe():
    global _pipe, _model, _tokenizer
    if _pipe is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        _pipe = pipeline("text2text-generation", model=_model, tokenizer=_tokenizer)
    return _pipe

def generate(prompt: str) -> str:
    pipe = get_pipe()
    out = pipe(prompt, max_new_tokens=_max_new_tokens, temperature=0.2)
    return out[0]["generated_text"].strip()