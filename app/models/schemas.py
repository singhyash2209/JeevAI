from pydantic import BaseModel, Field
from typing import List, Optional, Dict

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=2000)
    country_code: Optional[str] = Field(default=None, description="ISO country code for helplines, e.g., CA/US/IN")
    top_k: int = 5

class Source(BaseModel):
    source_id: str
    title: str
    path: str
    score: float

class ChatResponse(BaseModel):
    reply: str
    emotions: List[str]
    red_flags: List[str]
    sources: List[Source]