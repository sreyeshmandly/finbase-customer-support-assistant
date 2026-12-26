from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None

class SourceReference(BaseModel):
    document: str
    document_code: str
    section: str
    page: int

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    grounded: bool
    conversation_id: str
