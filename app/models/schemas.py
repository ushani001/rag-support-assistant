from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class Citation(BaseModel):
    source_file: str
    section_heading: str
    cited_text: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
