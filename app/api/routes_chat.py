from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.models.schemas import ChatRequest, ChatResponse, Citation
from app.rag.pipeline import answer_question
from app.rag.vectorstore import VectorStore

router = APIRouter()

# A single process-wide VectorStore: Chroma's persistent client is safe to
# reuse across requests and re-opening it per request would just add
# needless disk I/O.
_store = VectorStore()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    result = answer_question(request.message, store=_store)
    return ChatResponse(
        answer=result.answer,
        citations=[
            Citation(
                source_file=c.source_file,
                section_heading=c.section_heading,
                cited_text=c.cited_text,
            )
            for c in result.citations
        ],
    )


@router.post("/chat/stream")
def chat_stream(request: ChatRequest):
    async def event_generator():
        # The underlying Anthropic citations call isn't streamed token-by-token
        # here; we compute the full answer, then stream it out in word chunks
        # so the frontend still gets a live-typing effect, followed by a
        # final event carrying the citations. A true token-level stream would
        # swap this for `client.messages.stream(...)`.
        result = answer_question(request.message, store=_store)
        for word in result.answer.split(" "):
            yield {"event": "token", "data": word + " "}
        yield {
            "event": "citations",
            "data": ChatResponse(
                answer=result.answer,
                citations=[
                    Citation(
                        source_file=c.source_file,
                        section_heading=c.section_heading,
                        cited_text=c.cited_text,
                    )
                    for c in result.citations
                ],
            ).model_dump_json(),
        }

    return EventSourceResponse(event_generator())
