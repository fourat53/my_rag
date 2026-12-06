from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from models.request import LLMChatRequest
from services.mcp.config import get_settings
from services.mcp.errors import MCPUnavailableError
from services.mcp.library import LibraryDocument
from services.mcp.security import require_internal_user
from services.mcp.service import MCPApplicationService
from services.query.tool_loop import stream_chat_with_tools
from services.rag import build_rag_question, similarity_search

router = APIRouter(prefix="/llm", tags=["LLM Chat"])

STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
    "x-vercel-ai-ui-message-stream": "v1",
}


def get_service(request: Request) -> MCPApplicationService:
    service = getattr(request.app.state, "mcp_service", None)
    if service is None:
        raise MCPUnavailableError("MCP is not available.")
    return service


async def build_question(
    req: LLMChatRequest,
    attachments: list[LibraryDocument],
) -> str:
    if not attachments:
        return req.question
    results = await run_in_threadpool(
        similarity_search,
        req.question,
        k=req.top_k,
        index_ids=[document.index_id for document in attachments],
    )
    chunks = [content for content, _score in results]
    return build_rag_question(
        req.question,
        chunks,
        [document.file_name for document in attachments],
    )


@router.post("/chat")
async def chat_with_tools(
    req: LLMChatRequest,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> StreamingResponse:
    settings = get_settings()
    service = get_service(request)
    toolset = await service.build_chat_toolset(user_id, req.mcp_server_ids)
    attachments = await service.resolve_attached_documents(
        user_id,
        req.index_ids,
    )
    question = await build_question(req, attachments)
    stream = stream_chat_with_tools(
        toolset,
        provider=req.provider,
        model=req.model,
        base_url=req.base_url or "",
        api_key=req.api_key,
        question=question,
        history=[message.model_dump() for message in req.history],
        max_steps=settings.max_tool_steps,
        is_disconnected=request.is_disconnected,
    )
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers=STREAM_HEADERS,
    )
