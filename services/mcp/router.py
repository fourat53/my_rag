from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, status

from .errors import MCPUnavailableError
from .models import (
    MCPActivityListResponse,
    MCPApprovalDecisionRequest,
    MCPApprovalDecisionResponse,
    MCPConnectResponse,
    MCPExecutionListResponse,
    MCPOAuthCallbackRequest,
    MCPOAuthCallbackResponse,
    MCPPromptGetRequest,
    MCPPromptGetResponse,
    MCPPromptListResponse,
    MCPResourceListResponse,
    MCPResourceReadRequest,
    MCPResourceReadResponse,
    MCPResourceTemplateListResponse,
    MCPServerCreate,
    MCPServerListResponse,
    MCPServerSummary,
    MCPServerUpdate,
    MCPToolExecuteRequest,
    MCPToolExecuteResponse,
    MCPToolListResponse,
)
from .security import require_internal_user
from .service import MCPApplicationService

router = APIRouter(prefix="/mcp", tags=["MCP"])

ServerId = Annotated[str, Path(min_length=1, max_length=200)]
Limit = Annotated[int, Query(ge=1, le=200)]


def get_service(request: Request) -> MCPApplicationService:
    service = getattr(request.app.state, "mcp_service", None)
    if service is None:
        raise MCPUnavailableError("MCP is not available.")
    return service


@router.get("/servers", response_model=MCPServerListResponse)
async def list_servers(
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPServerListResponse:
    return await get_service(request).list_servers(user_id)


@router.post(
    "/servers",
    response_model=MCPServerSummary,
    status_code=status.HTTP_201_CREATED,
)
async def create_server(
    payload: MCPServerCreate,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPServerSummary:
    return await get_service(request).create_server(user_id, payload)


@router.patch("/servers/{server_id}", response_model=MCPServerSummary)
async def update_server(
    server_id: ServerId,
    payload: MCPServerUpdate,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPServerSummary:
    return await get_service(request).update_server(user_id, server_id, payload)


@router.delete("/servers/{server_id}")
async def delete_server(
    server_id: ServerId,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> dict[str, str]:
    await get_service(request).delete_server(user_id, server_id)
    return {"status": "deleted"}


@router.get("/servers/{server_id}/tools", response_model=MCPToolListResponse)
async def list_tools(
    server_id: ServerId,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPToolListResponse:
    return await get_service(request).list_tools(user_id, server_id)


@router.post("/servers/{server_id}/connect", response_model=MCPConnectResponse)
async def connect_server(
    server_id: ServerId,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPConnectResponse:
    return await get_service(request).connect(user_id, server_id)


@router.post("/tools/execute", response_model=MCPToolExecuteResponse)
async def execute_tool(
    payload: MCPToolExecuteRequest,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPToolExecuteResponse:
    return await get_service(request).execute_tool(
        user_id,
        payload.server_id,
        payload.tool,
        payload.arguments,
        payload.approval_id,
    )


@router.post(
    "/approvals/{approval_id}",
    response_model=MCPApprovalDecisionResponse,
)
async def decide_approval(
    approval_id: Annotated[str, Path(min_length=1, max_length=200)],
    payload: MCPApprovalDecisionRequest,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPApprovalDecisionResponse:
    return await get_service(request).decide_approval(
        user_id,
        approval_id,
        payload.approved,
    )


@router.get(
    "/servers/{server_id}/resources",
    response_model=MCPResourceListResponse,
)
async def list_resources(
    server_id: ServerId,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPResourceListResponse:
    return await get_service(request).list_resources(user_id, server_id)


@router.get(
    "/servers/{server_id}/resources/templates",
    response_model=MCPResourceTemplateListResponse,
)
async def list_resource_templates(
    server_id: ServerId,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPResourceTemplateListResponse:
    return await get_service(request).list_resource_templates(user_id, server_id)


@router.post("/resources/read", response_model=MCPResourceReadResponse)
async def read_resource(
    payload: MCPResourceReadRequest,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPResourceReadResponse:
    return await get_service(request).read_resource(
        user_id,
        payload.server_id,
        payload.uri,
    )


@router.get("/servers/{server_id}/prompts", response_model=MCPPromptListResponse)
async def list_prompts(
    server_id: ServerId,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPPromptListResponse:
    return await get_service(request).list_prompts(user_id, server_id)


@router.post("/prompts/get", response_model=MCPPromptGetResponse)
async def get_prompt(
    payload: MCPPromptGetRequest,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPPromptGetResponse:
    return await get_service(request).get_prompt(
        user_id,
        payload.server_id,
        payload.name,
        payload.arguments,
    )


@router.get("/executions", response_model=MCPExecutionListResponse)
async def list_executions(
    request: Request,
    limit: Limit = 50,
    user_id: str = Depends(require_internal_user),
) -> MCPExecutionListResponse:
    return await get_service(request).list_executions(user_id, limit)


@router.get("/activity", response_model=MCPActivityListResponse)
async def list_activity(
    request: Request,
    limit: Limit = 50,
    user_id: str = Depends(require_internal_user),
) -> MCPActivityListResponse:
    return await get_service(request).list_activity(user_id, limit)


@router.post(
    "/oauth/callback",
    response_model=MCPOAuthCallbackResponse,
)
async def oauth_callback(
    payload: MCPOAuthCallbackRequest,
    request: Request,
    user_id: str = Depends(require_internal_user),
) -> MCPOAuthCallbackResponse:
    await get_service(request).complete_oauth(
        user_id,
        payload.code,
        payload.state,
        payload.iss,
    )
    return MCPOAuthCallbackResponse(status="accepted")
