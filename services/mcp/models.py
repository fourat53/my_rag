from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from mcp import types
from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(UTC)


class MCPTransport(str, Enum):
    BUILTIN = "builtin"
    STREAMABLE_HTTP = "streamable_http"
    STDIO = "stdio"


class MCPAuthType(str, Enum):
    NONE = "none"
    OAUTH = "oauth"


class MCPFlowStatus(str, Enum):
    STARTING = "starting"
    AUTH_REQUIRED = "auth_required"
    COMPLETING = "completing"
    CONNECTED = "connected"
    FAILED = "failed"
    EXPIRED = "expired"


class MCPApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    USED = "used"


def _check_args(value: list[str]) -> list[str]:
    if any(len(item) > 1000 for item in value):
        raise ValueError("Each argument must be at most 1000 characters.")
    return value


def _check_string_map(value: dict[str, str]) -> dict[str, str]:
    if len(value) > 64:
        raise ValueError("At most 64 entries are allowed.")
    for key, item in value.items():
        if not key or len(key) > 200 or len(item) > 4000:
            raise ValueError("Invalid map entry.")
    return value


class MCPServerCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)
    transport: Literal["streamable_http", "stdio"]
    url: str | None = Field(default=None, max_length=2000)
    command: str | None = Field(default=None, max_length=500)
    args: list[str] = Field(default_factory=list, max_length=32)
    env: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    auth_type: MCPAuthType = MCPAuthType.NONE
    client_metadata_url: str | None = Field(default=None, max_length=2000)
    requires_approval: bool = False
    enabled: bool = True

    @field_validator("args")
    @classmethod
    def validate_args(cls, value: list[str]) -> list[str]:
        return _check_args(value)

    @field_validator("env", "headers")
    @classmethod
    def validate_string_map(cls, value: dict[str, str]) -> dict[str, str]:
        return _check_string_map(value)


class MCPServerUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)
    url: str | None = Field(default=None, max_length=2000)
    command: str | None = Field(default=None, max_length=500)
    args: list[str] | None = Field(default=None, max_length=32)
    env: dict[str, str] | None = None
    headers: dict[str, str] | None = None
    auth_type: MCPAuthType | None = None
    client_metadata_url: str | None = Field(default=None, max_length=2000)
    requires_approval: bool | None = None
    enabled: bool | None = None

    @field_validator("args")
    @classmethod
    def validate_args(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else _check_args(value)

    @field_validator("env", "headers")
    @classmethod
    def validate_string_map(
        cls, value: dict[str, str] | None
    ) -> dict[str, str] | None:
        return None if value is None else _check_string_map(value)


class MCPServerSummary(BaseModel):
    id: str
    name: str
    description: str | None = None
    transport: MCPTransport
    auth_type: MCPAuthType
    builtin: bool
    enabled: bool
    requires_approval: bool


class MCPServerListResponse(BaseModel):
    servers: list[MCPServerSummary]


class MCPToolSummary(BaseModel):
    name: str
    title: str | None = None
    description: str | None = None
    input_schema: dict[str, Any]
    annotations: dict[str, Any] | None = None


class MCPToolListResponse(BaseModel):
    server_id: str
    tools: list[MCPToolSummary]


class MCPConnectResponse(BaseModel):
    status: Literal["connected", "auth_required"]
    flow_id: str | None = None
    auth_url: str | None = None
    tools: list[MCPToolSummary] = Field(default_factory=list)


class MCPToolExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_id: str = Field(min_length=1, max_length=200)
    tool: str = Field(min_length=1, max_length=200)
    arguments: dict[str, Any] = Field(default_factory=dict)
    approval_id: str | None = Field(default=None, max_length=200)


class MCPToolExecuteResponse(BaseModel):
    status: Literal["completed"]
    execution_id: str
    server_id: str
    server_name: str
    tool: str
    output: str
    is_error: bool


class MCPApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool


class MCPApprovalDecisionResponse(BaseModel):
    approval_id: str
    status: str


class MCPOAuthCallbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=4000)
    state: str = Field(min_length=1, max_length=4000)
    iss: str | None = Field(default=None, max_length=2000)


class MCPOAuthCallbackResponse(BaseModel):
    status: Literal["accepted"]


class MCPResourceSummary(BaseModel):
    uri: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None


class MCPResourceListResponse(BaseModel):
    server_id: str
    resources: list[MCPResourceSummary]


class MCPResourceReadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_id: str = Field(min_length=1, max_length=200)
    uri: str = Field(min_length=1, max_length=4000)


class MCPResourceReadResponse(BaseModel):
    contents: list[dict[str, Any]]


class MCPResourceTemplateListResponse(BaseModel):
    server_id: str
    templates: list[dict[str, Any]]


class MCPPromptArgumentSummary(BaseModel):
    name: str
    description: str | None = None
    required: bool = False


class MCPPromptSummary(BaseModel):
    name: str
    title: str | None = None
    description: str | None = None
    arguments: list[MCPPromptArgumentSummary] = Field(default_factory=list)


class MCPPromptListResponse(BaseModel):
    server_id: str
    prompts: list[MCPPromptSummary]


class MCPPromptGetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)
    arguments: dict[str, str] = Field(default_factory=dict)


class MCPPromptGetResponse(BaseModel):
    description: str | None = None
    messages: list[dict[str, Any]]


class MCPExecutionSummary(BaseModel):
    id: str
    server_id: str
    server_name: str
    tool: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = None
    error: str | None = None


class MCPExecutionListResponse(BaseModel):
    executions: list[MCPExecutionSummary]


class MCPActivitySummary(BaseModel):
    id: str
    kind: str
    server_id: str | None = None
    server_name: str | None = None
    message: str
    created_at: datetime


class MCPActivityListResponse(BaseModel):
    activity: list[MCPActivitySummary]


@dataclass(frozen=True)
class MCPServerRecord:
    id: str
    user_id: str
    name: str
    description: str | None
    transport: MCPTransport
    url: str | None
    command: str | None
    args: list[str]
    env_encrypted: str | None
    headers_encrypted: str | None
    auth_type: MCPAuthType
    client_metadata_url: str | None
    requires_approval: bool
    enabled: bool
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ResolvedServer:
    id: str
    name: str
    description: str | None
    transport: MCPTransport
    url: str | None
    command: str | None
    args: list[str]
    env: dict[str, str]
    headers: dict[str, str]
    auth_type: MCPAuthType
    client_metadata_url: str | None
    requires_approval: bool
    enabled: bool
    builtin: bool


@dataclass(frozen=True)
class OAuthFlowRecord:
    flow_id: str
    user_id: str
    server_id: str
    status: MCPFlowStatus
    auth_url: str | None
    state: str | None
    authorization_code: str | None
    issuer: str | None
    error: str | None
    created_at: datetime
    expires_at: datetime


@dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    user_id: str
    server_id: str
    tool_name: str
    arguments: dict[str, Any]
    status: MCPApprovalStatus
    created_at: datetime
    expires_at: datetime
    used_at: datetime | None


@dataclass(frozen=True)
class ToolBinding:
    exposed_name: str
    server_id: str
    server_name: str
    tool: types.Tool


@dataclass(frozen=True)
class ToolExecutionResult:
    execution_id: str
    server_id: str
    server_name: str
    tool_name: str
    output: str
    is_error: bool
    duration_ms: int


@dataclass(frozen=True)
class OAuthFlowStart:
    flow_id: str
    status: MCPFlowStatus
    auth_url: str | None
