import logging
import time

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from mcp import types
from pymongo.asynchronous.database import AsyncDatabase

from .config import MCPSettings
from .connections import MCPConnectionManager, ProgressCallback
from .errors import (
    MCPApprovalRequiredError,
    MCPConflictError,
    MCPForbiddenError,
    MCPNotFoundError,
    MCPToolError,
    MCPUnavailableError,
    MCPValidationError,
)
from .library import LibraryDocument, resolve_attached_documents
from .models import (
    MCPActivityListResponse,
    MCPActivitySummary,
    MCPApprovalDecisionResponse,
    MCPApprovalStatus,
    MCPAuthType,
    MCPConnectResponse,
    MCPExecutionListResponse,
    MCPExecutionSummary,
    MCPFlowStatus,
    MCPPromptGetResponse,
    MCPPromptListResponse,
    MCPPromptSummary,
    MCPResourceListResponse,
    MCPResourceReadResponse,
    MCPResourceSummary,
    MCPResourceTemplateListResponse,
    MCPServerCreate,
    MCPServerListResponse,
    MCPServerRecord,
    MCPServerSummary,
    MCPServerUpdate,
    MCPToolExecuteResponse,
    MCPToolListResponse,
    MCPTransport,
    ResolvedServer,
    ToolBinding,
    ToolExecutionResult,
    utcnow,
)
from .registry import (
    get_builtin_server,
    list_builtin_servers,
    resolve_builtin,
    resolve_record,
    validate_remote_url,
    validate_stdio_command,
)
from .repository import (
    ActivityRepository,
    ApprovalRepository,
    ExecutionRepository,
    MCPServerRepository,
    OAuthCredentialRepository,
    OAuthFlowRepository,
)
from .security import Encryptor
from .tools import (
    build_tool_bindings,
    extract_tool_output,
    requires_approval,
    tool_summary,
    validate_arguments,
)

logger = logging.getLogger(__name__)

APPROVAL_TTL_SECONDS = 600


@dataclass(frozen=True)
class ChatToolset:
    bindings: list[ToolBinding]
    servers: dict[str, ResolvedServer]
    service: "MCPApplicationService"
    user_id: str

    async def execute(
        self,
        binding: ToolBinding,
        arguments: dict[str, Any],
    ) -> ToolExecutionResult:
        server = self.servers[binding.server_id]
        return await self.service.execute_bound_tool(
            self.user_id,
            server,
            binding.tool,
            arguments,
        )


class MCPApplicationService:
    def __init__(
        self,
        settings: MCPSettings,
        database: AsyncDatabase,
        encryptor: Encryptor | None,
    ) -> None:
        self._settings = settings
        self._database = database
        self._encryptor = encryptor
        self._servers = MCPServerRepository(database)
        self._oauth_credentials = OAuthCredentialRepository(database)
        self._oauth_flows = OAuthFlowRepository(database)
        self._approvals = ApprovalRepository(database)
        self._executions = ExecutionRepository(database)
        self._activity = ActivityRepository(database)
        self._connections = MCPConnectionManager(
            settings,
            database,
            self._oauth_credentials,
            self._oauth_flows,
            encryptor,
        )

    async def close(self) -> None:
        await self._connections.close_all()

    async def list_servers(self, user_id: str) -> MCPServerListResponse:
        records = await self._servers.list(user_id)
        summaries = list_builtin_servers() + [
            self._summary_from_record(record) for record in records
        ]
        return MCPServerListResponse(servers=summaries)

    async def create_server(
        self,
        user_id: str,
        payload: MCPServerCreate,
    ) -> MCPServerSummary:
        count = await self._servers.count(user_id)
        if count >= self._settings.max_servers_per_user:
            raise MCPConflictError("The MCP server limit has been reached.")
        name = payload.name.strip()
        if not name:
            raise MCPValidationError("A server name is required.")
        transport = MCPTransport(payload.transport)
        url: str | None = None
        command: str | None = None
        if transport == MCPTransport.STREAMABLE_HTTP:
            if not payload.url:
                raise MCPValidationError("A URL is required for remote servers.")
            url = validate_remote_url(payload.url)
        if transport == MCPTransport.STDIO:
            if not payload.command:
                raise MCPValidationError("A command is required for stdio servers.")
            command = validate_stdio_command(payload.command, self._settings)
            if payload.auth_type == MCPAuthType.OAUTH:
                raise MCPValidationError("OAuth is not supported for stdio servers.")
        env_encrypted = self._encrypt_map(payload.env)
        headers_encrypted = self._encrypt_map(payload.headers)
        client_metadata_url = (
            validate_remote_url(payload.client_metadata_url)
            if payload.client_metadata_url
            else None
        )
        record = await self._servers.create(
            user_id,
            name=name,
            description=payload.description,
            transport=transport,
            url=url,
            command=command,
            args=payload.args,
            env_encrypted=env_encrypted,
            headers_encrypted=headers_encrypted,
            auth_type=payload.auth_type,
            client_metadata_url=client_metadata_url,
            requires_approval=payload.requires_approval,
            enabled=payload.enabled,
        )
        await self._activity.record(
            user_id,
            "server_created",
            "MCP server added.",
            server_id=record.id,
            server_name=record.name,
        )
        return self._summary_from_record(record)

    async def update_server(
        self,
        user_id: str,
        server_id: str,
        payload: MCPServerUpdate,
    ) -> MCPServerSummary:
        record = await self._get_record(user_id, server_id)
        fields: dict[str, Any] = {}
        data = payload.model_dump(exclude_unset=True)
        if "name" in data and data["name"] is not None:
            name = data["name"].strip()
            if not name:
                raise MCPValidationError("A server name is required.")
            fields["name"] = name
        if "description" in data:
            fields["description"] = data["description"]
        if "url" in data:
            fields["url"] = (
                validate_remote_url(data["url"]) if data["url"] else None
            )
        if "command" in data:
            fields["command"] = (
                validate_stdio_command(data["command"], self._settings)
                if data["command"]
                else None
            )
        if "args" in data and data["args"] is not None:
            fields["args"] = data["args"]
        if "env" in data and data["env"] is not None:
            fields["env_encrypted"] = self._encrypt_map(data["env"])
        if "headers" in data and data["headers"] is not None:
            fields["headers_encrypted"] = self._encrypt_map(data["headers"])
        if "auth_type" in data and data["auth_type"] is not None:
            auth_type = MCPAuthType(data["auth_type"])
            if auth_type == MCPAuthType.OAUTH and record.transport != MCPTransport.STREAMABLE_HTTP:
                raise MCPValidationError(
                    "OAuth is only supported for remote servers."
                )
            fields["auth_type"] = auth_type.value
        if "client_metadata_url" in data:
            fields["client_metadata_url"] = (
                validate_remote_url(data["client_metadata_url"])
                if data["client_metadata_url"]
                else None
            )
        if "requires_approval" in data and data["requires_approval"] is not None:
            fields["requires_approval"] = data["requires_approval"]
        if "enabled" in data and data["enabled"] is not None:
            fields["enabled"] = data["enabled"]
        if (
            fields.get("url") is not None
            and record.transport != MCPTransport.STREAMABLE_HTTP
        ):
            raise MCPValidationError("URLs are only supported for remote servers.")
        if (
            fields.get("command") is not None
            and record.transport != MCPTransport.STDIO
        ):
            raise MCPValidationError("Commands are only supported for stdio servers.")
        effective_auth = MCPAuthType(fields.get("auth_type", record.auth_type))
        effective_url = fields.get("url", record.url)
        if effective_auth == MCPAuthType.OAUTH and not effective_url:
            raise MCPValidationError("OAuth requires a remote server URL.")
        updated = await self._servers.update(user_id, server_id, fields)
        if updated is None:
            raise MCPNotFoundError("MCP server not found.")
        if "url" in fields or "auth_type" in fields:
            await self._oauth_credentials.delete(user_id, server_id)
        await self._connections.close_server(user_id, server_id)
        await self._activity.record(
            user_id,
            "server_updated",
            "MCP server updated.",
            server_id=updated.id,
            server_name=updated.name,
        )
        return self._summary_from_record(updated)

    async def delete_server(self, user_id: str, server_id: str) -> None:
        if get_builtin_server(server_id) is not None:
            raise MCPForbiddenError("Built-in MCP servers cannot be deleted.")
        deleted = await self._servers.delete(user_id, server_id)
        if not deleted:
            raise MCPNotFoundError("MCP server not found.")
        await self._connections.close_server(user_id, server_id)
        await self._oauth_credentials.delete(user_id, server_id)
        await self._activity.record(
            user_id,
            "server_deleted",
            "MCP server removed.",
            server_id=server_id,
        )

    async def list_tools(
        self,
        user_id: str,
        server_id: str,
    ) -> MCPToolListResponse:
        server = await self._resolve_server(user_id, server_id)
        tools = await self._connections.list_tools(user_id, server)
        return MCPToolListResponse(
            server_id=server.id,
            tools=[tool_summary(tool) for tool in tools],
        )

    async def connect(
        self,
        user_id: str,
        server_id: str,
    ) -> MCPConnectResponse:
        server = await self._resolve_server(user_id, server_id)
        if self._connections.has_connection(user_id, server.id):
            tools = await self._connections.list_tools(user_id, server)
            return MCPConnectResponse(
                status="connected",
                tools=[tool_summary(tool) for tool in tools],
            )
        if server.auth_type == MCPAuthType.OAUTH:
            flow = await self._connections.start_oauth_connection(user_id, server)
            if flow.status == MCPFlowStatus.CONNECTED:
                tools = await self._connections.list_tools(user_id, server)
                return MCPConnectResponse(
                    status="connected",
                    flow_id=flow.flow_id,
                    tools=[tool_summary(tool) for tool in tools],
                )
            return MCPConnectResponse(
                status="auth_required",
                flow_id=flow.flow_id,
                auth_url=flow.auth_url,
            )
        tools = await self._connections.list_tools(user_id, server)
        return MCPConnectResponse(
            status="connected",
            tools=[tool_summary(tool) for tool in tools],
        )

    async def complete_oauth(
        self,
        user_id: str,
        code: str,
        state: str,
        issuer: str | None,
    ) -> None:
        await self._connections.complete_oauth(user_id, code, state, issuer)

    async def decide_approval(
        self,
        user_id: str,
        approval_id: str,
        approved: bool,
    ) -> MCPApprovalDecisionResponse:
        record = await self._approvals.get(user_id, approval_id)
        if record is None:
            raise MCPNotFoundError("Approval request not found.")
        if record.status != MCPApprovalStatus.PENDING:
            raise MCPConflictError("The approval request is no longer pending.")
        updated = await self._approvals.decide(user_id, approval_id, approved)
        if updated is None:
            raise MCPConflictError("The approval request is no longer pending.")
        return MCPApprovalDecisionResponse(
            approval_id=approval_id,
            status=updated.status.value,
        )

    async def execute_tool(
        self,
        user_id: str,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        approval_id: str | None = None,
    ) -> MCPToolExecuteResponse:
        server = await self._resolve_server(user_id, server_id)
        tools = await self._connections.list_tools(user_id, server)
        tool = next((item for item in tools if item.name == tool_name), None)
        if tool is None:
            raise MCPNotFoundError("MCP tool not found.")
        result = await self.execute_bound_tool(
            user_id,
            server,
            tool,
            arguments,
            approval_id=approval_id,
        )
        return MCPToolExecuteResponse(
            status="completed",
            execution_id=result.execution_id,
            server_id=result.server_id,
            server_name=result.server_name,
            tool=result.tool_name,
            output=result.output,
            is_error=result.is_error,
        )

    async def execute_bound_tool(
        self,
        user_id: str,
        server: ResolvedServer,
        tool: types.Tool,
        arguments: dict[str, Any],
        approval_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> ToolExecutionResult:
        binding = ToolBinding(
            exposed_name=tool.name,
            server_id=server.id,
            server_name=server.name,
            tool=tool,
        )
        validate_arguments(binding, arguments)
        await self._enforce_approval(
            user_id,
            server,
            tool,
            arguments,
            approval_id,
        )
        execution_id = await self._executions.create(
            user_id,
            server.id,
            server.name,
            tool.name,
        )
        started = time.monotonic()
        try:
            result = await self._connections.call_tool(
                user_id,
                server,
                tool.name,
                arguments,
                progress_callback=progress_callback,
            )
            duration_ms = int((time.monotonic() - started) * 1000)
            output = extract_tool_output(
                result,
                self._settings.max_tool_result_chars,
            )
            status = "error" if result.is_error else "completed"
            await self._executions.finish(
                execution_id,
                status=status,
                duration_ms=duration_ms,
                error=None,
            )
            await self._activity.record(
                user_id,
                "tool_executed",
                f"{tool.name} finished.",
                server_id=server.id,
                server_name=server.name,
            )
            return ToolExecutionResult(
                execution_id=execution_id,
                server_id=server.id,
                server_name=server.name,
                tool_name=tool.name,
                output=output,
                is_error=result.is_error,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = int((time.monotonic() - started) * 1000)
            await self._executions.finish(
                execution_id,
                status="failed",
                duration_ms=duration_ms,
                error=type(exc).__name__,
            )
            await self._activity.record(
                user_id,
                "tool_failed",
                f"{tool.name} failed.",
                server_id=server.id,
                server_name=server.name,
            )
            logger.warning(
                "MCP tool call failed: server=%s tool=%s error=%s",
                server.id,
                tool.name,
                type(exc).__name__,
            )
            if isinstance(exc, MCPError):
                raise
            raise MCPToolError("The MCP tool call failed.") from exc

    async def resolve_attached_documents(
        self,
        user_id: str,
        index_ids: list[str],
    ) -> list[LibraryDocument]:
        return await resolve_attached_documents(
            self._database,
            user_id,
            index_ids,
        )

    async def build_chat_toolset(
        self,
        user_id: str,
        server_ids: list[str],
    ) -> ChatToolset:
        unique_ids = list(dict.fromkeys(server_ids))
        if not unique_ids:
            raise MCPValidationError("Select at least one MCP server.")
        if len(unique_ids) > self._settings.max_servers_per_chat:
            raise MCPValidationError("Too many MCP servers were selected.")
        bindings: list[ToolBinding] = []
        servers: dict[str, ResolvedServer] = {}
        for server_id in unique_ids:
            server = await self._resolve_server(user_id, server_id)
            if not server.enabled:
                raise MCPValidationError("The selected MCP server is disabled.")
            tools = await self._connections.list_tools(user_id, server)
            servers[server.id] = server
            bindings.extend(build_tool_bindings(server, tools))
        if not bindings:
            raise MCPValidationError("The selected MCP servers expose no tools.")
        return ChatToolset(
            bindings=bindings,
            servers=servers,
            service=self,
            user_id=user_id,
        )

    async def list_resources(
        self,
        user_id: str,
        server_id: str,
    ) -> MCPResourceListResponse:
        server = await self._resolve_server(user_id, server_id)
        result = await self._connections.list_resources(user_id, server)
        return MCPResourceListResponse(
            server_id=server.id,
            resources=[
                MCPResourceSummary(
                    uri=str(resource.uri),
                    name=resource.name,
                    title=resource.title,
                    description=resource.description,
                    mime_type=resource.mime_type,
                )
                for resource in result.resources
            ],
        )

    async def list_resource_templates(
        self,
        user_id: str,
        server_id: str,
    ) -> MCPResourceTemplateListResponse:
        server = await self._resolve_server(user_id, server_id)
        result = await self._connections.list_resource_templates(user_id, server)
        return MCPResourceTemplateListResponse(
            server_id=server.id,
            templates=[
                template.model_dump(mode="json", by_alias=True)
                for template in result.resource_templates
            ],
        )

    async def read_resource(
        self,
        user_id: str,
        server_id: str,
        uri: str,
    ) -> MCPResourceReadResponse:
        server = await self._resolve_server(user_id, server_id)
        result = await self._connections.read_resource(user_id, server, uri)
        return MCPResourceReadResponse(
            contents=[
                content.model_dump(mode="json", by_alias=True)
                for content in result.contents
            ]
        )

    async def list_prompts(
        self,
        user_id: str,
        server_id: str,
    ) -> MCPPromptListResponse:
        server = await self._resolve_server(user_id, server_id)
        result = await self._connections.list_prompts(user_id, server)
        return MCPPromptListResponse(
            server_id=server.id,
            prompts=[
                MCPPromptSummary(
                    name=prompt.name,
                    title=prompt.title,
                    description=prompt.description,
                    arguments=[
                        {
                            "name": argument.name,
                            "description": argument.description,
                            "required": bool(argument.required),
                        }
                        for argument in (prompt.arguments or [])
                    ],
                )
                for prompt in result.prompts
            ],
        )

    async def get_prompt(
        self,
        user_id: str,
        server_id: str,
        name: str,
        arguments: dict[str, str],
    ) -> MCPPromptGetResponse:
        server = await self._resolve_server(user_id, server_id)
        result = await self._connections.get_prompt(
            user_id,
            server,
            name,
            arguments,
        )
        return MCPPromptGetResponse(
            description=result.description,
            messages=[
                message.model_dump(mode="json", by_alias=True)
                for message in result.messages
            ],
        )

    async def list_executions(
        self,
        user_id: str,
        limit: int,
    ) -> MCPExecutionListResponse:
        documents = await self._executions.list(user_id, limit)
        return MCPExecutionListResponse(
            executions=[
                MCPExecutionSummary(
                    id=str(document["_id"]),
                    server_id=str(document.get("server_id") or ""),
                    server_name=str(document.get("server_name") or ""),
                    tool=str(document.get("tool_name") or ""),
                    status=str(document.get("status") or ""),
                    started_at=document["started_at"],
                    finished_at=document.get("finished_at"),
                    duration_ms=document.get("duration_ms"),
                    error=document.get("error"),
                )
                for document in documents
            ]
        )

    async def list_activity(
        self,
        user_id: str,
        limit: int,
    ) -> MCPActivityListResponse:
        documents = await self._activity.list(user_id, limit)
        return MCPActivityListResponse(
            activity=[
                MCPActivitySummary(
                    id=str(document["_id"]),
                    kind=str(document.get("kind") or ""),
                    server_id=document.get("server_id"),
                    server_name=document.get("server_name"),
                    message=str(document.get("message") or ""),
                    created_at=document["created_at"],
                )
                for document in documents
            ]
        )

    async def _enforce_approval(
        self,
        user_id: str,
        server: ResolvedServer,
        tool: types.Tool,
        arguments: dict[str, Any],
        approval_id: str | None,
    ) -> None:
        if not requires_approval(server, tool):
            return
        if approval_id:
            record = await self._approvals.consume(user_id, approval_id)
            if record is None:
                raise MCPApprovalRequiredError(
                    "The approval is missing or expired.",
                    approval_id=approval_id,
                )
            if (
                record.server_id != server.id
                or record.tool_name != tool.name
                or record.arguments != arguments
            ):
                raise MCPForbiddenError("The approval does not match this tool call.")
            return
        approval = await self._approvals.create(
            user_id,
            server.id,
            tool.name,
            arguments,
            utcnow() + timedelta(seconds=APPROVAL_TTL_SECONDS),
        )
        raise MCPApprovalRequiredError(
            "This tool call requires approval.",
            approval_id=approval.approval_id,
        )

    async def _resolve_server(
        self,
        user_id: str,
        server_id: str,
    ) -> ResolvedServer:
        if get_builtin_server(server_id) is not None:
            return resolve_builtin(server_id)
        record = await self._servers.get(user_id, server_id)
        if record is None:
            raise MCPNotFoundError("MCP server not found.")
        return resolve_record(record, self._encryptor)

    async def _get_record(
        self,
        user_id: str,
        server_id: str,
    ) -> MCPServerRecord:
        if get_builtin_server(server_id) is not None:
            raise MCPForbiddenError("Built-in MCP servers cannot be modified.")
        record = await self._servers.get(user_id, server_id)
        if record is None:
            raise MCPNotFoundError("MCP server not found.")
        return record

    def _encrypt_map(self, values: dict[str, str]) -> str | None:
        if not values:
            return None
        if self._encryptor is None:
            raise MCPUnavailableError(
                "MCP credentials are not configured. Set MCP_ENCRYPTION_SECRET."
            )
        return self._encryptor.encrypt_json(values)

    def _summary_from_record(self, record: MCPServerRecord) -> MCPServerSummary:
        return MCPServerSummary(
            id=record.id,
            name=record.name,
            description=record.description,
            transport=record.transport,
            auth_type=record.auth_type,
            builtin=False,
            enabled=record.enabled,
            requires_approval=record.requires_approval,
        )
