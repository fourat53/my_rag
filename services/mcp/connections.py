import asyncio
import logging

from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import timedelta
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import httpx2

from mcp import Client
from mcp.client.auth import AuthorizationCodeResult, OAuthFlowError, OAuthTokenError
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.types import (
    CallToolResult,
    GetPromptResult,
    ListPromptsResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    ReadResourceResult,
    Tool,
)
from pymongo.asynchronous.database import AsyncDatabase

from .builtin import build_library_copilot_server
from .config import MCPSettings
from .errors import (
    MCPAuthRequiredError,
    MCPConnectionError,
    MCPForbiddenError,
    MCPNotFoundError,
    MCPUnavailableError,
)
from .library import LibraryService
from .models import (
    MCPAuthType,
    MCPFlowStatus,
    MCPTransport,
    OAuthFlowRecord,
    OAuthFlowStart,
    ResolvedServer,
    utcnow,
)
from .oauth import MongoTokenStorage, build_oauth_provider
from .registry import validate_stdio_command
from .repository import OAuthCredentialRepository, OAuthFlowRepository
from .security import Encryptor

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, float | None, str | None], Awaitable[None]]


@dataclass
class _Connection:
    client: Client
    stack: AsyncExitStack


class MCPConnectionManager:
    def __init__(
        self,
        settings: MCPSettings,
        database: AsyncDatabase,
        oauth_credentials: OAuthCredentialRepository,
        oauth_flows: OAuthFlowRepository,
        encryptor: Encryptor | None,
    ) -> None:
        self._settings = settings
        self._database = database
        self._oauth_credentials = oauth_credentials
        self._oauth_flows = oauth_flows
        self._encryptor = encryptor
        self._connections: dict[tuple[str, str], _Connection] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._flow_tasks: dict[str, asyncio.Task[None]] = {}
        self._closed = False

    def _lock(self, key: tuple[str, str]) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def has_connection(self, user_id: str, server_id: str) -> bool:
        return (user_id, server_id) in self._connections

    async def get_client(
        self,
        user_id: str,
        server: ResolvedServer,
        *,
        interactive: bool = False,
    ) -> Client:
        if self._closed:
            raise MCPUnavailableError("The MCP connection manager is closed.")
        if not server.enabled:
            raise MCPForbiddenError("This MCP server is disabled.")
        key = (user_id, server.id)
        async with self._lock(key):
            cached = self._connections.get(key)
            if cached is not None:
                return cached.client
            connection = await self._open(
                user_id,
                server,
                interactive=interactive,
            )
            self._connections[key] = connection
            return connection.client

    async def _open(
        self,
        user_id: str,
        server: ResolvedServer,
        *,
        interactive: bool,
        flow_id: str | None = None,
    ) -> _Connection:
        if server.transport == MCPTransport.BUILTIN:
            return await self._open_builtin(user_id)
        if server.transport == MCPTransport.STDIO:
            return await self._open_stdio(server)
        if server.transport == MCPTransport.STREAMABLE_HTTP:
            return await self._open_remote(
                user_id,
                server,
                interactive=interactive,
                flow_id=flow_id,
            )
        raise MCPConnectionError("Unsupported MCP transport.")

    async def _open_builtin(self, user_id: str) -> _Connection:
        library = LibraryService(user_id, self._database)
        server = build_library_copilot_server(library)
        stack = AsyncExitStack()
        try:
            client = await stack.enter_async_context(Client(server))
        except Exception as exc:
            await stack.aclose()
            logger.exception("Failed to open the built-in MCP server")
            raise MCPConnectionError(
                "The built-in MCP server could not be started."
            ) from exc
        return _Connection(client=client, stack=stack)

    async def _open_stdio(self, server: ResolvedServer) -> _Connection:
        if not server.command:
            raise MCPConnectionError("The stdio MCP server has no command.")
        validate_stdio_command(server.command, self._settings)
        parameters = StdioServerParameters(
            command=server.command,
            args=server.args,
            env=server.env or None,
        )
        stack = AsyncExitStack()
        try:
            client = await stack.enter_async_context(
                Client(
                    parameters,
                    read_timeout_seconds=self._settings.tool_timeout_seconds,
                )
            )
        except Exception as exc:
            await stack.aclose()
            logger.exception("Failed to start the stdio MCP server")
            raise MCPConnectionError("The stdio MCP server could not be started.") from exc
        return _Connection(client=client, stack=stack)

    async def _open_remote(
        self,
        user_id: str,
        server: ResolvedServer,
        *,
        interactive: bool,
        flow_id: str | None,
    ) -> _Connection:
        if not server.url:
            raise MCPConnectionError("The remote MCP server has no URL.")

        auth = None
        if server.auth_type == MCPAuthType.OAUTH:
            if self._encryptor is None:
                raise MCPUnavailableError(
                    "MCP OAuth storage is not configured."
                )
            storage = MongoTokenStorage(
                self._oauth_credentials,
                self._encryptor,
                user_id,
                server.id,
            )
            if not interactive:
                tokens = await storage.get_tokens()
                if tokens is None:
                    raise MCPAuthRequiredError(
                        "This MCP server requires authentication."
                    )
            auth = build_oauth_provider(
                server,
                self._settings,
                storage,
                redirect_handler=(
                    self._redirect_handler(flow_id)
                    if flow_id
                    else self._non_interactive_redirect
                ),
                callback_handler=(
                    self._callback_handler(flow_id)
                    if flow_id
                    else self._non_interactive_callback
                ),
            )

        http_client = httpx2.AsyncClient(
            headers=server.headers or None,
            auth=auth,
            timeout=httpx2.Timeout(
                connect=self._settings.connect_timeout_seconds,
                read=self._settings.tool_timeout_seconds,
                write=self._settings.tool_timeout_seconds,
                pool=self._settings.connect_timeout_seconds,
            ),
            follow_redirects=True,
        )
        transport = streamable_http_client(server.url, http_client=http_client)
        stack = AsyncExitStack()
        try:
            await stack.enter_async_context(http_client)
            client = await stack.enter_async_context(
                Client(
                    transport,
                    read_timeout_seconds=self._settings.tool_timeout_seconds,
                )
            )
        except MCPAuthRequiredError:
            await stack.aclose()
            raise
        except (OAuthFlowError, OAuthTokenError) as exc:
            await stack.aclose()
            raise MCPAuthRequiredError(
                "This MCP server requires authentication."
            ) from exc
        except Exception as exc:
            await stack.aclose()
            logger.exception("Failed to connect to the remote MCP server")
            raise MCPConnectionError(
                "The remote MCP server could not be reached."
            ) from exc
        return _Connection(client=client, stack=stack)

    async def _non_interactive_redirect(self, url: str) -> None:
        raise MCPAuthRequiredError(
            "This MCP server requires authentication."
        )

    async def _non_interactive_callback(self) -> AuthorizationCodeResult:
        raise MCPAuthRequiredError("This MCP server requires authentication.")

    def _redirect_handler(
        self,
        flow_id: str,
    ) -> Callable[[str], Awaitable[None]]:
        async def handle(url: str) -> None:
            state = _state_from_url(url)
            await self._oauth_flows.update(
                flow_id,
                {
                    "status": MCPFlowStatus.AUTH_REQUIRED.value,
                    "auth_url": url,
                    "state": state,
                },
            )

        return handle

    def _callback_handler(
        self,
        flow_id: str,
    ) -> Callable[[], Awaitable[AuthorizationCodeResult]]:
        async def wait_for_code() -> AuthorizationCodeResult:
            deadline = (
                asyncio.get_running_loop().time()
                + self._settings.oauth_flow_timeout_seconds
            )
            while asyncio.get_running_loop().time() < deadline:
                flow = await self._oauth_flows.get(flow_id)
                if flow is None:
                    raise MCPAuthRequiredError("The authentication flow expired.")
                if flow.authorization_code:
                    return AuthorizationCodeResult(
                        code=flow.authorization_code,
                        state=flow.state,
                        iss=flow.issuer,
                    )
                if flow.status == MCPFlowStatus.FAILED:
                    raise MCPAuthRequiredError(
                        "The authentication flow failed."
                    )
                await asyncio.sleep(0.5)
            await self._oauth_flows.update(
                flow_id,
                {
                    "status": MCPFlowStatus.EXPIRED.value,
                    "error": "The authentication flow timed out.",
                },
            )
            raise MCPAuthRequiredError("The authentication flow timed out.")

        return wait_for_code

    async def start_oauth_connection(
        self,
        user_id: str,
        server: ResolvedServer,
    ) -> OAuthFlowStart:
        if server.transport != MCPTransport.STREAMABLE_HTTP:
            raise MCPConnectionError("OAuth is only available for remote servers.")
        if server.auth_type != MCPAuthType.OAUTH:
            raise MCPConnectionError("This MCP server does not use OAuth.")
        flow_id = str(uuid4())
        now = utcnow()
        flow = OAuthFlowRecord(
            flow_id=flow_id,
            user_id=user_id,
            server_id=server.id,
            status=MCPFlowStatus.STARTING,
            auth_url=None,
            state=None,
            authorization_code=None,
            issuer=None,
            error=None,
            created_at=now,
            expires_at=now
            + timedelta(seconds=self._settings.oauth_flow_timeout_seconds),
        )
        await self._oauth_flows.create(flow)
        task = asyncio.create_task(
            self._run_oauth_flow(flow_id, user_id, server),
            name=f"mcp-oauth-{flow_id}",
        )
        self._flow_tasks[flow_id] = task
        task.add_done_callback(lambda _: self._flow_tasks.pop(flow_id, None))

        deadline = (
            asyncio.get_running_loop().time()
            + self._settings.connect_timeout_seconds
        )
        while asyncio.get_running_loop().time() < deadline:
            current = await self._oauth_flows.get(flow_id)
            if current is None:
                break
            if current.status in {
                MCPFlowStatus.AUTH_REQUIRED,
                MCPFlowStatus.CONNECTED,
            }:
                return OAuthFlowStart(
                    flow_id=flow_id,
                    status=current.status,
                    auth_url=current.auth_url,
                )
            if current.status == MCPFlowStatus.FAILED:
                raise MCPConnectionError(
                    current.error or "The MCP server could not be connected."
                )
            await asyncio.sleep(0.2)

        raise MCPConnectionError(
            "The MCP server did not finish connecting in time."
        )

    async def _run_oauth_flow(
        self,
        flow_id: str,
        user_id: str,
        server: ResolvedServer,
    ) -> None:
        key = (user_id, server.id)
        try:
            connection = await self._open(
                user_id,
                server,
                interactive=True,
                flow_id=flow_id,
            )
        except Exception as exc:
            logger.warning("MCP OAuth flow failed: %s", type(exc).__name__)
            await self._oauth_flows.update(
                flow_id,
                {
                    "status": MCPFlowStatus.FAILED.value,
                    "error": "The MCP server could not be authenticated.",
                },
            )
            return
        async with self._lock(key):
            existing = self._connections.pop(key, None)
            self._connections[key] = connection
        if existing is not None:
            await existing.stack.aclose()
        await self._oauth_flows.update(
            flow_id,
            {"status": MCPFlowStatus.CONNECTED.value},
        )

    async def complete_oauth(
        self,
        user_id: str,
        code: str,
        state: str,
        issuer: str | None,
    ) -> None:
        flow = await self._oauth_flows.get_by_state(user_id, state)
        if flow is None:
            raise MCPNotFoundError("The authentication flow was not found.")
        if flow.status in {MCPFlowStatus.FAILED, MCPFlowStatus.EXPIRED}:
            raise MCPAuthRequiredError("The authentication flow has expired.")
        if utcnow() > flow.expires_at:
            await self._oauth_flows.update(
                flow.flow_id,
                {
                    "status": MCPFlowStatus.EXPIRED.value,
                    "error": "The authentication flow timed out.",
                },
            )
            raise MCPAuthRequiredError("The authentication flow has expired.")
        await self._oauth_flows.update(
            flow.flow_id,
            {
                "status": MCPFlowStatus.COMPLETING.value,
                "authorization_code": code,
                "issuer": issuer,
            },
        )

    async def list_tools(
        self,
        user_id: str,
        server: ResolvedServer,
        *,
        interactive: bool = False,
    ) -> list[Tool]:
        client = await self.get_client(
            user_id,
            server,
            interactive=interactive,
        )
        result: ListToolsResult = await client.list_tools()
        return result.tools[: self._settings.max_tools_per_server]

    async def call_tool(
        self,
        user_id: str,
        server: ResolvedServer,
        tool_name: str,
        arguments: dict[str, object],
        *,
        progress_callback: ProgressCallback | None = None,
        interactive: bool = False,
    ) -> CallToolResult:
        client = await self.get_client(
            user_id,
            server,
            interactive=interactive,
        )
        return await client.call_tool(
            tool_name,
            arguments,
            read_timeout_seconds=self._settings.tool_timeout_seconds,
            progress_callback=progress_callback,
        )

    async def list_resources(
        self,
        user_id: str,
        server: ResolvedServer,
    ) -> ListResourcesResult:
        client = await self.get_client(user_id, server)
        return await client.list_resources()

    async def list_resource_templates(
        self,
        user_id: str,
        server: ResolvedServer,
    ) -> ListResourceTemplatesResult:
        client = await self.get_client(user_id, server)
        return await client.list_resource_templates()

    async def read_resource(
        self,
        user_id: str,
        server: ResolvedServer,
        uri: str,
    ) -> ReadResourceResult:
        client = await self.get_client(user_id, server)
        return await client.read_resource(uri)

    async def list_prompts(
        self,
        user_id: str,
        server: ResolvedServer,
    ) -> ListPromptsResult:
        client = await self.get_client(user_id, server)
        return await client.list_prompts()

    async def get_prompt(
        self,
        user_id: str,
        server: ResolvedServer,
        name: str,
        arguments: dict[str, str],
    ) -> GetPromptResult:
        client = await self.get_client(user_id, server)
        return await client.get_prompt(name, arguments)

    async def close_server(self, user_id: str, server_id: str) -> None:
        key = (user_id, server_id)
        async with self._lock(key):
            connection = self._connections.pop(key, None)
            if connection is not None:
                await connection.stack.aclose()

    async def close_all(self) -> None:
        self._closed = True
        for task in list(self._flow_tasks.values()):
            task.cancel()
        self._flow_tasks.clear()
        for connection in list(self._connections.values()):
            await connection.stack.aclose()
        self._connections.clear()


def _state_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    values = parse_qs(parsed.query).get("state")
    return values[0] if values else None
