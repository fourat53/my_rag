import os

from urllib.parse import urlparse

from .config import MCPSettings
from .errors import (
    MCPForbiddenError,
    MCPNotFoundError,
    MCPUnavailableError,
    MCPValidationError,
)
from .models import (
    MCPAuthType,
    MCPServerRecord,
    MCPServerSummary,
    MCPTransport,
    ResolvedServer,
)
from .security import Encryptor

BUILTIN_SERVERS: dict[str, MCPServerSummary] = {
    "library-copilot": MCPServerSummary(
        id="library-copilot",
        name="Library Copilot",
        description=(
            "Search and read the documents in your personal file library."
        ),
        transport=MCPTransport.BUILTIN,
        auth_type=MCPAuthType.NONE,
        builtin=True,
        enabled=True,
        requires_approval=False,
    )
}


def list_builtin_servers() -> list[MCPServerSummary]:
    return list(BUILTIN_SERVERS.values())


def get_builtin_server(server_id: str) -> MCPServerSummary | None:
    return BUILTIN_SERVERS.get(server_id)


def resolve_builtin(server_id: str) -> ResolvedServer:
    summary = BUILTIN_SERVERS.get(server_id)
    if summary is None:
        raise MCPNotFoundError("MCP server not found.")
    return ResolvedServer(
        id=summary.id,
        name=summary.name,
        description=summary.description,
        transport=MCPTransport.BUILTIN,
        url=None,
        command=None,
        args=[],
        env={},
        headers={},
        auth_type=MCPAuthType.NONE,
        client_metadata_url=None,
        requires_approval=False,
        enabled=True,
        builtin=True,
    )


def validate_remote_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise MCPValidationError("MCP server URL must be an http(s) URL.")
    if parsed.username or parsed.password:
        raise MCPValidationError("MCP server URL must not include credentials.")
    if parsed.scheme == "http" and parsed.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        raise MCPValidationError(
            "Remote MCP servers must use https. http is allowed only for localhost."
        )
    return parsed.geturl()


def validate_stdio_command(command: str, settings: MCPSettings) -> str:
    normalized = command.strip()
    if not normalized:
        raise MCPValidationError("A command is required for stdio servers.")
    if not settings.stdio_enabled:
        raise MCPForbiddenError("stdio MCP servers are disabled.")
    executable = os.path.basename(normalized)
    if executable not in settings.stdio_allowed_commands:
        raise MCPForbiddenError(
            "The stdio command is not allowed by the server allowlist."
        )
    return normalized


def resolve_record(
    record: MCPServerRecord,
    encryptor: Encryptor | None,
) -> ResolvedServer:
    env: dict[str, str] = {}
    headers: dict[str, str] = {}
    if record.env_encrypted or record.headers_encrypted:
        if encryptor is None:
            raise MCPUnavailableError(
                "MCP credentials are not configured."
            )
    if record.env_encrypted:
        env = encryptor.decrypt_json(record.env_encrypted)
    if record.headers_encrypted:
        headers = encryptor.decrypt_json(record.headers_encrypted)
    return ResolvedServer(
        id=record.id,
        name=record.name,
        description=record.description,
        transport=record.transport,
        url=record.url,
        command=record.command,
        args=record.args,
        env=env,
        headers=headers,
        auth_type=record.auth_type,
        client_metadata_url=record.client_metadata_url,
        requires_approval=record.requires_approval,
        enabled=record.enabled,
        builtin=False,
    )
