import os

from dataclasses import dataclass
from functools import lru_cache


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_list(name: str) -> frozenset[str]:
    raw = os.getenv(name, "")
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class MCPSettings:
    mongodb_url: str | None
    mongodb_db: str
    internal_secret: str | None
    encryption_secret: str | None
    oauth_callback_url: str
    stdio_enabled: bool
    stdio_allowed_commands: frozenset[str]
    connect_timeout_seconds: float
    tool_timeout_seconds: float
    oauth_flow_timeout_seconds: float
    max_servers_per_chat: int
    max_tool_steps: int
    max_tool_result_chars: int
    max_servers_per_user: int
    max_tools_per_server: int


@lru_cache
def get_settings() -> MCPSettings:
    public_url = os.getenv("NEXT_PUBLIC_URL", "http://localhost:3000").rstrip("/")
    return MCPSettings(
        mongodb_url=os.getenv("MONGODB_URL"),
        mongodb_db=os.getenv("MONGODB_DB", "test"),
        internal_secret=os.getenv("MCP_INTERNAL_SECRET"),
        encryption_secret=os.getenv("MCP_ENCRYPTION_SECRET")
        or os.getenv("API_KEYS_SECRET"),
        oauth_callback_url=os.getenv(
            "MCP_OAUTH_CALLBACK_URL",
            f"{public_url}/api/mcp/oauth/callback",
        ),
        stdio_enabled=_env_bool("MCP_STDIO_ENABLED", False),
        stdio_allowed_commands=_env_list("MCP_STDIO_ALLOWED_COMMANDS"),
        connect_timeout_seconds=_env_float("MCP_CONNECT_TIMEOUT_SECONDS", 30.0),
        tool_timeout_seconds=_env_float("MCP_TOOL_TIMEOUT_SECONDS", 120.0),
        oauth_flow_timeout_seconds=_env_float(
            "MCP_OAUTH_FLOW_TIMEOUT_SECONDS", 300.0
        ),
        max_servers_per_chat=_env_int("MCP_MAX_SERVERS_PER_CHAT", 5),
        max_tool_steps=_env_int("MCP_MAX_TOOL_STEPS", 8),
        max_tool_result_chars=_env_int("MCP_MAX_TOOL_RESULT_CHARS", 20000),
        max_servers_per_user=_env_int("MCP_MAX_SERVERS_PER_USER", 20),
        max_tools_per_server=_env_int("MCP_MAX_TOOLS_PER_SERVER", 100),
    )
