import hashlib
import json
import re

from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from mcp import types

from .errors import MCPValidationError
from .models import MCPToolSummary, ResolvedServer, ToolBinding

MAX_TOOL_NAME_LENGTH = 64
NON_ALPHANUMERIC = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_tool_name(value: str) -> str:
    normalized = NON_ALPHANUMERIC.sub("_", value).strip("_")
    return normalized or "tool"


def exposed_tool_name(server_id: str, tool_name: str) -> str:
    candidate = f"{sanitize_tool_name(server_id)}__{sanitize_tool_name(tool_name)}"
    if len(candidate) <= MAX_TOOL_NAME_LENGTH:
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:8]
    return f"{candidate[: MAX_TOOL_NAME_LENGTH - 9]}_{digest}"


def build_tool_bindings(
    server: ResolvedServer,
    tools: list[types.Tool],
) -> list[ToolBinding]:
    bindings: list[ToolBinding] = []
    used: set[str] = set()
    for tool in tools:
        name = exposed_tool_name(server.id, tool.name)
        if name in used:
            digest = hashlib.sha256(
                f"{server.id}:{tool.name}".encode("utf-8")
            ).hexdigest()[:8]
            name = f"{name[: MAX_TOOL_NAME_LENGTH - 9]}_{digest}"
        used.add(name)
        bindings.append(
            ToolBinding(
                exposed_name=name,
                server_id=server.id,
                server_name=server.name,
                tool=tool,
            )
        )
    return bindings


def to_openai_tool(binding: ToolBinding) -> dict[str, Any]:
    schema = binding.tool.input_schema
    if not isinstance(schema, dict) or not schema:
        schema = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": binding.exposed_name,
            "description": binding.tool.description or binding.tool.title or binding.tool.name,
            "parameters": schema,
        },
    }


def validate_arguments(binding: ToolBinding, arguments: dict[str, Any]) -> None:
    schema = binding.tool.input_schema
    if not isinstance(schema, dict) or not schema:
        return
    try:
        Draft202012Validator(schema).validate(arguments)
    except ValidationError as exc:
        raise MCPValidationError(
            f"Invalid arguments for tool {binding.tool.name}: {exc.message}"
        ) from exc
    except SchemaError as exc:
        raise MCPValidationError(
            f"The tool {binding.tool.name} has an invalid input schema."
        ) from exc


def requires_approval(server: ResolvedServer, tool: types.Tool) -> bool:
    if server.requires_approval:
        return True
    annotations = tool.annotations
    if annotations is None:
        return False
    return bool(
        annotations.destructive_hint
        or annotations.open_world_hint
    )


def tool_summary(tool: types.Tool) -> MCPToolSummary:
    annotations = (
        tool.annotations.model_dump(mode="json", by_alias=True)
        if tool.annotations is not None
        else None
    )
    return MCPToolSummary(
        name=tool.name,
        title=tool.title,
        description=tool.description,
        input_schema=tool.input_schema if isinstance(tool.input_schema, dict) else {},
        annotations=annotations,
    )


def extract_tool_output(result: types.CallToolResult, max_chars: int) -> str:
    parts: list[str] = []
    for content in result.content:
        if isinstance(content, types.TextContent):
            parts.append(content.text)
            continue
        if isinstance(content, types.EmbeddedResource):
            parts.append(
                json.dumps(
                    content.model_dump(mode="json", by_alias=True),
                    ensure_ascii=False,
                )
            )
            continue
        if isinstance(content, types.ResourceLink):
            parts.append(
                json.dumps(
                    content.model_dump(mode="json", by_alias=True),
                    ensure_ascii=False,
                )
            )
            continue
        parts.append(
            json.dumps(
                content.model_dump(mode="json", by_alias=True),
                ensure_ascii=False,
            )
        )
    if not parts and result.structured_content is not None:
        parts.append(
            json.dumps(result.structured_content, ensure_ascii=False)
        )
    output = "\n".join(parts).strip() or "The tool returned no content."
    if len(output) > max_chars:
        return output[:max_chars] + "\n[truncated]"
    return output
