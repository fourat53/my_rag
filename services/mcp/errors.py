from typing import Any


class MCPError(Exception):
    code = "MCP_ERROR"
    status_code = 400

    def __init__(
        self,
        message: str,
        *,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class MCPValidationError(MCPError):
    code = "MCP_VALIDATION_ERROR"
    status_code = 422


class MCPForbiddenError(MCPError):
    code = "MCP_FORBIDDEN"
    status_code = 403


class MCPNotFoundError(MCPError):
    code = "MCP_NOT_FOUND"
    status_code = 404


class MCPConflictError(MCPError):
    code = "MCP_CONFLICT"
    status_code = 409


class MCPAuthRequiredError(MCPError):
    code = "MCP_AUTH_REQUIRED"
    status_code = 401


class MCPApprovalRequiredError(MCPError):
    code = "MCP_APPROVAL_REQUIRED"
    status_code = 409

    def __init__(self, message: str, approval_id: str) -> None:
        super().__init__(message, details={"approval_id": approval_id})
        self.approval_id = approval_id


class MCPConnectionError(MCPError):
    code = "MCP_CONNECTION_ERROR"
    status_code = 502


class MCPUnavailableError(MCPError):
    code = "MCP_UNAVAILABLE"
    status_code = 503


class MCPToolError(MCPError):
    code = "MCP_TOOL_ERROR"
    status_code = 502
