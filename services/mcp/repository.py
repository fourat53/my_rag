from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pymongo import DESCENDING, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from .errors import MCPUnavailableError
from .models import (
    ApprovalRecord,
    MCPApprovalStatus,
    MCPAuthType,
    MCPFlowStatus,
    MCPTransport,
    MCPServerRecord,
    OAuthFlowRecord,
    utcnow,
)


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    return utcnow()


def _server_record(document: dict[str, Any]) -> MCPServerRecord:
    return MCPServerRecord(
        id=str(document["_id"]),
        user_id=str(document["user_id"]),
        name=str(document["name"]),
        description=document.get("description"),
        transport=MCPTransport(document["transport"]),
        url=document.get("url"),
        command=document.get("command"),
        args=list(document.get("args") or []),
        env_encrypted=document.get("env_encrypted"),
        headers_encrypted=document.get("headers_encrypted"),
        auth_type=MCPAuthType(document.get("auth_type", MCPAuthType.NONE.value)),
        client_metadata_url=document.get("client_metadata_url"),
        requires_approval=bool(document.get("requires_approval", False)),
        enabled=bool(document.get("enabled", True)),
        created_at=_as_datetime(document.get("created_at")),
        updated_at=_as_datetime(document.get("updated_at")),
    )


def _flow_record(document: dict[str, Any]) -> OAuthFlowRecord:
    return OAuthFlowRecord(
        flow_id=str(document["flow_id"]),
        user_id=str(document["user_id"]),
        server_id=str(document["server_id"]),
        status=MCPFlowStatus(document["status"]),
        auth_url=document.get("auth_url"),
        state=document.get("state"),
        authorization_code=document.get("authorization_code"),
        issuer=document.get("issuer"),
        error=document.get("error"),
        created_at=_as_datetime(document.get("created_at")),
        expires_at=_as_datetime(document.get("expires_at")),
    )


def _approval_record(document: dict[str, Any]) -> ApprovalRecord:
    return ApprovalRecord(
        approval_id=str(document["approval_id"]),
        user_id=str(document["user_id"]),
        server_id=str(document["server_id"]),
        tool_name=str(document["tool_name"]),
        arguments=dict(document.get("arguments") or {}),
        status=MCPApprovalStatus(document["status"]),
        created_at=_as_datetime(document.get("created_at")),
        expires_at=_as_datetime(document.get("expires_at")),
        used_at=document.get("used_at"),
    )


class MCPServerRepository:
    def __init__(self, database: AsyncDatabase) -> None:
        self._collection = database.mcp_servers

    async def list(self, user_id: str) -> list[MCPServerRecord]:
        try:
            documents = await self._collection.find({"user_id": user_id}).sort(
                "created_at", DESCENDING
            ).to_list(length=100)
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return [_server_record(document) for document in documents]

    async def get(self, user_id: str, server_id: str) -> MCPServerRecord | None:
        try:
            document = await self._collection.find_one(
                {"_id": server_id, "user_id": user_id}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _server_record(document) if document else None

    async def count(self, user_id: str) -> int:
        try:
            return await self._collection.count_documents({"user_id": user_id})
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc

    async def create(
        self,
        user_id: str,
        *,
        name: str,
        description: str | None,
        transport: MCPTransport,
        url: str | None,
        command: str | None,
        args: list[str],
        env_encrypted: str | None,
        headers_encrypted: str | None,
        auth_type: MCPAuthType,
        client_metadata_url: str | None,
        requires_approval: bool,
        enabled: bool,
    ) -> MCPServerRecord:
        now = utcnow()
        document = {
            "_id": str(uuid4()),
            "user_id": user_id,
            "name": name,
            "description": description,
            "transport": transport.value,
            "url": url,
            "command": command,
            "args": args,
            "env_encrypted": env_encrypted,
            "headers_encrypted": headers_encrypted,
            "auth_type": auth_type.value,
            "client_metadata_url": client_metadata_url,
            "requires_approval": requires_approval,
            "enabled": enabled,
            "created_at": now,
            "updated_at": now,
        }
        try:
            await self._collection.insert_one(document)
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _server_record(document)

    async def update(
        self,
        user_id: str,
        server_id: str,
        fields: dict[str, Any],
    ) -> MCPServerRecord | None:
        if fields:
            fields["updated_at"] = utcnow()
            try:
                await self._collection.update_one(
                    {"_id": server_id, "user_id": user_id},
                    {"$set": fields},
                )
            except PyMongoError as exc:
                raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return await self.get(user_id, server_id)

    async def delete(self, user_id: str, server_id: str) -> bool:
        try:
            result = await self._collection.delete_one(
                {"_id": server_id, "user_id": user_id}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return result.deleted_count > 0


class OAuthCredentialRepository:
    def __init__(self, database: AsyncDatabase) -> None:
        self._collection = database.mcp_oauth_credentials

    async def get(self, user_id: str, server_id: str) -> dict[str, Any] | None:
        try:
            return await self._collection.find_one(
                {"user_id": user_id, "server_id": server_id}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc

    async def upsert(
        self,
        user_id: str,
        server_id: str,
        fields: dict[str, Any],
    ) -> None:
        try:
            await self._collection.update_one(
                {"user_id": user_id, "server_id": server_id},
                {
                    "$set": {**fields, "updated_at": utcnow()},
                    "$setOnInsert": {"created_at": utcnow()},
                },
                upsert=True,
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc

    async def delete(self, user_id: str, server_id: str) -> None:
        try:
            await self._collection.delete_one(
                {"user_id": user_id, "server_id": server_id}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc


class OAuthFlowRepository:
    def __init__(self, database: AsyncDatabase) -> None:
        self._collection = database.mcp_oauth_flows

    async def create(self, flow: OAuthFlowRecord) -> None:
        document = {
            "_id": flow.flow_id,
            "flow_id": flow.flow_id,
            "user_id": flow.user_id,
            "server_id": flow.server_id,
            "status": flow.status.value,
            "auth_url": flow.auth_url,
            "state": flow.state,
            "authorization_code": flow.authorization_code,
            "issuer": flow.issuer,
            "error": flow.error,
            "created_at": flow.created_at,
            "expires_at": flow.expires_at,
        }
        try:
            await self._collection.insert_one(document)
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc

    async def get(self, flow_id: str) -> OAuthFlowRecord | None:
        try:
            document = await self._collection.find_one({"flow_id": flow_id})
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _flow_record(document) if document else None

    async def get_by_state(self, user_id: str, state: str) -> OAuthFlowRecord | None:
        try:
            document = await self._collection.find_one(
                {"user_id": user_id, "state": state}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _flow_record(document) if document else None

    async def update(self, flow_id: str, fields: dict[str, Any]) -> None:
        try:
            await self._collection.update_one(
                {"flow_id": flow_id},
                {"$set": fields},
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc


class ApprovalRepository:
    def __init__(self, database: AsyncDatabase) -> None:
        self._collection = database.mcp_approvals

    async def create(
        self,
        user_id: str,
        server_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        expires_at: datetime,
    ) -> ApprovalRecord:
        now = utcnow()
        document = {
            "_id": str(uuid4()),
            "approval_id": str(uuid4()),
            "user_id": user_id,
            "server_id": server_id,
            "tool_name": tool_name,
            "arguments": arguments,
            "status": MCPApprovalStatus.PENDING.value,
            "created_at": now,
            "expires_at": expires_at,
            "used_at": None,
        }
        try:
            await self._collection.insert_one(document)
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _approval_record(document)

    async def get(self, user_id: str, approval_id: str) -> ApprovalRecord | None:
        try:
            document = await self._collection.find_one(
                {"approval_id": approval_id, "user_id": user_id}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _approval_record(document) if document else None

    async def decide(
        self,
        user_id: str,
        approval_id: str,
        approved: bool,
    ) -> ApprovalRecord | None:
        status = (
            MCPApprovalStatus.APPROVED
            if approved
            else MCPApprovalStatus.DENIED
        )
        try:
            result = await self._collection.update_one(
                {
                    "approval_id": approval_id,
                    "user_id": user_id,
                    "status": MCPApprovalStatus.PENDING.value,
                    "expires_at": {"$gt": utcnow()},
                },
                {"$set": {"status": status.value, "decided_at": utcnow()}},
            )
            if result.matched_count == 0:
                return None
            document = await self._collection.find_one(
                {"approval_id": approval_id, "user_id": user_id}
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _approval_record(document) if document else None

    async def consume(self, user_id: str, approval_id: str) -> ApprovalRecord | None:
        try:
            document = await self._collection.find_one_and_update(
                {
                    "approval_id": approval_id,
                    "user_id": user_id,
                    "status": MCPApprovalStatus.APPROVED.value,
                    "expires_at": {"$gt": utcnow()},
                },
                {
                    "$set": {
                        "status": MCPApprovalStatus.USED.value,
                        "used_at": utcnow(),
                    }
                },
                return_document=ReturnDocument.AFTER,
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return _approval_record(document) if document else None


class ExecutionRepository:
    def __init__(self, database: AsyncDatabase) -> None:
        self._collection = database.mcp_executions

    async def create(
        self,
        user_id: str,
        server_id: str,
        server_name: str,
        tool_name: str,
    ) -> str:
        execution_id = str(uuid4())
        try:
            await self._collection.insert_one(
                {
                    "_id": execution_id,
                    "user_id": user_id,
                    "server_id": server_id,
                    "server_name": server_name,
                    "tool_name": tool_name,
                    "status": "running",
                    "started_at": utcnow(),
                    "finished_at": None,
                    "duration_ms": None,
                    "error": None,
                }
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
        return execution_id

    async def finish(
        self,
        execution_id: str,
        *,
        status: str,
        duration_ms: int,
        error: str | None,
    ) -> None:
        try:
            await self._collection.update_one(
                {"_id": execution_id},
                {
                    "$set": {
                        "status": status,
                        "finished_at": utcnow(),
                        "duration_ms": duration_ms,
                        "error": error,
                    }
                },
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc

    async def list(self, user_id: str, limit: int) -> list[dict[str, Any]]:
        try:
            return await self._collection.find({"user_id": user_id}).sort(
                "started_at", DESCENDING
            ).limit(limit).to_list(length=limit)
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc


class ActivityRepository:
    def __init__(self, database: AsyncDatabase) -> None:
        self._collection = database.mcp_activity

    async def record(
        self,
        user_id: str,
        kind: str,
        message: str,
        *,
        server_id: str | None = None,
        server_name: str | None = None,
    ) -> None:
        try:
            await self._collection.insert_one(
                {
                    "_id": str(uuid4()),
                    "user_id": user_id,
                    "kind": kind,
                    "message": message,
                    "server_id": server_id,
                    "server_name": server_name,
                    "created_at": utcnow(),
                }
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc

    async def list(self, user_id: str, limit: int) -> list[dict[str, Any]]:
        try:
            return await self._collection.find({"user_id": user_id}).sort(
                "created_at", DESCENDING
            ).limit(limit).to_list(length=limit)
        except PyMongoError as exc:
            raise MCPUnavailableError("MCP storage is unavailable.") from exc
