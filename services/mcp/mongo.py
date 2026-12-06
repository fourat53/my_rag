import logging

from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.asynchronous.mongo_client import AsyncMongoClient

from .config import MCPSettings
from .errors import MCPUnavailableError

logger = logging.getLogger(__name__)


class MongoStore:
    def __init__(self, client: AsyncMongoClient, database: AsyncDatabase) -> None:
        self._client = client
        self.database = database

    @classmethod
    def create(cls, settings: MCPSettings) -> "MongoStore":
        if not settings.mongodb_url:
            raise MCPUnavailableError(
                "MCP storage is not configured. Set MONGODB_URL."
            )
        client: AsyncMongoClient = AsyncMongoClient(
            settings.mongodb_url,
            tz_aware=True,
            serverSelectionTimeoutMS=5000,
        )
        return cls(client, client[settings.mongodb_db])

    async def ensure_indexes(self) -> None:
        await self.database.mcp_servers.create_indexes(
            [
                IndexModel(
                    [("user_id", ASCENDING), ("created_at", DESCENDING)],
                    name="user_created",
                )
            ]
        )
        await self.database.mcp_oauth_credentials.create_indexes(
            [
                IndexModel(
                    [("user_id", ASCENDING), ("server_id", ASCENDING)],
                    name="user_server",
                    unique=True,
                )
            ]
        )
        await self.database.mcp_oauth_flows.create_indexes(
            [
                IndexModel([("flow_id", ASCENDING)], name="flow_id", unique=True),
                IndexModel(
                    [("user_id", ASCENDING), ("state", ASCENDING)],
                    name="user_state",
                ),
                IndexModel(
                    [("expires_at", ASCENDING)],
                    name="expires_at_ttl",
                    expireAfterSeconds=0,
                ),
            ]
        )
        await self.database.mcp_approvals.create_indexes(
            [
                IndexModel(
                    [("approval_id", ASCENDING)],
                    name="approval_id",
                    unique=True,
                ),
                IndexModel(
                    [("user_id", ASCENDING), ("created_at", DESCENDING)],
                    name="user_created",
                ),
                IndexModel(
                    [("expires_at", ASCENDING)],
                    name="expires_at_ttl",
                    expireAfterSeconds=0,
                ),
            ]
        )
        await self.database.mcp_executions.create_indexes(
            [
                IndexModel(
                    [("user_id", ASCENDING), ("started_at", DESCENDING)],
                    name="user_started",
                )
            ]
        )
        await self.database.mcp_activity.create_indexes(
            [
                IndexModel(
                    [("user_id", ASCENDING), ("created_at", DESCENDING)],
                    name="user_created",
                )
            ]
        )

    async def close(self) -> None:
        await self._client.close()
