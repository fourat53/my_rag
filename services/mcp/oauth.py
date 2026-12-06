from collections.abc import Awaitable, Callable

from mcp.client.auth import (
    AuthorizationCodeResult,
    OAuthClientProvider,
    TokenStorage,
)
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

from .config import MCPSettings
from .models import ResolvedServer
from .repository import OAuthCredentialRepository
from .security import Encryptor


class MongoTokenStorage(TokenStorage):
    def __init__(
        self,
        repository: OAuthCredentialRepository,
        encryptor: Encryptor,
        user_id: str,
        server_id: str,
    ) -> None:
        self._repository = repository
        self._encryptor = encryptor
        self._user_id = user_id
        self._server_id = server_id

    async def get_tokens(self) -> OAuthToken | None:
        document = await self._repository.get(self._user_id, self._server_id)
        if not document:
            return None
        encrypted = document.get("tokens_encrypted")
        if not isinstance(encrypted, str) or not encrypted:
            return None
        return OAuthToken.model_validate_json(
            self._encryptor.decrypt_text(encrypted)
        )

    async def set_tokens(self, tokens: OAuthToken) -> None:
        await self._repository.upsert(
            self._user_id,
            self._server_id,
            {
                "tokens_encrypted": self._encryptor.encrypt_text(
                    tokens.model_dump_json()
                )
            },
        )

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        document = await self._repository.get(self._user_id, self._server_id)
        if not document:
            return None
        encrypted = document.get("client_info_encrypted")
        if not isinstance(encrypted, str) or not encrypted:
            return None
        return OAuthClientInformationFull.model_validate_json(
            self._encryptor.decrypt_text(encrypted)
        )

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        await self._repository.upsert(
            self._user_id,
            self._server_id,
            {
                "client_info_encrypted": self._encryptor.encrypt_text(
                    client_info.model_dump_json()
                )
            },
        )

    async def clear(self) -> None:
        await self._repository.delete(self._user_id, self._server_id)


def build_oauth_provider(
    server: ResolvedServer,
    settings: MCPSettings,
    storage: MongoTokenStorage,
    redirect_handler: Callable[[str], Awaitable[None]],
    callback_handler: Callable[[], Awaitable[AuthorizationCodeResult]],
) -> OAuthClientProvider:
    if not server.url:
        raise ValueError("OAuth requires a remote MCP server URL")
    metadata = OAuthClientMetadata(
        redirect_uris=[settings.oauth_callback_url],
        client_name="Chat AI",
        application_type=(
            "native" if "localhost" in settings.oauth_callback_url else "web"
        ),
        token_endpoint_auth_method="none",
    )
    return OAuthClientProvider(
        server_url=server.url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
        client_metadata_url=server.client_metadata_url,
    )
