import base64
import hashlib
import hmac
import json
import os
import time

from functools import lru_cache
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import Request

from .config import get_settings
from .errors import MCPForbiddenError, MCPUnavailableError

ALGORITHM_VERSION = "v1"
KEY_BYTES = 32
IV_BYTES = 12
KEY_SALT = b"chat-example:api-keys:v1"
SIGNATURE_HEADER = "X-MCP-Signature"
USER_HEADER = "X-MCP-User"
TIMESTAMP_HEADER = "X-MCP-Timestamp"
MAX_CLOCK_SKEW_SECONDS = 60


def _derive_key(secret: str) -> bytes:
    return hashlib.scrypt(
        secret.encode("utf-8"),
        salt=KEY_SALT,
        n=16384,
        r=8,
        p=1,
        dklen=KEY_BYTES,
        maxmem=64 * 1024 * 1024,
    )


class Encryptor:
    def __init__(self, secret: str) -> None:
        self._key = _derive_key(secret)

    def encrypt_text(self, plaintext: str) -> str:
        iv = os.urandom(IV_BYTES)
        ciphertext = AESGCM(self._key).encrypt(iv, plaintext.encode("utf-8"), None)
        return ":".join(
            [
                ALGORITHM_VERSION,
                base64.b64encode(iv).decode("ascii"),
                base64.b64encode(ciphertext[-16:]).decode("ascii"),
                base64.b64encode(ciphertext[:-16]).decode("ascii"),
            ]
        )

    def decrypt_text(self, stored: str) -> str:
        parts = stored.split(":")
        if len(parts) != 4 or parts[0] != ALGORITHM_VERSION:
            raise ValueError("Invalid encrypted value format")
        _, iv_part, tag_part, ciphertext_part = parts
        iv = base64.b64decode(iv_part)
        tag = base64.b64decode(tag_part)
        ciphertext = base64.b64decode(ciphertext_part)
        plaintext = AESGCM(self._key).decrypt(iv, ciphertext + tag, None)
        return plaintext.decode("utf-8")

    def encrypt_json(self, value: Any) -> str:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return self.encrypt_text(serialized)

    def decrypt_json(self, stored: str) -> Any:
        return json.loads(self.decrypt_text(stored))


@lru_cache
def get_encryptor() -> Encryptor:
    secret = get_settings().encryption_secret
    if not secret:
        raise MCPUnavailableError(
            "MCP encryption is not configured. Set MCP_ENCRYPTION_SECRET."
        )
    return Encryptor(secret)


def sign_internal_request(
    secret: str,
    user_id: str,
    method: str,
    path_with_query: str,
    timestamp: int | None = None,
) -> tuple[str, str]:
    issued_at = timestamp if timestamp is not None else int(time.time())
    message = f"{user_id}.{issued_at}.{method.upper()}.{path_with_query}"
    signature = hmac.new(
        secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return str(issued_at), signature


async def require_internal_user(request: Request) -> str:
    secret = get_settings().internal_secret
    if not secret:
        raise MCPUnavailableError(
            "Internal MCP authentication is not configured. Set MCP_INTERNAL_SECRET."
        )

    user_id = request.headers.get(USER_HEADER)
    timestamp = request.headers.get(TIMESTAMP_HEADER)
    signature = request.headers.get(SIGNATURE_HEADER)
    if not user_id or not timestamp or not signature:
        raise MCPForbiddenError("Missing internal authentication headers.")

    try:
        issued_at = int(timestamp)
    except ValueError as exc:
        raise MCPForbiddenError("Invalid internal authentication timestamp.") from exc

    if abs(time.time() - issued_at) > MAX_CLOCK_SKEW_SECONDS:
        raise MCPForbiddenError("Expired internal authentication timestamp.")

    query = request.url.query
    target = request.url.path + (f"?{query}" if query else "")
    message = f"{user_id}.{timestamp}.{request.method.upper()}.{target}"
    expected = hmac.new(
        secret.encode("utf-8"),
        message.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected, signature):
        raise MCPForbiddenError("Invalid internal authentication signature.")

    return user_id
