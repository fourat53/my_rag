import re

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from anyio import to_thread
from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from services.rag import (
    RetrievedChunk,
    fetch_document_chunks,
    similarity_search_with_index,
)

from .errors import MCPNotFoundError, MCPUnavailableError, MCPValidationError

MAX_LISTED_DOCUMENTS = 100
MAX_SEARCH_TOP_K = 10
MAX_SNIPPET_CHARS = 1200
MAX_READ_CHARS = 15000
MIN_READ_CHARS = 1000
MAX_QUERY_CHARS = 500


@dataclass(frozen=True)
class LibraryDocument:
    index_id: str
    file_name: str
    file_type: str
    file_size: int
    updated_at: datetime

    def to_payload(self) -> dict[str, Any]:
        return {
            "index_id": self.index_id,
            "file_name": self.file_name,
            "file_type": self.file_type,
            "file_size": self.file_size,
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(frozen=True)
class LibrarySearchHit:
    index_id: str
    file_name: str
    score: float
    snippet: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "index_id": self.index_id,
            "file_name": self.file_name,
            "score": round(self.score, 6),
            "snippet": self.snippet,
        }


@dataclass(frozen=True)
class LibraryReadResult:
    document: LibraryDocument
    text: str
    truncated: bool

    def to_payload(self) -> dict[str, Any]:
        return {
            **self.document.to_payload(),
            "text": self.text,
            "truncated": self.truncated,
        }


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    return datetime.now(UTC)


def _to_document(raw: dict[str, Any]) -> LibraryDocument:
    index_id = raw.get("indexId")
    if not isinstance(index_id, str) or not index_id:
        raise MCPUnavailableError("A library document is missing its index id.")
    return LibraryDocument(
        index_id=index_id,
        file_name=str(raw.get("fileName") or "Untitled document"),
        file_type=str(raw.get("fileType") or ""),
        file_size=int(raw.get("fileSize") or 0),
        updated_at=_as_datetime(raw.get("updatedAt") or raw.get("createdAt")),
    )


def _to_object_id(user_id: str) -> ObjectId:
    try:
        return ObjectId(user_id)
    except (InvalidId, TypeError) as exc:
        raise MCPValidationError("Invalid user identifier.") from exc


class LibraryService:
    def __init__(self, user_id: str, database: AsyncDatabase) -> None:
        self._user_id = user_id
        self._user_object_id = _to_object_id(user_id)
        self._files = database.files

    async def _fetch_documents(self, query: str | None = None) -> list[LibraryDocument]:
        filter_document: dict[str, Any] = {
            "userId": self._user_object_id,
            "status": "ready",
        }
        normalized_query = (query or "").strip()
        if normalized_query:
            filter_document["fileName"] = {
                "$regex": re.escape(normalized_query[:MAX_QUERY_CHARS]),
                "$options": "i",
            }
        try:
            documents = await self._files.find(
                filter_document,
                {
                    "indexId": 1,
                    "fileName": 1,
                    "fileType": 1,
                    "fileSize": 1,
                    "updatedAt": 1,
                    "createdAt": 1,
                },
            ).sort("updatedAt", DESCENDING).limit(MAX_LISTED_DOCUMENTS).to_list(
                length=MAX_LISTED_DOCUMENTS
            )
        except PyMongoError as exc:
            raise MCPUnavailableError("The document library is unavailable.") from exc
        return [_to_document(document) for document in documents]

    async def list_documents(self, query: str | None = None) -> list[LibraryDocument]:
        return await self._fetch_documents(query)

    async def _resolve_documents(
        self,
        names: list[str] | None,
    ) -> list[LibraryDocument]:
        documents = await self._fetch_documents()
        if not names:
            return documents
        normalized = {
            name.strip().casefold()
            for name in names
            if isinstance(name, str) and name.strip()
        }
        if not normalized:
            return documents
        return [
            document
            for document in documents
            if document.file_name.casefold() in normalized
        ]

    async def search(
        self,
        query: str,
        top_k: int,
        document_names: list[str] | None = None,
    ) -> list[LibrarySearchHit]:
        normalized_query = query.strip()
        if not normalized_query:
            raise MCPValidationError("A search query is required.")
        if len(normalized_query) > MAX_QUERY_CHARS:
            raise MCPValidationError("The search query is too long.")
        limit = max(1, min(int(top_k), MAX_SEARCH_TOP_K))
        documents = await self._resolve_documents(document_names)
        if not documents:
            return []
        by_index_id = {document.index_id: document for document in documents}
        chunks = await _run_vector_search(
            normalized_query,
            limit,
            list(by_index_id),
        )
        hits: list[LibrarySearchHit] = []
        for chunk in chunks:
            if not chunk.index_id:
                continue
            document = by_index_id.get(chunk.index_id)
            if document is None:
                continue
            hits.append(
                LibrarySearchHit(
                    index_id=chunk.index_id,
                    file_name=document.file_name,
                    score=chunk.score,
                    snippet=chunk.content[:MAX_SNIPPET_CHARS],
                )
            )
        return hits

    async def read_document(
        self,
        document_reference: str,
        max_chars: int,
    ) -> LibraryReadResult:
        reference = document_reference.strip()
        if not reference:
            raise MCPValidationError("A document name or index id is required.")
        documents = await self._fetch_documents()
        document = _match_document(documents, reference)
        if document is None:
            raise MCPNotFoundError("The requested document was not found.")
        limit = max(MIN_READ_CHARS, min(int(max_chars), MAX_READ_CHARS))
        chunks = await _run_fetch_chunks(document.index_id)
        text = "\n\n".join(chunks)
        truncated = len(text) > limit
        return LibraryReadResult(
            document=document,
            text=text[:limit],
            truncated=truncated,
        )


def _match_document(
    documents: list[LibraryDocument],
    reference: str,
) -> LibraryDocument | None:
    for document in documents:
        if document.index_id == reference:
            return document
    normalized = reference.casefold()
    for document in documents:
        if document.file_name.casefold() == normalized:
            return document
    for document in documents:
        if normalized in document.file_name.casefold():
            return document
    return None


async def _run_vector_search(
    query: str,
    top_k: int,
    index_ids: list[str],
) -> list[RetrievedChunk]:
    return await to_thread.run_sync(
        similarity_search_with_index,
        query,
        top_k,
        index_ids,
    )


async def _run_fetch_chunks(index_id: str) -> list[str]:
    return await to_thread.run_sync(fetch_document_chunks, index_id)


async def resolve_attached_documents(
    database: AsyncDatabase,
    user_id: str,
    index_ids: list[str],
) -> list[LibraryDocument]:
    unique_ids = list(dict.fromkeys(index_ids))
    if not unique_ids:
        return []
    user_object_id = _to_object_id(user_id)
    try:
        documents = await database.files.find(
            {
                "userId": user_object_id,
                "indexId": {"$in": unique_ids},
                "status": "ready",
            },
            {
                "indexId": 1,
                "fileName": 1,
                "fileType": 1,
                "fileSize": 1,
                "updatedAt": 1,
                "createdAt": 1,
            },
        ).to_list(length=len(unique_ids))
    except PyMongoError as exc:
        raise MCPUnavailableError("The document library is unavailable.") from exc
    return [_to_document(document) for document in documents]
