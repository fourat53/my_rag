from pydantic import BaseModel, Field


class AddTextRequest(BaseModel):
    index_id: str
    text: str


class UploadUrlRequest(BaseModel):
    url: str = Field(
        description="Public http(s) URL of the stored file (UploadThing)"
    )
    index_id: str = Field(
        description="Unique id used as Pinecone metadata for every chunk of this file"
    )
    filename: str | None = Field(
        default=None,
        description="Original file name; used to detect the file extension for extraction",
    )


class DeleteTextRequest(BaseModel):
    index_id: str


class ChatMessage(BaseModel):
    role: str
    content: str


class LLMQueryRequest(BaseModel):
    provider: str
    model: str
    question: str
    base_url: str | None = Field(
        default=None,
        description="Per-provider API base URL (from the app's MongoDB), overrides the env fallback",
    )
    api_key: str | None = Field(
        default=None,
        description="Optional per-user API key (from the app's database); overrides the env fallback for this request",
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Prior conversation turns (oldest first), excluding the current question",
    )


class RagQueryRequest(LLMQueryRequest):
    index_ids: list[str] = Field(
        min_length=1,
        description="index_id metadata values; retrieval is scoped to the chunks stored under these documents",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of top chunks to retrieve as document context",
    )
    document_names: list[str] | None = Field(
        default=None,
        description="Names of the linked documents, referenced in the grounding prompt",
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(
        default=5, ge=1, le=100, description="Number of top chunks to return"
    )
    index_ids: list[str] | None = Field(
        default=None,
        description=(
            "Optional index_id metadata values. When provided, retrieval is scoped to the chunks stored under these documents only."
        ),
    )


class LLMChatRequest(LLMQueryRequest):
    mcp_server_ids: list[str] = Field(
        min_length=1,
        max_length=5,
        description="MCP servers selected for this chat request",
    )
    index_ids: list[str] = Field(
        default_factory=list,
        max_length=50,
        description="index_id metadata values of the documents attached to this request",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of top chunks to retrieve from the attached documents",
    )
