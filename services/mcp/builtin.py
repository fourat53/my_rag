import json

from mcp import types
from mcp.server import MCPServer

from .library import LibraryService

LIBRARY_COPILOT_ID = "library-copilot"
LIBRARY_COPILOT_NAME = "Library Copilot"
LIBRARY_COPILOT_DESCRIPTION = (
    "Search and read the documents in your personal file library."
)


def build_library_copilot_server(library: LibraryService) -> MCPServer:
    server = MCPServer(
        name=LIBRARY_COPILOT_ID,
        title=LIBRARY_COPILOT_NAME,
        description=LIBRARY_COPILOT_DESCRIPTION,
        instructions=(
            "Use these tools when the user asks about their own documents. "
            "Search before answering, cite document names, and say when the "
            "library does not contain an answer."
        ),
    )

    @server.tool(
        name="list_documents",
        title="List library documents",
        description=(
            "List the documents in the user's library. Optionally filter by a "
            "file name fragment."
        ),
        annotations=types.ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            open_world_hint=False,
        ),
    )
    async def list_documents(query: str = "") -> str:
        documents = await library.list_documents(query)
        return json.dumps(
            {"documents": [document.to_payload() for document in documents]},
            ensure_ascii=False,
        )

    @server.tool(
        name="search_documents",
        title="Search library documents",
        description=(
            "Semantically search the user's library and return relevant "
            "snippets with document names and similarity scores."
        ),
        annotations=types.ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            open_world_hint=False,
        ),
    )
    async def search_documents(
        query: str,
        top_k: int = 5,
        document_names: list[str] | None = None,
    ) -> str:
        hits = await library.search(query, top_k, document_names)
        return json.dumps(
            {"results": [hit.to_payload() for hit in hits]},
            ensure_ascii=False,
        )

    @server.tool(
        name="read_document",
        title="Read a library document",
        description=(
            "Read the extracted text of one library document by file name or "
            "index id. Use this after search when the snippets are not enough."
        ),
        annotations=types.ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            open_world_hint=False,
        ),
    )
    async def read_document(document: str, max_chars: int = 15000) -> str:
        result = await library.read_document(document, max_chars)
        return json.dumps(result.to_payload(), ensure_ascii=False)

    return server
