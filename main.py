from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

import logging
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import chat_router, models_router, query_router, rag_router
from services.mcp import (
    MCPApplicationService,
    MCPError,
    get_settings,
    mcp_router,
)
from services.mcp.mongo import MongoStore
from services.mcp.security import get_encryptor
from services.rag import EmbeddingRateLimitError

logger = logging.getLogger("my_rag")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store: MongoStore | None = None
    if settings.mongodb_url:
        try:
            store = MongoStore.create(settings)
            await store.ensure_indexes()
        except Exception:
            logger.exception("MCP storage initialization failed")
            if store is not None:
                await store.close()
                store = None
        if store is not None:
            try:
                encryptor = get_encryptor()
            except MCPError:
                encryptor = None
            app.state.mcp_service = MCPApplicationService(
                settings,
                store.database,
                encryptor,
            )
        else:
            app.state.mcp_service = None
    else:
        app.state.mcp_service = None
    try:
        yield
    finally:
        service = getattr(app.state, "mcp_service", None)
        if service is not None:
            await service.close()
        if store is not None:
            await store.close()


app = FastAPI(title="Chat AI Microservice", lifespan=lifespan)

origins = [os.getenv("NEXT_PUBLIC_URL")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(MCPError)
async def handle_mcp_error(request: Request, exc: MCPError) -> JSONResponse:
    content: dict[str, object] = {
        "detail": exc.message,
        "code": exc.code,
    }
    if exc.details is not None:
        content["details"] = exc.details
    return JSONResponse(status_code=exc.status_code, content=content)


@app.exception_handler(EmbeddingRateLimitError)
async def handle_embedding_rate_limit(
    request: Request, exc: EmbeddingRateLimitError
) -> JSONResponse:
    logger.warning("Embedding rate limit reached on %s", request.url.path)
    return JSONResponse(status_code=429, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected error occurred while processing the request."
        },
    )


@app.get("/")
async def root() -> dict[str, str]:
    return {"status": "ok", "message": "Chat AI Microservice is running"}


app.include_router(rag_router)
app.include_router(query_router)
app.include_router(chat_router)
app.include_router(models_router)
app.include_router(mcp_router)
