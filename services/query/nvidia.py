from .factory import build_history_messages, create_chat_llm


def get_llm(model: str, base_url: str, api_key: str | None = None):
    return create_chat_llm("nvidia", model, base_url, api_key)


def query_stream(
    question: str,
    model: str,
    base_url: str,
    history: list[dict] | None = None,
    api_key: str | None = None,
):
    llm = get_llm(model, base_url, api_key)
    try:
        for chunk in llm.stream(build_history_messages(history, question)):
            if chunk.content:
                yield chunk.content
    except Exception as exc:
        yield f"\n[error] NVIDIA request failed: {exc!s}\n"
