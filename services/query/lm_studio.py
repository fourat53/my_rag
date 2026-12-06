from .factory import build_history_messages, create_chat_llm


def get_llm(model: str, base_url: str):
    return create_chat_llm("lm-studio", model, base_url)


def query_stream(
    question: str,
    model: str,
    base_url: str | None = None,
    history: list[dict] | None = None,
    api_key: str | None = None,
):
    llm = get_llm(model, base_url)
    for chunk in llm.stream(build_history_messages(history, question)):
        if chunk.content:
            yield chunk.content
