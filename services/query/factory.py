import os

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

PROVIDER_API_KEY_ENV: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "cloud-ollama": "OLLAMA_API_KEY",
    "openai": "OPENAI_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

DEFAULT_TEMPERATURE = 0.3


def resolve_api_key(provider: str, api_key: str | None) -> str | None:
    if api_key:
        return api_key
    env_name = PROVIDER_API_KEY_ENV.get(provider)
    return os.getenv(env_name) if env_name else None


def create_chat_llm(
    provider: str,
    model: str,
    base_url: str,
    api_key: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatOpenAI:
    resolved_key = resolve_api_key(provider, api_key)
    options = {
        "model": model,
        "temperature": temperature,
        "base_url": base_url,
    }
    if resolved_key:
        options["api_key"] = resolved_key
    return ChatOpenAI(**options)


def build_history_messages(
    history: list[dict] | None,
    question: str,
) -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for message in history or []:
        role = message.get("role")
        content = message.get("content")
        if not content or role not in {"user", "assistant"}:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=question))
    return messages
