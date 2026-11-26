import os
from langchain_core.language_models.chat_models import BaseChatModel
from src.core.config import LLMConfig


def get_llm(cfg: LLMConfig) -> BaseChatModel:
    if cfg.provider == "groq":
        from langchain_groq import ChatGroq

        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY is missing in .env")
        return ChatGroq(
            model=cfg.model,
            temperature=cfg.temperature,
            max_retries=cfg.max_retries,
        )

    if cfg.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=cfg.model,
            temperature=cfg.temperature,
            max_retries=cfg.max_retries,
        )

    if cfg.provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.model,
            temperature=cfg.temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {cfg.provider}")