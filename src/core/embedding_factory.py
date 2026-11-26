from langchain_core.embeddings import Embeddings
from src.core.config import EmbeddingsConfig


def get_embeddings(cfg: EmbeddingsConfig) -> Embeddings:
    if cfg.provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=cfg.model,
            model_kwargs={"device": cfg.device},
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ValueError(f"Unsupported embedding provider: {cfg.provider}")