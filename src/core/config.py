from pathlib import Path
from typing import Literal
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


class ProjectConfig(BaseModel):
    seed: int = 42
    num_tickets: int = 800


class PathsConfig(BaseModel):
    raw_tickets: str
    raw_changes_assets: str
    sqlite_db: str
    vectorstore_dir: str
    answer_key: str
    rag_eval_set: str
    agent_logs_dir: str


class LLMConfig(BaseModel):
    provider: Literal["groq", "openai", "ollama"] = "groq"
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0
    max_retries: int = 3
    request_delay_sec: float = 1.5


class EmbeddingsConfig(BaseModel):
    provider: Literal["huggingface"] = "huggingface"
    model: str = "BAAI/bge-small-en-v1.5"
    device: str = "cpu"


class VectorStoreConfig(BaseModel):
    provider: Literal["chroma", "faiss"] = "chroma"
    collection_name: str = "service_tickets"


class RetrievalConfig(BaseModel):
    strategy: Literal["dense", "hybrid", "hybrid_rerank"] = "hybrid"
    top_k: int = 5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class AgentConfig(BaseModel):
    max_steps: int = 8
    confidence_threshold: Literal["low", "medium", "high"] = "medium"


class AppConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    llm: LLMConfig
    embeddings: EmbeddingsConfig
    vectorstore: VectorStoreConfig
    retrieval: RetrievalConfig
    agent: AgentConfig


def load_config(path: str = "config.yaml") -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig(**raw)