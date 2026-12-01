from pathlib import Path
from typing import Literal, List, Dict
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel
import os
from dataclasses import dataclass, field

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

@dataclass(frozen=True)
class DatabaseConfig:
    url: str = "sqlite:///data/processed/tickets.db"
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10

    @classmethod
    def from_dict(cls, data: dict) -> "DatabaseConfig":
        raw = data or {}
        # Environment variable takes precedence for production deployments
        db_url = os.getenv("DATABASE_URL") or raw.get("url", cls.url)
        return cls(
            url=db_url,
            echo=bool(raw.get("echo", False)),
            pool_size=int(raw.get("pool_size", 5)),
            max_overflow=int(raw.get("max_overflow", 10)),
        )

@dataclass(frozen=True)
class SheetsConfig:
    tickets: str = "tickets"
    service_catalog: str = "service_catalog"
    change_log: str = "change_log"

    @classmethod
    def from_dict(cls, data: dict) -> "SheetsConfig":
        raw = data or {}
        return cls(
            tickets=str(raw.get("tickets", cls.tickets)),
            service_catalog=str(raw.get("service_catalog", cls.service_catalog)),
            change_log=str(raw.get("change_log", cls.change_log)),
        )


@dataclass(frozen=True)
class CleaningConfig:
    service_typo_map: Dict[str, str] = field(default_factory=dict)
    stub_resolutions: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "CleaningConfig":
        raw = data or {}
        return cls(
            service_typo_map=dict(raw.get("service_typo_map", {})),
            stub_resolutions=[s.lower().strip() for s in raw.get("stub_resolutions", [])],
        )

class AppConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    sheets: SheetsConfig
    cleaning: CleaningConfig
    llm: LLMConfig
    database: DatabaseConfig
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