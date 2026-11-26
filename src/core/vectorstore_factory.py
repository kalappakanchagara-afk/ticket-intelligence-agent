from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from src.core.config import VectorStoreConfig


def build_vectorstore(
    documents: List[Document],
    embeddings: Embeddings,
    cfg: VectorStoreConfig,
    persist_dir: str,
) -> VectorStore:
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    if cfg.provider == "chroma":
        from langchain_chroma import Chroma

        return Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=cfg.collection_name,
            persist_directory=persist_dir,
        )

    if cfg.provider == "faiss":
        from langchain_community.vectorstores import FAISS

        store = FAISS.from_documents(documents, embeddings)
        store.save_local(persist_dir)
        return store

    raise ValueError(f"Unsupported vectorstore provider: {cfg.provider}")


def load_vectorstore(
    embeddings: Embeddings,
    cfg: VectorStoreConfig,
    persist_dir: str,
) -> VectorStore:
    if cfg.provider == "chroma":
        from langchain_chroma import Chroma

        return Chroma(
            collection_name=cfg.collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )

    if cfg.provider == "faiss":
        from langchain_community.vectorstores import FAISS

        return FAISS.load_local(
            persist_dir, embeddings, allow_dangerous_deserialization=True
        )

    raise ValueError(f"Unsupported vectorstore provider: {cfg.provider}")