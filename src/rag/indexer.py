import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb
from sentence_transformers import SentenceTransformer
from sqlalchemy import select

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger
from src.ingestion.schema import DatabaseManager, tickets_enriched_table

logger = get_logger(__name__)


class TicketVectorIndexer:
    """Builds and incrementally updates the ChromaDB vector index from SQLite tickets_enriched."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        if cfg.vectorstore.provider != "chroma":
            raise ValueError(
                f"Unsupported vectorstore provider '{cfg.vectorstore.provider}'. Expected 'chroma'."
            )

        self.persist_dir = Path(cfg.paths.vectorstore_dir)
        self.collection_name = cfg.vectorstore.collection_name
        self.model_name = cfg.embeddings.model
        self.device = cfg.embeddings.device
        self.batch_size = 64

        self.db_mgr = DatabaseManager(cfg)
        self._embedder: SentenceTransformer | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info(
                "Loading HuggingFace embedding model '%s' on device='%s'...",
                self.model_name,
                self.device,
            )
            self._embedder = SentenceTransformer(self.model_name, device=self.device)
        return self._embedder

    # ------------------------------------------------------------------
    # Public Entrypoint
    # ------------------------------------------------------------------
    def run(self, rebuild: bool = False) -> Dict[str, Any]:
        logger.info("Starting Task 3 Vector Indexing (SQLite tickets_enriched -> ChromaDB)...")
        rows = self._fetch_enriched_tickets()
        if not rows:
            raise RuntimeError(
                "No rows found in 'tickets_enriched'. Run 'python3.12 -m src.ingestion.pipeline' first."
            )

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))

        if rebuild:
            existing_names = [c.name for c in client.list_collections()]
            if self.collection_name in existing_names:
                logger.info("Rebuild requested: deleting existing collection '%s'...", self.collection_name)
                client.delete_collection(name=self.collection_name)

        collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.model_name,
            },
        )

        # Fetch existing content hashes for idempotent incremental upserts
        existing_hashes = self._get_existing_hashes(collection)

        to_upsert_ids: List[str] = []
        to_upsert_docs: List[str] = []
        to_upsert_metas: List[Dict[str, Any]] = []
        skipped_count = 0

        for row in rows:
            tid = str(row["ticket_id"])
            doc_text = self.serialize_ticket(row)
            c_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()

            if not rebuild and existing_hashes.get(tid) == c_hash:
                skipped_count += 1
                continue

            to_upsert_ids.append(tid)
            to_upsert_docs.append(doc_text)
            to_upsert_metas.append(self.build_metadata(row, c_hash))

        # Batch embed and upsert only new/modified tickets
        if to_upsert_ids:
            logger.info(
                "Embedding %d tickets (skipped %d unchanged) in batches of %d...",
                len(to_upsert_ids),
                skipped_count,
                self.batch_size,
            )
            for start in range(0, len(to_upsert_ids), self.batch_size):
                end = start + self.batch_size
                batch_ids = to_upsert_ids[start:end]
                batch_docs = to_upsert_docs[start:end]
                batch_metas = to_upsert_metas[start:end]

                vectors = self.embedder.encode(
                    batch_docs,
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).tolist()

                collection.upsert(
                    ids=batch_ids,
                    embeddings=vectors,
                    documents=batch_docs,
                    metadatas=batch_metas,
                )
        else:
            logger.info("All %d tickets are already up to date in ChromaDB.", skipped_count)

        summary = {
            "vectorstore_provider": self.cfg.vectorstore.provider,
            "persist_dir": str(self.persist_dir),
            "collection_name": self.collection_name,
            "embedding_model": self.model_name,
            "sql_rows_read": len(rows),
            "vectors_upserted": len(to_upsert_ids),
            "vectors_skipped_unchanged": skipped_count,
            "total_vectors_in_collection": collection.count(),
        }
        logger.info("Task 3 Indexing complete:\n%s", json.dumps(summary, indent=2))
        return summary

    # ------------------------------------------------------------------
    # SQL Read & Serialization Helpers
    # ------------------------------------------------------------------
    def _fetch_enriched_tickets(self) -> List[Dict[str, Any]]:
        stmt = select(tickets_enriched_table).order_by(tickets_enriched_table.c.ticket_id)
        with self.db_mgr.engine.connect() as conn:
            result = conn.execute(stmt).mappings().all()
            return [dict(r) for r in result]

    @staticmethod
    def serialize_ticket(row: Dict[str, Any]) -> str:
        """Convert a cleaned SQL row into a structured semantic document (excluding stub/empty fixes)."""
        tier = row.get("tier") or "Unknown"
        owner = row.get("owner_team") or "Unknown"
        lines = [
            f"Ticket: {row['ticket_id']} | Service: {row['affected_service']} ({tier}, Owner: {owner})",
            f"Category: {row['category']} | Priority: {row['priority']} | Environment: {row['environment']}",
            f"Summary: {row['short_description']}",
            f"Symptom Details: {row['description']}",
        ]

        change_id = row.get("related_change_id")
        if change_id:
            c_type = row.get("related_change_type") or "Change"
            c_summary = row.get("related_change_summary") or ""
            rollback = "Yes" if row.get("related_change_rollback_flag") else "No"
            lines.append(f"Related Change: {change_id} ({c_type} - {c_summary}, Rollback: {rollback})")

        # Quality-gated resolution inclusion: exclude one-word stubs ('fixed', 'done') from embeddings
        quality = (row.get("resolution_quality") or "empty").lower()
        notes = (row.get("resolution_notes") or "").strip()
        if quality == "valid" and notes:
            lines.append(f"Verified Resolution: {notes}")
        else:
            lines.append("Verified Resolution: Not documented")

        return "\n".join(lines)

    @staticmethod
    def build_metadata(row: Dict[str, Any], content_hash: str) -> Dict[str, Any]:
        """Build the lean 7-field ChromaDB metadata payload (strictly str/int/float/bool)."""
        created_dt = datetime.strptime(str(row["created_at"]), "%Y-%m-%d %H:%M:%S")
        return {
            "affected_service": str(row["affected_service"]),
            "category": str(row["category"]),
            "priority": str(row["priority"]),
            "resolution_quality": str(row["resolution_quality"]),
            "created_at_ts": int(created_dt.timestamp()),
            "related_change_id": str(row["related_change_id"] or ""),
            "content_hash": content_hash,
        }

    @staticmethod
    def _get_existing_hashes(collection: chromadb.Collection) -> Dict[str, str]:
        if collection.count() == 0:
            return {}
        existing = collection.get(include=["metadatas"])
        hashes: Dict[str, str] = {}
        for tid, meta in zip(existing.get("ids", []), existing.get("metadatas", [])):
            if meta and "content_hash" in meta:
                hashes[tid] = str(meta["content_hash"])
        return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index cleaned SQLite tickets into ChromaDB.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop and recreate the ChromaDB collection before indexing.",
    )
    args = parser.parse_args()

    config = load_config()
    indexer = TicketVectorIndexer(config)
    indexer.run(rebuild=args.rebuild)