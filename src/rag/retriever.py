import argparse
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy import select

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger
from src.ingestion.schema import DatabaseManager, tickets_enriched_table

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9_-]+")


@dataclass
class RetrievedTicket:
    """Hydrated search result combining retrieval scores with authoritative SQLite fields."""

    ticket_id: str
    rank: int
    score: float
    retrieval_strategy: str
    dense_score: Optional[float]
    bm25_score: Optional[float]
    rerank_score: Optional[float]
    ticket_data: Dict[str, Any]


class TicketHybridRetriever:
    """Retrieves relevant historical incidents via metadata pre-filtering, dense+BM25 RRF, cross-encoder reranking, and SQL hydration."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        if cfg.vectorstore.provider != "chroma":
            raise ValueError(
                f"Unsupported vectorstore provider '{cfg.vectorstore.provider}'. Expected 'chroma'."
            )

        self.persist_dir = Path(cfg.paths.vectorstore_dir)
        self.collection_name = cfg.vectorstore.collection_name
        self.embedding_model_name = cfg.embeddings.model
        self.reranker_model_name = cfg.retrieval.reranker_model
        self.device = cfg.embeddings.device
        self.default_strategy = cfg.retrieval.strategy
        self.default_top_k = cfg.retrieval.top_k

        self.db_mgr = DatabaseManager(cfg)
        self._client: Optional[chromadb.ClientAPI] = None
        self._collection: Optional[chromadb.Collection] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._reranker: Optional[CrossEncoder] = None

    # ------------------------------------------------------------------
    # Lazy Model & Collection Loaders
    # ------------------------------------------------------------------
    @property
    def collection(self) -> chromadb.Collection:
        if self._collection is None:
            if not self.persist_dir.exists():
                raise FileNotFoundError(
                    f"Vector store directory not found at '{self.persist_dir}'. "
                    "Run 'python3.12 -m src.rag.indexer' first."
                )
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_collection(name=self.collection_name)
        return self._collection

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info(
                "Loading embedding model '%s' on device='%s'...",
                self.embedding_model_name,
                self.device,
            )
            self._embedder = SentenceTransformer(self.embedding_model_name, device=self.device)
        return self._embedder

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            logger.info(
                "Loading cross-encoder reranker '%s' on device='%s'...",
                self.reranker_model_name,
                self.device,
            )
            self._reranker = CrossEncoder(self.reranker_model_name, device=self.device)
        return self._reranker

    # ------------------------------------------------------------------
    # Public Retrieval API
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        strategy: Optional[str] = None,
        services: Optional[Sequence[str]] = None,
        category: Optional[str] = None,
        priority: Optional[str] = None,
        resolution_quality: Optional[str] = None,
        min_timestamp: Optional[int] = None,
        max_timestamp: Optional[int] = None,
        related_change_id: Optional[str] = None,
    ) -> List[RetrievedTicket]:
        """Search tickets using dense, hybrid (dense + BM25 RRF), or hybrid_rerank strategy."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Search query cannot be empty.")

        k = top_k or self.default_top_k
        active_strategy = strategy or self.default_strategy
        if active_strategy not in {"dense", "hybrid", "hybrid_rerank"}:
            raise ValueError(f"Invalid retrieval strategy: '{active_strategy}'")

        if self.collection.count() == 0:
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' at '{self.persist_dir}' has 0 documents. "
                "Build the vector index before executing retrieval queries."
            )

        where_filter = self._build_where_filter(
            services=services,
            category=category,
            priority=priority,
            resolution_quality=resolution_quality,
            min_timestamp=min_timestamp,
            max_timestamp=max_timestamp,
            related_change_id=related_change_id,
        )

        # Fetch filtered corpus so we know exact eligible count and have docs for BM25
        filtered_corpus = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )
        eligible_ids: List[str] = filtered_corpus.get("ids", [])
        eligible_docs: List[str] = filtered_corpus.get("documents") or []

        if not eligible_ids:
            logger.info("No tickets matched metadata filter: %s", where_filter)
            return []

        candidate_limit = min(len(eligible_ids), max(k * 3, 15))
        doc_lookup = dict(zip(eligible_ids, eligible_docs))

        # 1. Dense Vector Search
        query_vec = self.embedder.encode(
            [clean_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        dense_raw = self.collection.query(
            query_embeddings=query_vec,
            n_results=candidate_limit,
            where=where_filter,
            include=["distances"],
        )
        dense_ids: List[str] = dense_raw["ids"][0]
        dense_distances: List[float] = dense_raw["distances"][0]
        dense_scores: Dict[str, float] = {
            tid: round(1.0 - float(dist), 6)
            for tid, dist in zip(dense_ids, dense_distances)
        }

        # 2. Candidate Ranking (Dense-only vs. Hybrid Dense + BM25 RRF)
        bm25_scores: Dict[str, float] = {}
        if active_strategy == "dense":
            ranked_candidates = [
                (tid, dense_scores[tid]) for tid in dense_ids[:candidate_limit]
            ]
        else:
            bm25_scores = self._compute_bm25_scores(clean_query, eligible_ids, eligible_docs)
            ranked_candidates = self._reciprocal_rank_fusion(
                dense_ids=dense_ids,
                bm25_scores=bm25_scores,
                limit=candidate_limit,
            )

        # 3. Optional Cross-Encoder Re-Ranking
        rerank_scores: Dict[str, float] = {}
        if active_strategy == "hybrid_rerank" and ranked_candidates:
            candidate_ids = [tid for tid, _ in ranked_candidates]
            pairs = [(clean_query, doc_lookup[tid]) for tid in candidate_ids]
            raw_logits = self.reranker.predict(pairs, show_progress_bar=False)
            rerank_scores = {
                tid: round(float(logit), 6)
                for tid, logit in zip(candidate_ids, raw_logits)
            }
            ranked_candidates = sorted(
                rerank_scores.items(), key=lambda item: item[1], reverse=True
            )

        # 4. Direct Primary-Key Lookup & Rank #1 Pinning for Explicit INC-XXXXXX IDs
        explicit_inc_ids = [
            m.upper()
            for m in dict.fromkeys(re.findall(r"\binc-\d{6}\b", clean_query.lower()))
        ]
        if explicit_inc_ids:
            direct_hits = self.collection.get(
                ids=explicit_inc_ids,
                where=where_filter,
                include=[],
            )
            found_direct_ids = set(direct_hits.get("ids") or [])
            pinned_ids = [tid for tid in explicit_inc_ids if tid in found_direct_ids]
            if pinned_ids:
                existing_score_map = dict(ranked_candidates)
                top_score = ranked_candidates[0][1] if ranked_candidates else 1.0
                pinned_set = set(pinned_ids)
                pinned_entries = [
                    (tid, existing_score_map.get(tid, round(top_score + 0.01, 6)))
                    for tid in pinned_ids
                ]
                remaining_entries = [
                    (tid, sc) for tid, sc in ranked_candidates if tid not in pinned_set
                ]
                ranked_candidates = pinned_entries + remaining_entries

        final_candidates = ranked_candidates[:k]
        final_ids = [tid for tid, _ in final_candidates]

        # 5. Hydrate Full Records from SQLite tickets_enriched
        sql_rows = self._hydrate_from_sql(final_ids)

        results: List[RetrievedTicket] = []
        for rank_idx, (tid, primary_score) in enumerate(final_candidates, start=1):
            if tid not in sql_rows:
                logger.warning("Ticket '%s' found in ChromaDB but missing from SQLite.", tid)
                continue
            results.append(
                RetrievedTicket(
                    ticket_id=tid,
                    rank=rank_idx,
                    score=round(float(primary_score), 6),
                    retrieval_strategy=active_strategy,
                    dense_score=dense_scores.get(tid),
                    bm25_score=bm25_scores.get(tid),
                    rerank_score=rerank_scores.get(tid),
                    ticket_data=sql_rows[tid],
                )
            )
        return results

    # ------------------------------------------------------------------
    # Filter, Lexical Scoring & Fusion Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_where_filter(
        services: Optional[Sequence[str]] = None,
        category: Optional[str] = None,
        priority: Optional[str] = None,
        resolution_quality: Optional[str] = None,
        min_timestamp: Optional[int] = None,
        max_timestamp: Optional[int] = None,
        related_change_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        clauses: List[Dict[str, Any]] = []

        if services:
            clean_services = [s.strip().lower() for s in services if s and s.strip()]
            if len(clean_services) == 1:
                clauses.append({"affected_service": {"$eq": clean_services[0]}})
            elif len(clean_services) > 1:
                clauses.append({"affected_service": {"$in": clean_services}})

        if category:
            clauses.append({"category": {"$eq": category.strip()}})
        if priority:
            clauses.append({"priority": {"$eq": priority.strip().upper()}})
        if resolution_quality:
            clauses.append({"resolution_quality": {"$eq": resolution_quality.strip().lower()}})
        if related_change_id:
            clauses.append({"related_change_id": {"$eq": related_change_id.strip().upper()}})
        if min_timestamp is not None:
            clauses.append({"created_at_ts": {"$gte": int(min_timestamp)}})
        if max_timestamp is not None:
            clauses.append({"created_at_ts": {"$lte": int(max_timestamp)}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return _TOKEN_PATTERN.findall(text.lower())

    def _compute_bm25_scores(
        self,
        query: str,
        doc_ids: List[str],
        documents: List[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> Dict[str, float]:
        """Compute Okapi BM25 lexical relevance scores across eligible documents."""
        query_tokens = self._tokenize(query)
        if not query_tokens or not documents:
            return {tid: 0.0 for tid in doc_ids}

        tokenized_docs = [self._tokenize(doc) for doc in documents]
        num_docs = len(tokenized_docs)
        avg_dl = sum(len(toks) for toks in tokenized_docs) / max(num_docs, 1)

        doc_freqs: Counter[str] = Counter()
        for toks in tokenized_docs:
            doc_freqs.update(set(toks))

        scores: Dict[str, float] = {}
        for tid, toks in zip(doc_ids, tokenized_docs):
            tf_counts = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term in query_tokens:
                df = doc_freqs.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
                tf = tf_counts[term]
                denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1e-9)))
                score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
            scores[tid] = round(score, 6)
        return scores

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_ids: List[str],
        bm25_scores: Dict[str, float],
        limit: int,
        rrf_k: int = 60,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> List[tuple[str, float]]:
        """Combine dense semantic ranks and BM25 lexical ranks via weighted RRF."""
        bm25_ranked_ids = [
            tid
            for tid, score in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
            if score > 0.0
        ][:limit]

        dense_ranks = {tid: rank for rank, tid in enumerate(dense_ids, start=1)}
        bm25_ranks = {tid: rank for rank, tid in enumerate(bm25_ranked_ids, start=1)}

        all_candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: Dict[str, float] = {}
        for tid in all_candidate_ids:
            score = 0.0
            if tid in dense_ranks:
                score += dense_weight * (1.0 / (rrf_k + dense_ranks[tid]))
            if tid in bm25_ranks:
                score += sparse_weight * (1.0 / (rrf_k + bm25_ranks[tid]))
            fused[tid] = round(score, 6)

        return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:limit]

    def _hydrate_from_sql(self, ticket_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not ticket_ids:
            return {}
        stmt = select(tickets_enriched_table).where(
            tickets_enriched_table.c.ticket_id.in_(ticket_ids)
        )
        with self.db_mgr.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
            return {str(r["ticket_id"]): dict(r) for r in rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test hybrid ticket retrieval.")
    parser.add_argument("--query", required=True, help="Search query text.")
    parser.add_argument("--service", default=None, help="Optional service name filter.")
    parser.add_argument("--strategy", default=None, help="dense | hybrid | hybrid_rerank")
    parser.add_argument("--valid-only", action="store_true", help="Filter resolution_quality == valid")
    parser.add_argument("--top-k", type=int, default=None, help="Number of results to return.")
    args = parser.parse_args()

    config = load_config()
    retriever = TicketHybridRetriever(config)
    hits = retriever.search(
        query=args.query,
        top_k=args.top_k,
        strategy=args.strategy,
        services=[args.service] if args.service else None,
        resolution_quality="valid" if args.valid_only else None,
    )

    output = [
        {
            "rank": h.rank,
            "ticket_id": h.ticket_id,
            "score": h.score,
            "dense_score": h.dense_score,
            "bm25_score": h.bm25_score,
            "rerank_score": h.rerank_score,
            "service": h.ticket_data.get("affected_service"),
            "short_description": h.ticket_data.get("short_description"),
            "resolution_quality": h.ticket_data.get("resolution_quality"),
            "resolution_notes": h.ticket_data.get("resolution_notes"),
        }
        for h in hits
    ]
    print(json.dumps(output, indent=2))