import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import select

from src.core.config import AppConfig, load_config
from src.ingestion.schema import DatabaseManager, tickets_enriched_table
from src.rag.retriever import TicketHybridRetriever


def _extract_technical_tokens(text: str) -> List[str]:
    """Extract high-signal IT tokens (error classes, HTTP codes, snake_case identifiers, CHG IDs)."""
    patterns = [
        r"\bCHG-\d+\b",
        r"\b[A-Za-z]+(?:Error|Exception|Timeout)\b",
        r"\b[a-z]+_[a-z0-9_]+\b",
        r"\b(?:400|401|403|404|408|429|500|502|503|504)\b",
    ]
    found: List[str] = []
    for pat in patterns:
        for match in re.findall(pat, text):
            if match not in found:
                found.append(match)
    return found


def build_or_load_benchmark_queries(cfg: AppConfig) -> List[Dict[str, Any]]:
    """Load data/eval/rag_eval_set.json if present, else construct a 30-query multi-archetype suite."""
    eval_path = Path(getattr(cfg.paths, "rag_eval_set", "data/eval/rag_eval_set.json"))
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list) and data:
                return data

    db_mgr = DatabaseManager(cfg)
    stmt = select(tickets_enriched_table).order_by(tickets_enriched_table.c.ticket_id)
    with db_mgr.engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(stmt).mappings().all()]

    # Group tickets by (affected_service, category) to establish ground-truth incident clusters
    clusters: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (str(r["affected_service"]), str(r["category"]))
        clusters.setdefault(key, []).append(r)

    queries: List[Dict[str, Any]] = []
    for (service, category), items in sorted(clusters.items()):
        if len(items) < 2:
            continue

        sample = items[0]
        relevant_ids = [str(x["ticket_id"]) for x in items]
        combined_text = f"{sample['short_description']} {sample['description']}"
        tech_tokens = _extract_technical_tokens(combined_text)

        # Archetype 1: Unfiltered lexical + semantic query (tests BM25 rescue + Cross-Encoder precision)
        if tech_tokens:
            token_str = " ".join(tech_tokens[:2])
            queries.append(
                {
                    "archetype": "lexical_identifier",
                    "query": f"{service} {token_str} {sample['short_description']}",
                    "service": None,
                    "relevant_ticket_ids": relevant_ids,
                }
            )

        # Archetype 2: Unfiltered symptom-only query (tests cross-service disambiguation across all 700 tickets)
        desc_snippet = str(sample["description"]).split(".")[0].strip()
        queries.append(
            {
                "archetype": "unfiltered_symptom",
                "query": desc_snippet if len(desc_snippet) >= 15 else str(sample["short_description"]),
                "service": None,
                "relevant_ticket_ids": relevant_ids,
            }
        )

        # Archetype 3: Metadata-filtered service query (tests pre-filter + ranking within a service)
        queries.append(
            {
                "archetype": "filtered_service",
                "query": f"{category}: {sample['short_description']}",
                "service": service,
                "relevant_ticket_ids": relevant_ids,
            }
        )

    return queries[:30]


def evaluate_strategy(
    retriever: TicketHybridRetriever,
    queries: List[Dict[str, Any]],
    strategy: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute Hit@K, capped Recall@K, MRR, and mean query latency for one retrieval strategy."""
    hit_rates: List[float] = []
    recalls: List[float] = []
    mrrs: List[float] = []
    latencies_ms: List[float] = []

    for item in queries:
        relevant = set(item["relevant_ticket_ids"])
        svc = item.get("service")

        t0 = time.perf_counter()
        hits = retriever.search(
            query=item["query"],
            top_k=top_k,
            strategy=strategy,
            services=[svc] if svc else None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_ids = [h.ticket_id for h in hits]
        matched = [tid for tid in retrieved_ids if tid in relevant]

        # 1. Hit@K
        hit_rates.append(1.0 if matched else 0.0)

        # 2. Capped Recall@K
        denom = max(min(len(relevant), top_k), 1)
        recalls.append(len(matched) / denom)

        # 3. Reciprocal Rank
        rr = 0.0
        for rank_idx, tid in enumerate(retrieved_ids, start=1):
            if tid in relevant:
                rr = 1.0 / rank_idx
                break
        mrrs.append(rr)

    n = max(len(queries), 1)
    return {
        "strategy": strategy,
        "num_queries": len(queries),
        "top_k": top_k,
        "hit_rate_at_k": round(sum(hit_rates) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark dense vs. hybrid vs. hybrid_rerank retrieval strategies."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save JSON benchmark results (e.g., data/eval/rag_benchmark.json).",
    )
    args = parser.parse_args()

    config = load_config()
    retriever = TicketHybridRetriever(config)
    test_queries = build_or_load_benchmark_queries(config)
    k = config.retrieval.top_k

    # Warm up embedding and cross-encoder models so initial load time does not skew latency
    _ = retriever.search("database connection timeout", top_k=3, strategy="hybrid_rerank")

    results = [
        evaluate_strategy(retriever, test_queries, strat, top_k=k)
        for strat in ("dense", "hybrid", "hybrid_rerank")
    ]

    print(f"\n=== Retrieval Configuration Benchmark (top_k={k}, queries={len(test_queries)}) ===")
    print(
        f"{'Strategy':<16} | {'Queries':<7} | {f'Hit@{k}':<8} | {f'Recall@{k}':<8} | {'MRR':<8} | {'Avg Latency':<12}"
    )
    print("-" * 72)
    for r in results:
        print(
            f"{r['strategy']:<16} | {r['num_queries']:<7} | {r['hit_rate_at_k']:<8.4f} | "
            f"{r['recall_at_k']:<8.4f} | {r['mrr']:<8.4f} | {r['avg_latency_ms']:>8.2f} ms"
        )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved benchmark report to {out_path}")