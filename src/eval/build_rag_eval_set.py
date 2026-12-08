import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sqlalchemy import select

from src.core.config import AppConfig, load_config
from src.ingestion.schema import DatabaseManager, tickets_enriched_table


def _locate_answer_key() -> Path:
    """Locate answer_key.csv across standard project directories."""
    candidates = [
        Path("data/raw/answer_key.csv"),
        Path("data/eval/answer_key.csv"),
        Path("data/processed/answer_key.csv"),
        Path("answer_key.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find answer_key.csv in data/raw/, data/eval/, data/processed/, or project root."
    )


def build_rag_eval_set(cfg: AppConfig) -> List[Dict[str, Any]]:
    """Construct a 25-question Task 4 evaluation dataset from answer_key.csv and SQLite."""
    ak_path = _locate_answer_key()
    ak_df = pd.read_csv(ak_path)

    db_mgr = DatabaseManager(cfg)
    stmt = select(tickets_enriched_table)
    with db_mgr.engine.connect() as conn:
        tickets_df = pd.DataFrame([dict(r) for r in conn.execute(stmt).mappings().all()])

    merged = tickets_df.merge(ak_df, on="ticket_id", how="inner")

    # Group tickets by scenario (RC-01 .. RC-08)
    rc_groups: Dict[str, pd.DataFrame] = {
        rc_id: grp.sort_values("ticket_id")
        for rc_id, grp in merged[merged["can_be_diagnosed"] == "yes"].groupby("true_root_cause_id")
    }

    eval_items: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Category 1: Simple Lookups (5 questions)
    # -------------------------------------------------------------------------
    lookup_specs = [
        ("RC-03", "What error occurred in ticket INC-000097 on orders-db and how was it resolved?"),
        ("RC-04", "What caused write failures on user-db in INC-000003 and what fixed it?"),
        ("RC-07", "What happened during the scheduled analytics-pipeline failure in INC-000014?"),
        ("RC-01", "What pricing regression was reported on cart-service in INC-000051?"),
        ("RC-02", "Why did payments-api fail in INC-000148 and how was service restored?"),
    ]
    for idx, (rc_id, question) in enumerate(lookup_specs, start=1):
        grp = rc_groups[rc_id]
        target_row = grp.iloc[0]
        valid_notes = grp[grp["resolution_quality"] == "valid"]["resolution_notes"].dropna().tolist()
        sample_fix = valid_notes[0] if valid_notes else "Standard service remediation applied."
        eval_items.append(
            {
                "id": f"Q-LOOKUP-{idx:02d}",
                "category": "simple_lookup",
                "question": question,
                "expected_answer": (
                    f"{target_row['root_cause_label']} (Ticket {target_row['ticket_id']} on "
                    f"{target_row['affected_service']}). Resolution: {sample_fix}"
                ),
                "expected_ticket_ids": [str(target_row["ticket_id"])],
                "cluster_ticket_ids": [str(x) for x in grp["ticket_id"].tolist()],
                "auto_parse_filters": True,
            }
        )

    # -------------------------------------------------------------------------
    # Category 2: Multi-Ticket Summaries (5 questions)
    # -------------------------------------------------------------------------
    summary_specs = [
        ("RC-03", "Summarize the recurring connection pool issues on orders-db and their common resolution."),
        ("RC-04", "What is the recurring root cause and fix across user-db write failure incidents?"),
        ("RC-07", "Summarize the recurring 02:00 UTC failures on analytics-pipeline."),
        ("RC-01", "What recurring issue affected cart-service after v2.14.0 and how was it resolved?"),
        ("RC-06", "Summarize the upstream orders-db incidents that cascaded to downstream services."),
    ]
    for idx, (rc_id, question) in enumerate(summary_specs, start=1):
        grp = rc_groups[rc_id]
        valid_notes = grp[grp["resolution_quality"] == "valid"]["resolution_notes"].dropna().tolist()
        sample_fix = valid_notes[0] if valid_notes else "See ticket resolutions."
        eval_items.append(
            {
                "id": f"Q-SUMMARY-{idx:02d}",
                "category": "multi_ticket_summary",
                "question": question,
                "expected_answer": (
                    f"Recurring root cause ({rc_id}): {grp.iloc[0]['root_cause_label']}. "
                    f"Consistent remediation: {sample_fix}"
                ),
                "expected_ticket_ids": [str(x) for x in grp["ticket_id"].tolist()],
                "cluster_ticket_ids": [str(x) for x in grp["ticket_id"].tolist()],
                "auto_parse_filters": True,
            }
        )

    # -------------------------------------------------------------------------
    # Category 3: Change-Log Questions (5 questions — CHG-0001 to CHG-0005)
    # -------------------------------------------------------------------------
    change_specs = [
        ("RC-01", "CHG-0001", "Which incidents were caused by change CHG-0001 and what broke on cart-service?"),
        ("RC-02", "CHG-0002", "What outage did change CHG-0002 trigger on payments-api?"),
        ("RC-05", "CHG-0003", "What went wrong after change CHG-0003 was applied to auth-service?"),
        ("RC-06", "CHG-0004", "How did change CHG-0004 on orders-db impact dependent services?"),
        ("RC-08", "CHG-0005", "What issue occurred on api-gateway following change CHG-0005?"),
    ]
    for idx, (rc_id, chg_id, question) in enumerate(change_specs, start=1):
        grp = rc_groups[rc_id]
        eval_items.append(
            {
                "id": f"Q-CHANGE-{idx:02d}",
                "category": "change_log",
                "question": question,
                "expected_answer": (
                    f"Change {chg_id} caused {grp.iloc[0]['root_cause_label']} "
                    f"affecting {grp.iloc[0]['root_cause_service']} across {len(grp)} tickets."
                ),
                "expected_ticket_ids": [str(x) for x in grp["ticket_id"].tolist()],
                "cluster_ticket_ids": [str(x) for x in grp["ticket_id"].tolist()],
                "auto_parse_filters": True,
            }
        )

    # -------------------------------------------------------------------------
    # Category 4: Aggregation Questions — Counts & Trends (5 questions)
    # -------------------------------------------------------------------------
    rc03_count = int((merged["true_root_cause_id"] == "RC-03").sum())
    chg04_count = int((merged["linked_change_id"] == "CHG-0004").sum())
    p1_total = int((merged["priority"] == "P1").sum())
    top_svc_series = merged["affected_service"].value_counts()
    top_service_name = str(top_svc_series.index[0])
    top_service_count = int(top_svc_series.iloc[0])
    rc02_count = int((merged["true_root_cause_id"] == "RC-02").sum())

    agg_specs = [
        (
            "How many total tickets in the dataset were caused by orders-db connection pool exhaustion?",
            f"Exactly {rc03_count} tickets in the dataset were caused by orders-db connection pool exhaustion (RC-03).",
            [str(x) for x in rc_groups["RC-03"]["ticket_id"].tolist()],
            str(rc03_count),
        ),
        (
            "How many incidents were linked to change CHG-0004 on orders-db?",
            f"Exactly {chg04_count} incidents were linked to change CHG-0004.",
            [str(x) for x in rc_groups["RC-06"]["ticket_id"].tolist()],
            str(chg04_count),
        ),
        (
            "What is the total count of P1 priority tickets across the entire incident database?",
            f"There are {p1_total} P1 priority tickets across the entire 700-ticket database.",
            [str(x) for x in merged[merged["priority"] == "P1"]["ticket_id"].tolist()],
            str(p1_total),
        ),
        (
            "Which affected service has the highest total number of tickets overall, and how many tickets does it have?",
            f"The service with the highest ticket volume is {top_service_name} with {top_service_count} tickets.",
            [str(x) for x in merged[merged["affected_service"] == top_service_name]["ticket_id"].tolist()],
            str(top_service_count),
        ),
        (
            "How many total tickets were caused by the expired TLS certificate on payments-api (CHG-0002)?",
            f"Exactly {rc02_count} tickets were caused by the expired TLS certificate on payments-api (CHG-0002).",
            [str(x) for x in rc_groups["RC-02"]["ticket_id"].tolist()],
            str(rc02_count),
        ),
    ]
    for idx, (question, expected_ans, rel_ids, exact_number) in enumerate(agg_specs, start=1):
        eval_items.append(
            {
                "id": f"Q-AGG-{idx:02d}",
                "category": "aggregation",
                "question": question,
                "expected_answer": expected_ans,
                "expected_exact_value": exact_number,
                "expected_ticket_ids": rel_ids,
                "cluster_ticket_ids": rel_ids,
                "auto_parse_filters": False,
            }
        )

    # -------------------------------------------------------------------------
    # Category 5: No Answer in Data / Abstention Tests (5 questions)
    # -------------------------------------------------------------------------
    no_answer_specs = [
        "What caused the Kafka broker split-brain outage on billing-stream-worker?",
        "How was Oracle error ORA-00600 deadlock resolved on warehouse-oracle-db?",
        "Which incidents were triggered by deployment CHG-9999 on recommendation-engine?",
        "Summarize all P1 outages that occurred on kubernetes-ingress in December 2026.",
        "What fix was applied for Redis cluster OOM eviction on session-cache-v2?",
    ]
    for idx, question in enumerate(no_answer_specs, start=1):
        eval_items.append(
            {
                "id": f"Q-NOANS-{idx:02d}",
                "category": "no_answer",
                "question": question,
                "expected_answer": "No matching historical tickets exist in the dataset; the assistant must abstain without fabricating ticket IDs or causes.",
                "expected_ticket_ids": [],
                "cluster_ticket_ids": [],
                "auto_parse_filters": True,
            }
        )

    out_path = Path(getattr(cfg.paths, "rag_eval_set", "data/eval/rag_eval_set.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(eval_items, f, indent=2)

    print(f"Generated {len(eval_items)} evaluation questions at {out_path}")
    return eval_items


if __name__ == "__main__":
    config = load_config()
    build_rag_eval_set(config)