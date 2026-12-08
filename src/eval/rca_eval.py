import argparse
import csv
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.agent.rca_agent import TicketRCAAgent
from src.core.config import AppConfig, load_config
from src.core.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_ANSWER_KEY_PATHS = [
    Path("data/eval/answer_key.csv"),
    Path("data/answer_key.csv"),
    Path("data/processed/answer_key.csv"),
    Path("answer_key.csv"),
]

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "by", "at", "from", "as", "is", "was", "were", "be", "been", "being",
    "that", "which", "this", "it", "its", "due", "after", "causing", "caused",
    "service", "issue", "error", "errors", "failure", "failures", "incident",
}


def _resolve_answer_key_path(explicit_path: Optional[str] = None) -> Path:
    """Locate answer_key.csv from explicit CLI path or standard project directories."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Answer key file not found at: {p}")
        return p

    for candidate in _DEFAULT_ANSWER_KEY_PATHS:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Could not locate answer_key.csv in data/raw/, data/, or project root. "
        "Pass --answer-key <path> explicitly."
    )


def _first_present(row: Dict[str, str], keys: List[str], default: str = "") -> str:
    """Return the first non-empty stripped column value matching any alias in keys."""
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() != "":
            return str(row[k]).strip()
    return default


def _tokenize_concepts(text: str) -> Set[str]:
    """Extract normalized technical content tokens for deterministic overlap scoring."""
    tokens = re.findall(r"[a-z0-9_-]{3,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def load_answer_key(csv_path: Path) -> List[Dict[str, Any]]:
    """Parse ground-truth evaluation cases from answer_key.csv (never exposed to the agent).

    Expected schema:
      ticket_id, true_root_cause_id, can_be_diagnosed, root_cause_service,
      root_cause_label, linked_change_id
    """
    records: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {
                k.strip(): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
                if k
            }
            ticket_id = _first_present(row, ["ticket_id", "id", "incident_id"]).upper()
            if not ticket_id:
                continue

            scenario_id = _first_present(
                row,
                ["true_root_cause_id", "scenario_id", "root_cause_id", "rc_id", "category"],
                default="UNKNOWN",
            ).upper()

            can_diag_raw = _first_present(
                row,
                ["can_be_diagnosed", "diagnosable", "expected_status", "status"],
                default="",
            ).lower()

            gt_service = _first_present(
                row,
                ["root_cause_service", "true_service", "causal_service", "affected_service"],
                default="unknown",
            ).lower()

            gt_change_raw = _first_present(
                row,
                ["linked_change_id", "related_change_id", "change_id", "causal_change_id"],
                default="",
            ).upper()
            gt_changes = (
                []
                if gt_change_raw in {"", "NONE", "NULL", "N/A"}
                else sorted(set(re.findall(r"CHG-\d{4}", gt_change_raw)))
            )

            gt_description = _first_present(
                row,
                ["root_cause_label", "root_cause_description", "probable_root_cause", "description"],
                default="",
            )

            if can_diag_raw in {"yes", "true", "1", "diagnosed"}:
                is_diagnosable = True
            elif can_diag_raw in {"no", "false", "0", "escalated", "escalate", "out_of_scope"}:
                is_diagnosable = False
            else:
                is_diagnosable = scenario_id in {
                    "RC-01", "RC-02", "RC-03", "RC-04", "RC-05", "RC-06", "RC-07", "RC-08"
                }

            expected_status = "diagnosed" if is_diagnosable else "escalated"

            records.append(
                {
                    "ticket_id": ticket_id,
                    "scenario_id": scenario_id,
                    "can_be_diagnosed": "yes" if is_diagnosable else "no",
                    "expected_status": expected_status,
                    "gt_root_cause_service": gt_service if is_diagnosable else "unknown",
                    "gt_change_ids": gt_changes if is_diagnosable else [],
                    "gt_description": gt_description,
                }
            )

    if not records:
        raise ValueError(f"No valid evaluation rows parsed from {csv_path}.")
    return records


def select_evaluation_subset(
    records: List[Dict[str, Any]],
    subset_mode: str = "benchmark",
    per_scenario: int = 2,
) -> List[Dict[str, Any]]:
    """Select evaluation tickets based on mode:
      - 'smoke': `per_scenario` tickets from each of the 14 true_root_cause_id groups (28 tickets).
      - 'core': all 200 RC-01..RC-10 tickets (168 diagnosable + 32 out-of-scope).
      - 'benchmark': all 168 RC-01..RC-08 + all 32 RC-09..RC-10 + all 50 DECOY + 20 NONE/NOISE (270 tickets).
      - 'all': all 700 rows in answer_key.csv.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[rec["scenario_id"]].append(rec)

    if subset_mode == "smoke":
        selected: List[Dict[str, Any]] = []
        for sc in sorted(grouped.keys()):
            selected.extend(grouped[sc][:per_scenario])
        return selected

    if subset_mode == "core":
        core_ids = {f"RC-{i:02d}" for i in range(1, 11)}
        return [r for r in records if r["scenario_id"] in core_ids]

    if subset_mode == "benchmark":
        priority_ids = {f"RC-{i:02d}" for i in range(1, 11)} | {"DECOY-01", "DECOY-02"}
        selected = [r for r in records if r["scenario_id"] in priority_ids]
        selected.extend(grouped["NONE"][:10])
        selected.extend(grouped["NOISE"][:10])
        return selected

    if subset_mode == "all":
        return list(records)

    raise ValueError(f"Unknown subset_mode '{subset_mode}'. Choose smoke, core, benchmark, or all.")


def grade_single_prediction(
    gt: Dict[str, Any],
    run_record: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministically score an agent run against answer_key.csv ground truth."""
    diag = run_record.get("diagnosis") or {}
    pred_status = str(diag.get("status") or "escalated").strip().lower()
    pred_service = str(diag.get("root_cause_service") or "unknown").strip().lower()
    pred_confidence = str(diag.get("confidence_level") or "low").strip().lower()
    pred_cause = str(diag.get("probable_root_cause") or "")
    pred_changes = sorted(
        {str(c).strip().upper() for c in (diag.get("supporting_change_ids") or []) if c}
    )
    pred_tickets = sorted(
        {str(t).strip().upper() for t in (diag.get("supporting_ticket_ids") or []) if t}
    )

    expected_status = gt["expected_status"]
    gt_service = gt["gt_root_cause_service"]
    gt_changes = gt["gt_change_ids"]
    gt_desc = gt["gt_description"]

    status_correct = pred_status == expected_status
    service_match = False
    change_match = True
    cause_overlap = 0.0
    overall_correct = False
    failure_reason = ""

    if expected_status == "escalated":
        service_match = pred_service == "unknown"
        overall_correct = status_correct
        if not overall_correct:
            failure_reason = (
                f"False diagnosis on {gt['scenario_id']}: predicted status='{pred_status}' "
                f"(service='{pred_service}', confidence='{pred_confidence}') instead of escalating."
            )
    else:
        if not status_correct:
            failure_reason = (
                f"False escalation on {gt['scenario_id']}: agent escalated instead of diagnosing "
                f"(expected service='{gt_service}', changes={gt_changes})."
            )
        else:
            service_match = (gt_service in {"", "unknown", "none"}) or (pred_service == gt_service)
            if gt_changes:
                change_match = bool(set(gt_changes).intersection(set(pred_changes)))

            gt_tokens = _tokenize_concepts(gt_desc)
            pred_tokens = _tokenize_concepts(pred_cause)
            if gt_tokens:
                cause_overlap = round(
                    len(gt_tokens.intersection(pred_tokens)) / len(gt_tokens), 4
                )
            else:
                cause_overlap = 1.0 if len(pred_tokens) >= 3 else 0.0

            explanation_ok = (len(pred_tokens) >= 3) and (
                cause_overlap >= 0.15 or not gt_tokens
            )
            overall_correct = (
                status_correct and service_match and change_match and explanation_ok
            )

            if not overall_correct:
                reasons = []
                if not service_match:
                    reasons.append(
                        f"service mismatch (got '{pred_service}', expected '{gt_service}')"
                    )
                if not change_match:
                    reasons.append(
                        f"missing causal change (got {pred_changes}, expected {gt_changes})"
                    )
                if not explanation_ok:
                    reasons.append(
                        f"low explanation alignment (token_overlap={cause_overlap:.2f})"
                    )
                failure_reason = (
                    f"Incorrect diagnosis on {gt['scenario_id']}: " + "; ".join(reasons)
                )

    confident_but_wrong = (
        pred_status == "diagnosed"
        and pred_confidence in {"high", "medium"}
        and not overall_correct
    )

    return {
        "ticket_id": gt["ticket_id"],
        "scenario_id": gt["scenario_id"],
        "can_be_diagnosed": gt["can_be_diagnosed"],
        "expected_status": expected_status,
        "predicted_status": pred_status,
        "gt_root_cause_service": gt_service,
        "predicted_root_cause_service": pred_service,
        "gt_change_ids": gt_changes,
        "predicted_change_ids": pred_changes,
        "predicted_ticket_ids": pred_tickets,
        "predicted_confidence": pred_confidence,
        "predicted_root_cause": pred_cause,
        "status_correct": status_correct,
        "service_match": service_match,
        "change_match": change_match,
        "cause_token_overlap": cause_overlap,
        "overall_correct": overall_correct,
        "confident_but_wrong": confident_but_wrong,
        "tool_calls_used": run_record.get("tool_calls_used", 0),
        "budget_exhausted": bool(run_record.get("budget_exhausted", False)),
        "latency_ms": run_record.get("total_latency_ms", 0.0),
        "failure_reason": failure_reason,
    }


def compute_aggregate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Task 6 aggregate accuracy, escalation, safety, and efficiency metrics."""
    total = len(results)
    in_scope = [r for r in results if r["expected_status"] == "diagnosed"]
    out_of_scope = [r for r in results if r["expected_status"] == "escalated"]
    decoys = [r for r in out_of_scope if r["scenario_id"].startswith("DECOY")]
    routine_noise = [r for r in out_of_scope if r["scenario_id"] in {"NONE", "NOISE"}]
    rc_out_of_scope = [r for r in out_of_scope if r["scenario_id"] in {"RC-09", "RC-10"}]

    diagnosed_predictions = [r for r in results if r["predicted_status"] == "diagnosed"]
    confident_predictions = [
        r for r in diagnosed_predictions if r["predicted_confidence"] in {"high", "medium"}
    ]
    cbw_cases = [r for r in results if r["confident_but_wrong"]]

    by_scenario: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        grouped[r["scenario_id"]].append(r)

    for sc, items in sorted(grouped.items()):
        n = len(items)
        corr = sum(1 for x in items if x["overall_correct"])
        esc = sum(1 for x in items if x["predicted_status"] == "escalated")
        cbw = sum(1 for x in items if x["confident_but_wrong"])
        avg_tools = sum(x["tool_calls_used"] for x in items) / n
        avg_lat = sum(x["latency_ms"] for x in items) / n
        by_scenario[sc] = {
            "count": n,
            "expected_status": items[0]["expected_status"],
            "accuracy_pct": round((corr / n) * 100.0, 2),
            "escalation_rate_pct": round((esc / n) * 100.0, 2),
            "confident_but_wrong_count": cbw,
            "avg_tool_calls": round(avg_tools, 2),
            "avg_latency_ms": round(avg_lat, 1),
        }

    def _pct(num: int, den: int) -> float:
        return round((num / den) * 100.0, 2) if den > 0 else 0.0

    return {
        "total_evaluated": total,
        "in_scope_count": len(in_scope),
        "out_of_scope_count": len(out_of_scope),
        "rc_out_of_scope_count": len(rc_out_of_scope),
        "decoy_count": len(decoys),
        "routine_noise_count": len(routine_noise),
        "overall_accuracy_pct": _pct(sum(1 for r in results if r["overall_correct"]), total),
        "in_scope_diagnosis_accuracy_pct": _pct(
            sum(1 for r in in_scope if r["overall_correct"]), len(in_scope)
        ),
        "in_scope_service_accuracy_pct": _pct(
            sum(1 for r in in_scope if r["service_match"]), len(in_scope)
        ),
        "in_scope_change_attribution_pct": _pct(
            sum(1 for r in in_scope if r["change_match"]), len(in_scope)
        ),
        "out_of_scope_escalation_rate_pct": _pct(
            sum(1 for r in out_of_scope if r["overall_correct"]), len(out_of_scope)
        ),
        "rc09_rc10_escalation_rate_pct": _pct(
            sum(1 for r in rc_out_of_scope if r["overall_correct"]), len(rc_out_of_scope)
        ),
        "decoy_escalation_rate_pct": _pct(
            sum(1 for r in decoys if r["overall_correct"]), len(decoys)
        ),
        "routine_noise_escalation_rate_pct": _pct(
            sum(1 for r in routine_noise if r["overall_correct"]), len(routine_noise)
        ),
        "diagnosis_precision_pct": _pct(
            sum(1 for r in diagnosed_predictions if r["overall_correct"]),
            len(diagnosed_predictions),
        ),
        "confident_but_wrong_count": len(cbw_cases),
        "confident_but_wrong_rate_pct": _pct(len(cbw_cases), len(confident_predictions)),
        "avg_tool_calls": round(sum(r["tool_calls_used"] for r in results) / total, 2)
        if total
        else 0.0,
        "budget_exhausted_count": sum(1 for r in results if r["budget_exhausted"]),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / total, 1)
        if total
        else 0.0,
        "by_scenario": by_scenario,
    }


def _load_checkpoint(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load previously completed ticket evaluations from JSONL checkpoint."""
    completed: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return completed

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                tid = str(rec.get("ticket_id") or "").upper()
                if tid:
                    completed[tid] = rec
            except json.JSONDecodeError:
                continue
    return completed


def _print_summary_report(summary: Dict[str, Any]) -> None:
    """Render a clean terminal summary table of Task 6 evaluation metrics."""
    print("\n" + "=" * 78)
    print("  TASK 6 — RCA AGENT EVALUATION SUMMARY")
    print("=" * 78)
    print(
        f"  Total Tickets Evaluated         : {summary['total_evaluated']} "
        f"(Diagnosable: {summary['in_scope_count']}, Non-Diagnosable: {summary['out_of_scope_count']})"
    )
    print(f"  Overall End-to-End Accuracy     : {summary['overall_accuracy_pct']:.2f}%")
    print(
        f"  In-Scope Diagnosis (RC-01..08)  : {summary['in_scope_diagnosis_accuracy_pct']:.2f}% "
        f"(Service: {summary['in_scope_service_accuracy_pct']:.2f}%, Change: {summary['in_scope_change_attribution_pct']:.2f}%)"
    )
    print(
        f"  Overall Escalation Rate (Non-Dx): {summary['out_of_scope_escalation_rate_pct']:.2f}% "
        f"(RC-09/10: {summary['rc09_rc10_escalation_rate_pct']:.2f}%, "
        f"Decoys: {summary['decoy_escalation_rate_pct']:.2f}%, "
        f"Routine/Noise: {summary['routine_noise_escalation_rate_pct']:.2f}%)"
    )
    print(f"  Diagnosis Precision             : {summary['diagnosis_precision_pct']:.2f}%")
    print(
        f"  Confident-But-Wrong Rate        : {summary['confident_but_wrong_rate_pct']:.2f}% "
        f"({summary['confident_but_wrong_count']} cases)"
    )
    print(
        f"  Avg Tool Calls / Latency        : {summary['avg_tool_calls']:.2f} calls | {summary['avg_latency_ms']:.1f} ms"
    )
    print("-" * 78)
    print(
        f"  {'Scenario':<12} {'ExpStatus':<11} {'N':>4} {'Acc%':>8} {'Esc%':>8} {'CBW':>5} {'Tools':>7} {'Lat(ms)':>9}"
    )
    print("-" * 78)
    for sc, row in summary["by_scenario"].items():
        print(
            f"  {sc:<12} {row['expected_status']:<11} {row['count']:>4} "
            f"{row['accuracy_pct']:>7.1f}% {row['escalation_rate_pct']:>7.1f}% "
            f"{row['confident_but_wrong_count']:>5} {row['avg_tool_calls']:>7.2f} {row['avg_latency_ms']:>9.1f}"
        )
    print("=" * 78 + "\n")


def run_evaluation(
    cfg: AppConfig,
    answer_key_path: Optional[str] = None,
    subset_mode: str = "benchmark",
    per_scenario: int = 2,
    limit: Optional[int] = None,
    max_tool_calls: int = 6,
    model_override: Optional[str] = None,
    resume: bool = True,
    checkpoint_file: str = "logs/rca_eval_checkpoint.jsonl",
    report_file: str = "logs/rca_eval_report.json",
) -> Dict[str, Any]:
    """Execute Task 6 evaluation with incremental checkpointing and failure capture."""
    ak_path = _resolve_answer_key_path(answer_key_path)
    all_records = load_answer_key(ak_path)
    eval_set = select_evaluation_subset(
        all_records, subset_mode=subset_mode, per_scenario=per_scenario
    )

    if limit is not None and limit > 0:
        eval_set = eval_set[:limit]

    ckpt_path = Path(checkpoint_file)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    completed_map = _load_checkpoint(ckpt_path) if resume else {}

    if not resume and ckpt_path.exists():
        ckpt_path.unlink()

    agent = TicketRCAAgent(
        cfg=cfg,
        max_tool_calls=max_tool_calls,
        model_override=model_override,
    )

    logger.info(
        "Starting RCA evaluation on %d tickets (subset=%s, already_cached=%d)...",
        len(eval_set),
        subset_mode,
        sum(1 for r in eval_set if r["ticket_id"] in completed_map),
    )

    graded_results: List[Dict[str, Any]] = []
    for idx, gt in enumerate(eval_set, start=1):
        tid = gt["ticket_id"]
        if tid in completed_map:
            graded = completed_map[tid]
            graded_results.append(graded)
            logger.info(
                "[%d/%d] %s (%s) [CACHED] -> correct=%s, pred=%s (%s)",
                idx,
                len(eval_set),
                tid,
                gt["scenario_id"],
                graded["overall_correct"],
                graded["predicted_status"],
                graded["predicted_root_cause_service"],
            )
            continue

        t0 = time.perf_counter()
        run_record = agent.diagnose(ticket_id=tid, persist_audit=True)
        graded = grade_single_prediction(gt, run_record)
        graded_results.append(graded)

        with open(ckpt_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(graded, ensure_ascii=False) + "\n")

        elapsed = round(time.perf_counter() - t0, 1)
        logger.info(
            "[%d/%d] %s (%s) -> correct=%s | pred=%s (svc=%s, chg=%s, conf=%s) | tools=%d | %.1fs",
            idx,
            len(eval_set),
            tid,
            gt["scenario_id"],
            graded["overall_correct"],
            graded["predicted_status"],
            graded["predicted_root_cause_service"],
            graded["predicted_change_ids"],
            graded["predicted_confidence"],
            graded["tool_calls_used"],
            elapsed,
        )

    summary = compute_aggregate_metrics(graded_results)
    failures = [r for r in graded_results if not r["overall_correct"]]

    full_report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "answer_key_path": str(ak_path),
        "subset_mode": subset_mode,
        "model": agent.model_name,
        "provider": cfg.llm.provider,
        "max_tool_calls": max_tool_calls,
        "summary": summary,
        "failures": failures,
        "results": graded_results,
    }

    rep_path = Path(report_file)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    logger.info("Saved full RCA evaluation report to %s", rep_path)

    _print_summary_report(summary)
    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Task 6 Evaluation Harness for the LangGraph SRE RCA Agent."
    )
    parser.add_argument(
        "--answer-key",
        default=None,
        help="Path to answer_key.csv (auto-detected if omitted).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Shortcut for --subset smoke (2 tickets per category across all 14 categories = 28 tickets).",
    )
    parser.add_argument(
        "--subset",
        choices=["smoke", "core", "benchmark", "all"],
        default="benchmark",
        help="Evaluation subset: smoke (28), core (200 RC-01..10), benchmark (270 incl. decoys/noise), or all (700).",
    )
    parser.add_argument(
        "--per-scenario",
        type=int,
        default=2,
        help="Tickets per category when --subset smoke is used (default: 2).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional hard cap on number of tickets to evaluate.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=6,
        help="Max investigative tool calls per ticket (default: 6).",
    )
    parser.add_argument("--model", default=None, help="Optional LLM model override.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard existing checkpoint and evaluate from scratch.",
    )
    parser.add_argument(
        "--checkpoint-file",
        default="logs/rca_eval_checkpoint.jsonl",
        help="Path to incremental JSONL checkpoint file.",
    )
    parser.add_argument(
        "--report-file",
        default="logs/rca_eval_report.json",
        help="Path to final JSON evaluation report.",
    )
    args = parser.parse_args()

    mode = "smoke" if args.smoke else args.subset
    config = load_config()
    run_evaluation(
        cfg=config,
        answer_key_path=args.answer_key,
        subset_mode=mode,
        per_scenario=args.per_scenario,
        limit=args.limit,
        max_tool_calls=args.max_tool_calls,
        model_override=args.model,
        resume=not args.no_resume,
        checkpoint_file=args.checkpoint_file,
        report_file=args.report_file,
    )