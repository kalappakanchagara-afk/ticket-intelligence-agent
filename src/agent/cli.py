import argparse
import json
import re
from typing import Any, Dict, Optional

from src.agent.rca_agent import TicketRCAAgent
from src.core.config import load_config

_BARE_TICKET_PATTERN = re.compile(r"^INC-\d{6}$", re.IGNORECASE)

_BANNER = """
====================================================================
  SRE Incident Root Cause Analysis (RCA) Interactive CLI
====================================================================
  Enter a ticket ID (e.g., INC-000353) or describe a symptom.
  Commands:
    /trace       Show step-by-step reasoning & tool audit for last run
    /json        Toggle raw JSON output mode
    /budget <N>  Update max tool calls per investigation (1-12)
    /help        Show this help message
    /exit        Quit the CLI (or press Ctrl+D)
====================================================================
"""


def _print_verdict(record: Dict[str, Any], raw_json: bool = False) -> None:
    """Render either raw JSON or a structured SRE diagnostic report."""
    if raw_json:
        print("\n" + json.dumps(record, indent=2))
        return

    diag = record.get("diagnosis") or {}
    status = str(diag.get("status", "unknown")).upper()
    ticket_id = diag.get("ticket_id", "N/A")
    service = diag.get("root_cause_service", "unknown")
    confidence = str(diag.get("confidence_level", "low")).upper()
    tickets = ", ".join(diag.get("supporting_ticket_ids") or []) or "None"
    changes = ", ".join(diag.get("supporting_change_ids") or []) or "None"

    print("\n" + "-" * 68)
    print(
        f"  STATUS: [{status}]  |  TICKET: {ticket_id}  |  "
        f"SERVICE: {service}  |  CONFIDENCE: {confidence}"
    )
    print(
        f"  BUDGET: {record.get('tool_calls_used', 0)}/{record.get('max_tool_calls', 6)} tool calls  |  "
        f"LATENCY: {record.get('total_latency_ms', 0)} ms"
    )
    print("-" * 68)
    print(f"Probable Root Cause:\n  {diag.get('probable_root_cause', 'N/A')}\n")
    print(f"Supporting Tickets : {tickets}")
    print(f"Supporting Changes : {changes}\n")
    print(f"Recommended Action :\n  {diag.get('recommended_next_action', 'N/A')}")
    print("-" * 68)
    print("Tip: Type /trace to inspect the step-by-step LangGraph tool audit log.\n")


def _print_audit_trace(record: Optional[Dict[str, Any]]) -> None:
    """Print detailed step-by-step reasoning, tool calls, and latencies for the last run."""
    if not record:
        print("\n[!] No investigation run yet. Enter a ticket ID or symptom first.\n")
        return

    print(
        f"\n=== Audit Trace for {record.get('input_ticket_id') or 'FREE_TEXT_QUERY'} "
        f"({record.get('tool_calls_used')}/{record.get('max_tool_calls')} calls, "
        f"{record.get('total_latency_ms')} ms) ==="
    )
    for step in record.get("audit_log", []):
        tool_info = f"tool={step['tool_name']}" if step.get("tool_name") else "node_step"
        print(
            f"  Step {step['step']} [{step['node']}] | {tool_info} | "
            f"status={step['tool_status']} ({step['latency_ms']} ms)"
        )
        if step.get("tool_args"):
            print(f"      args   : {json.dumps(step['tool_args'])}")
        print(f"      summary: {step['tool_output_summary']}")
        if step.get("reasoning") and step["node"] != "execute_tools":
            print(f"      thought: {step['reasoning']}")
    print()


def run_interactive_cli(
    max_tool_calls: int = 6,
    model_override: Optional[str] = None,
    start_json: bool = False,
) -> None:
    """Start the interactive REPL loop for RCA investigations."""
    print("Initializing RCA Agent and loading retrieval index...")
    cfg = load_config()
    agent = TicketRCAAgent(
        cfg=cfg,
        max_tool_calls=max_tool_calls,
        model_override=model_override,
    )

    raw_json_mode = start_json
    last_record: Optional[Dict[str, Any]] = None
    print(_BANNER)

    while True:
        try:
            user_text = input("rca-agent> ").strip()
        except EOFError:
            print("\nExiting RCA CLI.")
            break
        except KeyboardInterrupt:
            print("\n[Interrupted] Type /exit to quit or enter a new query.\n")
            continue

        if not user_text:
            continue

        lower_cmd = user_text.lower()
        if lower_cmd in {"/exit", "/quit", "exit", "quit"}:
            print("Exiting RCA CLI.")
            break

        if lower_cmd == "/help":
            print(_BANNER)
            continue

        if lower_cmd == "/trace":
            _print_audit_trace(last_record)
            continue

        if lower_cmd == "/json":
            raw_json_mode = not raw_json_mode
            print(f"\n[OK] Raw JSON output mode: {'ON' if raw_json_mode else 'OFF'}\n")
            continue

        if lower_cmd.startswith("/budget"):
            parts = user_text.split()
            if len(parts) == 2 and parts[1].isdigit() and 1 <= int(parts[1]) <= 12:
                agent.max_tool_calls = int(parts[1])
                print(f"\n[OK] Updated max_tool_calls to {agent.max_tool_calls}.\n")
            else:
                print("\n[!] Usage: /budget <N> where N is between 1 and 12.\n")
            continue

        print("Investigating...")
        try:
            if _BARE_TICKET_PATTERN.match(user_text):
                last_record = agent.diagnose(ticket_id=user_text.upper())
            else:
                last_record = agent.diagnose(query=user_text)
            _print_verdict(last_record, raw_json=raw_json_mode)
        except KeyboardInterrupt:
            print("\n[Cancelled] Current investigation aborted. Ready for next query.\n")
        except Exception as exc:
            print(f"\n[Error] Investigation failed: {exc}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Interactive CLI loop for the LangGraph SRE RCA Agent."
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=6,
        help="Initial maximum investigative tool calls per run (default: 6).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional LLM model override.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Start with raw JSON output enabled.",
    )
    args = parser.parse_args()

    run_interactive_cli(
        max_tool_calls=args.max_tool_calls,
        model_override=args.model,
        start_json=args.json,
    )