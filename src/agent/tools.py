import argparse
import json
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, select

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger
from src.ingestion.schema import (
    DatabaseManager,
    change_log_table,
    service_catalog_table,
    tickets_enriched_table,
    tickets_table,
)
from src.rag.retriever import TicketHybridRetriever

logger = get_logger(__name__)

_TICKET_ID_PATTERN = re.compile(r"^INC-\d{6}$")
_CHANGE_ID_PATTERN = re.compile(r"^CHG-\d{4}$")


# ----------------------------------------------------------------------
# Pydantic Input Schemas (Enforced on LLM Tool Calls)
# ----------------------------------------------------------------------
class GetTicketDetailsInput(BaseModel):
    """Arguments for retrieving a single incident ticket's authoritative record."""

    ticket_id: str = Field(
        ...,
        description="Exact incident ticket ID in format 'INC-XXXXXX' (e.g., 'INC-000353').",
    )


class SearchSimilarTicketsInput(BaseModel):
    """Arguments for semantic + BM25 hybrid search across historical tickets."""

    query: str = Field(
        ...,
        description="Technical symptom, error message, or service behavior to search for.",
    )
    service: Optional[str] = Field(
        default=None,
        description="Optional canonical service slug from service_catalog (e.g., 'orders-db', 'payments-api').",
    )
    valid_only: bool = Field(
        default=False,
        description="If true, restrict results to tickets with verified resolution notes.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of historical tickets to retrieve (between 1 and 10).",
    )


class QueryChangeLogInput(BaseModel):
    """Arguments for querying deployments, config changes, patches, and migrations."""

    services: Optional[List[str]] = Field(
        default=None,
        description="Canonical service slugs to check (include both the reporting service and its upstream dependencies).",
    )
    window_start: Optional[str] = Field(
        default=None,
        description="Optional start timestamp in ISO format 'YYYY-MM-DD HH:MM:SS'.",
    )
    window_end: Optional[str] = Field(
        default=None,
        description="Optional end timestamp in ISO format 'YYYY-MM-DD HH:MM:SS'.",
    )
    change_id: Optional[str] = Field(
        default=None,
        description="Optional exact change ID (e.g., 'CHG-0004').",
    )


class GetServiceDependenciesInput(BaseModel):
    """Arguments for inspecting upstream and downstream topology of a service."""

    service: str = Field(
        ...,
        description="Canonical service slug from service_catalog (e.g., 'inventory-api', 'orders-db').",
    )


class GetTicketTimelineInput(BaseModel):
    """Arguments for inspecting ticket bursts and chronological patterns around an incident."""

    services: List[str] = Field(
        ...,
        description="One or more canonical service slugs to inspect chronologically.",
    )
    center_time: str = Field(
        ...,
        description="Anchor timestamp in ISO format 'YYYY-MM-DD HH:MM:SS'.",
    )
    hours_before: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Lookback window in hours before center_time (1 to 168).",
    )
    hours_after: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Lookahead window in hours after center_time (1 to 168).",
    )


# ----------------------------------------------------------------------
# Diagnostic Toolkit (Read-Only SQLite + Hybrid RAG Backing)
# ----------------------------------------------------------------------
class DiagnosticToolkit:
    """Provides fault-tolerant, token-bounded diagnostic tools over SQLite and ChromaDB."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.db_mgr = DatabaseManager(cfg)
        self.retriever = TicketHybridRetriever(cfg)
        self.known_services: List[str] = self._load_known_services()
        self.min_created_at, self.max_created_at = self._load_time_bounds()

    def _load_known_services(self) -> List[str]:
        stmt = select(service_catalog_table.c.affected_service)
        with self.db_mgr.engine.connect() as conn:
            return sorted(
                str(r[0]).strip().lower() for r in conn.execute(stmt).all() if r[0]
            )

    def _load_time_bounds(self) -> tuple[str, str]:
        stmt = select(
            func.min(tickets_table.c.created_at),
            func.max(tickets_table.c.created_at),
        )
        with self.db_mgr.engine.connect() as conn:
            min_ts, max_ts = conn.execute(stmt).one()
        return str(min_ts or "2026-08-01 00:00:00"), str(max_ts or "2026-11-01 00:00:00")

    @staticmethod
    def _parse_iso_timestamp(ts_str: str) -> datetime:
        """Parse common ISO-8601 timestamp formats into a naive UTC datetime."""
        clean = ts_str.strip().replace("T", " ").rstrip("Z")
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(clean, fmt)
            except ValueError:
                continue
        raise ValueError(
            f"Unrecognized timestamp '{ts_str}'. Use 'YYYY-MM-DD HH:MM:SS' format."
        )

    @staticmethod
    def _truncate(text: Optional[str], max_chars: int = 260) -> str:
        if not text:
            return ""
        clean = " ".join(str(text).split())
        if len(clean) <= max_chars:
            return clean
        return clean[: max_chars - 3].rstrip() + "..."

    # ------------------------------------------------------------------
    # Tool 1: get_ticket_details
    # ------------------------------------------------------------------
    def get_ticket_details(self, ticket_id: str) -> Dict[str, Any]:
        """Fetch full authoritative ticket fields, service metadata, and linked change info."""
        try:
            norm_id = ticket_id.strip().upper()
            if not _TICKET_ID_PATTERN.match(norm_id):
                return {
                    "status": "error",
                    "tool": "get_ticket_details",
                    "message": f"Invalid ticket_id '{ticket_id}'. Expected format 'INC-XXXXXX'.",
                }

            stmt = select(tickets_enriched_table).where(
                tickets_enriched_table.c.ticket_id == norm_id
            )
            with self.db_mgr.engine.connect() as conn:
                row = conn.execute(stmt).mappings().first()

            if row is None:
                return {
                    "status": "not_found",
                    "tool": "get_ticket_details",
                    "ticket_id": norm_id,
                    "message": f"No ticket with ID '{norm_id}' exists in tickets_enriched.",
                }

            data = dict(row)
            res_quality = str(data.get("resolution_quality") or "unknown").lower()
            raw_res = data.get("resolution_notes")
            effective_res = (
                raw_res
                if res_quality == "valid" and raw_res
                else f"Not documented (resolution_quality='{res_quality}')"
            )

            depends_raw = str(data.get("depends_on") or "").strip()
            upstream_list = (
                [
                    s.strip().lower()
                    for s in depends_raw.split(",")
                    if s.strip() and s.strip().lower() != "none"
                ]
                if depends_raw
                else []
            )

            return {
                "status": "ok",
                "ticket": {
                    "ticket_id": data["ticket_id"],
                    "created_at": data["created_at"],
                    "resolved_at": data.get("resolved_at"),
                    "priority": data["priority"],
                    "category": data["category"],
                    "affected_service": data["affected_service"],
                    "environment": data["environment"],
                    "reporter_team": data["reporter_team"],
                    "assignment_group": data["assignment_group"],
                    "status": data["status"],
                    "short_description": data["short_description"],
                    "description": data["description"],
                    "resolution_quality": res_quality,
                    "resolution_notes": effective_res,
                    "related_change_id": data.get("related_change_id"),
                    "duplicate_of": data.get("duplicate_of"),
                    "service_owner_team": data.get("owner_team"),
                    "service_tier": data.get("tier"),
                    "upstream_dependencies": upstream_list,
                    "linked_change_summary": data.get("related_change_summary"),
                    "linked_change_deployed_at": data.get("related_change_deployed_at"),
                    "linked_change_service": data.get("related_change_service"),
                    "linked_change_rollback_flag": data.get("related_change_rollback_flag"),
                },
            }
        except Exception as exc:
            logger.exception("get_ticket_details failed for %s", ticket_id)
            return {
                "status": "error",
                "tool": "get_ticket_details",
                "message": f"Database lookup error: {exc}",
            }

    # ------------------------------------------------------------------
    # Tool 2: search_similar_tickets
    # ------------------------------------------------------------------
    def search_similar_tickets(
        self,
        query: str,
        service: Optional[str] = None,
        valid_only: bool = False,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Search historical tickets via hybrid dense + BM25 RRF retrieval."""
        try:
            clean_q = query.strip()
            if not clean_q:
                return {
                    "status": "error",
                    "tool": "search_similar_tickets",
                    "message": "Search query cannot be empty.",
                }

            clamped_k = max(1, min(int(top_k), 10))
            filter_services: Optional[Sequence[str]] = None
            warning_note: Optional[str] = None

            if service and service.strip():
                norm_svc = service.strip().lower()
                if norm_svc in self.known_services:
                    filter_services = [norm_svc]
                else:
                    warning_note = (
                        f"Service '{service}' is not in service_catalog {self.known_services}; "
                        "ran unfiltered semantic+BM25 search instead."
                    )

            hits = self.retriever.search(
                query=clean_q,
                top_k=clamped_k,
                strategy="hybrid",
                services=filter_services,
                resolution_quality="valid" if valid_only else None,
            )

            formatted_hits: List[Dict[str, Any]] = []
            for h in hits:
                t = h.ticket_data
                res_q = str(t.get("resolution_quality") or "unknown").lower()
                res_txt = (
                    self._truncate(t.get("resolution_notes"), 220)
                    if res_q == "valid" and t.get("resolution_notes")
                    else f"[unusable: {res_q}]"
                )
                formatted_hits.append(
                    {
                        "rank": h.rank,
                        "ticket_id": h.ticket_id,
                        "hybrid_score": h.score,
                        "created_at": t.get("created_at"),
                        "affected_service": t.get("affected_service"),
                        "priority": t.get("priority"),
                        "category": t.get("category"),
                        "related_change_id": t.get("related_change_id"),
                        "short_description": t.get("short_description"),
                        "description_snippet": self._truncate(t.get("description"), 220),
                        "resolution_quality": res_q,
                        "resolution_notes": res_txt,
                    }
                )

            payload: Dict[str, Any] = {
                "status": "ok",
                "match_count": len(formatted_hits),
                "matches": formatted_hits,
            }
            if warning_note:
                payload["note"] = warning_note
            return payload
        except Exception as exc:
            logger.exception("search_similar_tickets failed")
            return {
                "status": "error",
                "tool": "search_similar_tickets",
                "message": f"Hybrid retrieval error: {exc}",
            }

    # ------------------------------------------------------------------
    # Tool 3: query_change_log
    # ------------------------------------------------------------------
    def query_change_log(
        self,
        services: Optional[List[str]] = None,
        window_start: Optional[str] = None,
        window_end: Optional[str] = None,
        change_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Query change_log for deployments, patches, config changes, and cert renewals."""
        try:
            clauses = []

            if change_id and change_id.strip():
                norm_chg = change_id.strip().upper()
                if not _CHANGE_ID_PATTERN.match(norm_chg):
                    return {
                        "status": "error",
                        "tool": "query_change_log",
                        "message": f"Invalid change_id '{change_id}'. Expected format 'CHG-XXXX'.",
                    }
                clauses.append(change_log_table.c.change_id == norm_chg)

            if services:
                clean_svcs = [s.strip().lower() for s in services if s and s.strip()]
                if clean_svcs:
                    clauses.append(change_log_table.c.affected_service.in_(clean_svcs))

            if window_start and window_start.strip():
                start_dt = self._parse_iso_timestamp(window_start)
                clauses.append(
                    change_log_table.c.deployed_at >= start_dt.strftime("%Y-%m-%d %H:%M:%S")
                )

            if window_end and window_end.strip():
                end_dt = self._parse_iso_timestamp(window_end)
                clauses.append(
                    change_log_table.c.deployed_at <= end_dt.strftime("%Y-%m-%d %H:%M:%S")
                )

            stmt = select(change_log_table).order_by(change_log_table.c.deployed_at.asc())
            if clauses:
                stmt = stmt.where(and_(*clauses))

            with self.db_mgr.engine.connect() as conn:
                rows = conn.execute(stmt).mappings().all()

            changes = [
                {
                    "change_id": r["change_id"],
                    "deployed_at": r["deployed_at"],
                    "affected_service": r["affected_service"],
                    "change_type": r["change_type"],
                    "summary": r["summary"],
                    "rollback_flag": bool(r["rollback_flag"]),
                }
                for r in rows
            ]

            return {
                "status": "ok",
                "change_count": len(changes),
                "changes": changes,
            }
        except ValueError as val_err:
            return {
                "status": "error",
                "tool": "query_change_log",
                "message": str(val_err),
            }
        except Exception as exc:
            logger.exception("query_change_log failed")
            return {
                "status": "error",
                "tool": "query_change_log",
                "message": f"Change log query error: {exc}",
            }

    # ------------------------------------------------------------------
    # Tool 4: get_service_dependencies
    # ------------------------------------------------------------------
    def get_service_dependencies(self, service: str) -> Dict[str, Any]:
        """Return upstream dependencies and downstream dependents for a service."""
        try:
            norm_svc = service.strip().lower()
            stmt = select(service_catalog_table)
            with self.db_mgr.engine.connect() as conn:
                all_rows = [dict(r) for r in conn.execute(stmt).mappings().all()]

            catalog_map = {
                str(r["affected_service"]).strip().lower(): r for r in all_rows
            }
            if norm_svc not in catalog_map:
                return {
                    "status": "not_found",
                    "tool": "get_service_dependencies",
                    "message": (
                        f"Service '{service}' not found in service_catalog. "
                        f"Valid services: {sorted(catalog_map.keys())}"
                    ),
                }

            target_row = catalog_map[norm_svc]
            raw_deps = str(target_row.get("depends_on") or "").strip()
            upstream = [
                d.strip().lower()
                for d in raw_deps.split(",")
                if d.strip() and d.strip().lower() != "none"
            ]

            downstream: List[str] = []
            for svc_name, row in sorted(catalog_map.items()):
                if svc_name == norm_svc:
                    continue
                deps = [
                    d.strip().lower()
                    for d in str(row.get("depends_on") or "").split(",")
                    if d.strip()
                ]
                if norm_svc in deps:
                    downstream.append(svc_name)

            return {
                "status": "ok",
                "service": norm_svc,
                "owner_team": target_row["owner_team"],
                "tier": target_row["tier"],
                "runbook_link": target_row["runbook_link"],
                "upstream_dependencies": upstream,
                "downstream_dependents": downstream,
            }
        except Exception as exc:
            logger.exception("get_service_dependencies failed for %s", service)
            return {
                "status": "error",
                "tool": "get_service_dependencies",
                "message": f"Service catalog lookup error: {exc}",
            }

    # ------------------------------------------------------------------
    # Tool 5: get_ticket_timeline
    # ------------------------------------------------------------------
    def get_ticket_timeline(
        self,
        services: List[str],
        center_time: str,
        hours_before: int = 24,
        hours_after: int = 24,
    ) -> Dict[str, Any]:
        """Inspect chronological ticket volume and burst patterns across services."""
        try:
            clean_svcs = [s.strip().lower() for s in services if s and s.strip()]
            if not clean_svcs:
                return {
                    "status": "error",
                    "tool": "get_ticket_timeline",
                    "message": "At least one valid service name is required.",
                }

            anchor_dt = self._parse_iso_timestamp(center_time)
            hb = max(1, min(int(hours_before), 168))
            ha = max(1, min(int(hours_after), 168))
            start_str = (anchor_dt - timedelta(hours=hb)).strftime("%Y-%m-%d %H:%M:%S")
            end_str = (anchor_dt + timedelta(hours=ha)).strftime("%Y-%m-%d %H:%M:%S")

            stmt = (
                select(
                    tickets_table.c.ticket_id,
                    tickets_table.c.created_at,
                    tickets_table.c.affected_service,
                    tickets_table.c.priority,
                    tickets_table.c.related_change_id,
                    tickets_table.c.short_description,
                )
                .where(
                    and_(
                        tickets_table.c.affected_service.in_(clean_svcs),
                        tickets_table.c.created_at >= start_str,
                        tickets_table.c.created_at <= end_str,
                    )
                )
                .order_by(tickets_table.c.created_at.asc())
            )

            with self.db_mgr.engine.connect() as conn:
                rows = [dict(r) for r in conn.execute(stmt).mappings().all()]

            counts_by_service: Dict[str, int] = {}
            counts_by_priority: Dict[str, int] = {}
            for r in rows:
                svc = str(r["affected_service"])
                prio = str(r["priority"])
                counts_by_service[svc] = counts_by_service.get(svc, 0) + 1
                counts_by_priority[prio] = counts_by_priority.get(prio, 0) + 1

            # Cap returned events to 25 rows to stay safely under Groq 8,000 TPM limits
            sample_events = [
                {
                    "ticket_id": r["ticket_id"],
                    "created_at": r["created_at"],
                    "affected_service": r["affected_service"],
                    "priority": r["priority"],
                    "related_change_id": r["related_change_id"],
                    "short_description": self._truncate(r["short_description"], 120),
                }
                for r in rows[:25]
            ]

            return {
                "status": "ok",
                "window_start": start_str,
                "window_end": end_str,
                "total_tickets_in_window": len(rows),
                "counts_by_service": counts_by_service,
                "counts_by_priority": counts_by_priority,
                "events_truncated": len(rows) > 25,
                "events": sample_events,
            }
        except ValueError as val_err:
            return {
                "status": "error",
                "tool": "get_ticket_timeline",
                "message": str(val_err),
            }
        except Exception as exc:
            logger.exception("get_ticket_timeline failed")
            return {
                "status": "error",
                "tool": "get_ticket_timeline",
                "message": f"Timeline query error: {exc}",
            }

    # ------------------------------------------------------------------
    # Export as LangChain StructuredTools for LangGraph Binding
    # ------------------------------------------------------------------
    def as_langchain_tools(self) -> List[StructuredTool]:
        """Wrap all five diagnostic functions as LangChain StructuredTools returning JSON."""
        return [
            StructuredTool.from_function(
                func=lambda ticket_id: json.dumps(
                    self.get_ticket_details(ticket_id=ticket_id), ensure_ascii=False
                ),
                name="get_ticket_details",
                description=(
                    "Retrieve authoritative details for a single incident ticket ID (INC-XXXXXX), "
                    "including service, timestamps, priority, description, resolution quality, and linked change."
                ),
                args_schema=GetTicketDetailsInput,
            ),
            StructuredTool.from_function(
                func=lambda query, service=None, valid_only=False, top_k=5: json.dumps(
                    self.search_similar_tickets(
                        query=query,
                        service=service,
                        valid_only=valid_only,
                        top_k=top_k,
                    ),
                    ensure_ascii=False,
                ),
                name="search_similar_tickets",
                description=(
                    "Search historical incident tickets using hybrid semantic + BM25 keyword retrieval "
                    "to find recurring clusters, similar error symptoms, and verified resolution steps."
                ),
                args_schema=SearchSimilarTicketsInput,
            ),
            StructuredTool.from_function(
                func=lambda services=None, window_start=None, window_end=None, change_id=None: json.dumps(
                    self.query_change_log(
                        services=services,
                        window_start=window_start,
                        window_end=window_end,
                        change_id=change_id,
                    ),
                    ensure_ascii=False,
                ),
                name="query_change_log",
                description=(
                    "Query change_log for deployments, config changes, certificate renewals, patches, "
                    "and migrations across affected services and their upstream dependencies."
                ),
                args_schema=QueryChangeLogInput,
            ),
            StructuredTool.from_function(
                func=lambda service: json.dumps(
                    self.get_service_dependencies(service=service), ensure_ascii=False
                ),
                name="get_service_dependencies",
                description=(
                    "Inspect service_catalog topology for a service, returning its upstream dependencies "
                    "(depends_on), downstream dependent services, owning team, and tier."
                ),
                args_schema=GetServiceDependenciesInput,
            ),
            StructuredTool.from_function(
                func=lambda services, center_time, hours_before=24, hours_after=24: json.dumps(
                    self.get_ticket_timeline(
                        services=services,
                        center_time=center_time,
                        hours_before=hours_before,
                        hours_after=hours_after,
                    ),
                    ensure_ascii=False,
                ),
                name="get_ticket_timeline",
                description=(
                    "Inspect chronological ticket counts and events across one or more services around a timestamp "
                    "to detect simultaneous multi-service cascades or recurring daily scheduled job failures."
                ),
                args_schema=GetTicketTimelineInput,
            ),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Smoke-test RCA diagnostic tools against SQLite & ChromaDB."
    )
    parser.add_argument(
        "--ticket", required=True, help="Ticket ID to inspect (e.g., INC-000353)."
    )
    args = parser.parse_args()

    config = load_config()
    toolkit = DiagnosticToolkit(config)

    details = toolkit.get_ticket_details(args.ticket)
    print("=== 1. get_ticket_details ===")
    print(json.dumps(details, indent=2))

    if details.get("status") == "ok":
        tkt = details["ticket"]
        svc = tkt["affected_service"]
        deps = toolkit.get_service_dependencies(svc)
        print("\n=== 2. get_service_dependencies ===")
        print(json.dumps(deps, indent=2))

        target_svcs = [svc] + deps.get("upstream_dependencies", [])
        changes = toolkit.query_change_log(services=target_svcs)
        print("\n=== 3. query_change_log (target + upstream) ===")
        print(json.dumps(changes, indent=2))