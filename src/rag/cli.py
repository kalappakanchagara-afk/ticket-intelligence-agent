import argparse
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field
from sqlalchemy import func, select

try:
    import certifi
except ImportError:
    certifi = None

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger
from src.ingestion.schema import DatabaseManager, tickets_enriched_table
from src.rag.retriever import RetrievedTicket, TicketHybridRetriever

logger = get_logger(__name__)

_CASCADE_PATTERN = re.compile(r"\b(cascad\w*|downstream|dependent\s+services)\b", re.IGNORECASE)
_EXPLICIT_SERVICE_SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)+$")


class QueryFilterPlan(BaseModel):
    """Structured search plan extracted from a user's natural-language question."""

    semantic_query: str = Field(
        description="Core technical symptom, ticket ID, or search query with metadata filter phrases removed."
    )
    services: List[str] = Field(
        default_factory=list,
        description="Matching canonical service names from the allowed service catalog, or explicit hyphenated service slugs.",
    )
    priority: Optional[str] = Field(
        default=None,
        description="Normalized priority code (P1, P2, P3, or P4) if mentioned, else null.",
    )
    category: Optional[str] = Field(
        default=None,
        description="Matching incident category from the allowed list if specified, else null.",
    )
    related_change_id: Optional[str] = Field(
        default=None,
        description="Exact change ID (e.g., CHG-0011) if mentioned, else null.",
    )
    last_days: Optional[int] = Field(
        default=None,
        description="Lookback window in days if a relative timeframe is mentioned (e.g., 'last month' -> 30).",
    )
    valid_resolutions_only: bool = Field(
        default=False,
        description="True only if the user is asking how to fix, resolve, or remediate a recurring issue.",
    )


def _parse_rate_limit_wait(exc: urllib.error.HTTPError, err_detail: str, attempt: int) -> float:
    """Compute wait duration in seconds from Retry-After header or Groq 429 error text."""
    if exc.headers:
        retry_hdr = exc.headers.get("Retry-After")
        if retry_hdr:
            try:
                return max(float(retry_hdr) + 1.0, 5.0)
            except ValueError:
                pass

    match = re.search(r"try again in\s+([0-9.]+)\s*(ms|s)", err_detail, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        unit = match.group(2).lower()
        seconds = val / 1000.0 if unit == "ms" else val
        return max(seconds + 2.0, 12.0 * attempt)

    return 15.0 * attempt


class TicketRAGAssistant:
    """End-to-end RAG Q&A pipeline: LLM self-querying -> hybrid retrieval -> grounded answer with citations."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.retriever = TicketHybridRetriever(cfg)
        self.db_mgr = DatabaseManager(cfg)
        self._known_services, self._known_categories, self._latest_ticket_ts = (
            self._load_corpus_bounds()
        )
        self._ssl_context = (
            ssl.create_default_context(cafile=certifi.where())
            if certifi is not None
            else ssl.create_default_context()
        )

    def _load_corpus_bounds(self) -> Tuple[List[str], List[str], int]:
        """Fetch distinct services, categories, and latest ticket timestamp from SQLite."""
        svc_stmt = select(tickets_enriched_table.c.affected_service).distinct()
        cat_stmt = select(tickets_enriched_table.c.category).distinct()
        max_ts_stmt = select(func.max(tickets_enriched_table.c.created_at))

        with self.db_mgr.engine.connect() as conn:
            services = sorted(
                str(r[0]).strip().lower()
                for r in conn.execute(svc_stmt).all()
                if r[0]
            )
            categories = sorted(
                str(r[0]).strip()
                for r in conn.execute(cat_stmt).all()
                if r[0]
            )
            max_created_str = conn.execute(max_ts_stmt).scalar()

        if max_created_str:
            latest_dt = datetime.strptime(str(max_created_str), "%Y-%m-%d %H:%M:%S")
            latest_ts = int(latest_dt.timestamp())
        else:
            latest_ts = int(datetime.now().timestamp())

        return services, categories, latest_ts

    def _call_llm(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]] = None,
        model_override: Optional[str] = None,
    ) -> str:
        """Execute an OpenAI-compatible chat completion request with 429 TPM rate-limit backoff."""
        provider = self.cfg.llm.provider
        if provider == "groq":
            base_url = "https://api.groq.com/openai/v1/chat/completions"
            api_key = os.getenv("GROQ_API_KEY", "")
        elif provider == "openai":
            base_url = "https://api.openai.com/v1/chat/completions"
            api_key = os.getenv("OPENAI_API_KEY", "")
        elif provider == "ollama":
            base_url = "http://localhost:11434/v1/chat/completions"
            api_key = "ollama"
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

        if not api_key:
            raise RuntimeError(
                f"Missing API key for provider '{provider}'. Set GROQ_API_KEY or OPENAI_API_KEY in .env."
            )

        body_dict: Dict[str, Any] = {
            "model": model_override or self.cfg.llm.model,
            "temperature": self.cfg.llm.temperature,
            "messages": messages,
        }
        if response_format is not None:
            body_dict["response_format"] = response_format

        payload = json.dumps(body_dict).encode("utf-8")
        ctx = self._ssl_context if base_url.startswith("https://") else None
        max_attempts = max(self.cfg.llm.max_retries, 5)

        for attempt in range(1, max_attempts + 1):
            try:
                req = urllib.request.Request(
                    base_url,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                        "User-Agent": "ticket-intelligence-rag-cli/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45, context=ctx) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return body["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as exc:
                err_detail = exc.read().decode("utf-8", errors="ignore")
                if (
                    exc.code == 400
                    and response_format is not None
                    and response_format.get("type") == "json_schema"
                ):
                    logger.warning(
                        "Model rejected json_schema response_format; retrying with json_object mode."
                    )
                    return self._call_llm(
                        messages=messages,
                        response_format={"type": "json_object"},
                        model_override=model_override,
                    )
                if exc.code == 429 and attempt < max_attempts:
                    wait_sec = _parse_rate_limit_wait(exc, err_detail, attempt)
                    logger.warning(
                        "Rate limit (429 TPM) reached; sleeping %.1fs before retry %d/%d...",
                        wait_sec,
                        attempt,
                        max_attempts,
                    )
                    time.sleep(wait_sec)
                    continue
                if attempt == max_attempts:
                    raise RuntimeError(
                        f"LLM HTTP {exc.code} after {attempt} attempts: {err_detail}"
                    ) from exc
                time.sleep(self.cfg.llm.request_delay_sec * attempt)
            except (urllib.error.URLError, KeyError) as exc:
                if attempt == max_attempts:
                    raise RuntimeError(
                        f"LLM request failed after {attempt} attempts: {exc}"
                    ) from exc
                time.sleep(self.cfg.llm.request_delay_sec * attempt)

        return ""

    def _extract_filters_with_llm(self, question: str) -> QueryFilterPlan:
        """Use the configured LLM with Structured Outputs to parse natural-language filters."""
        schema_json = json.dumps(QueryFilterPlan.model_json_schema())
        system_prompt = (
            "You translate natural-language IT incident questions into structured search parameters.\n"
            f"Allowed canonical services: {self._known_services}\n"
            f"Allowed categories: {self._known_categories}\n"
            "Rules:\n"
            "- Map informal service references (e.g., 'payments') to matching canonical names in Allowed canonical services.\n"
            "- If the user explicitly names a specific technical service identifier slug (e.g., 'billing-stream-worker', 'kubernetes-ingress', 'warehouse-oracle-db') not in Allowed canonical services, STILL include that exact lowercase slug in services.\n"
            "- If related_change_id is present (e.g., CHG-0004), leave services empty [] because changes frequently trigger incidents on downstream dependent services.\n"
            "- If the question asks about 'downstream services', 'dependent services', or 'cascaded' failures caused by an upstream service, leave services empty [] so downstream tickets are not filtered out.\n"
            "- Map severity words ('critical' -> 'P1', 'high' -> 'P2', 'medium' -> 'P3', 'low' -> 'P4').\n"
            "- Convert relative timeframes ('last week' -> 7, 'last month' -> 30) into integer last_days.\n"
            "- Set valid_resolutions_only=true only when asking how to fix/resolve a general issue (leave false when asking about a specific INC-XXXXXX ticket).\n"
            "- ALWAYS preserve exact ticket IDs (e.g., INC-000097), change IDs (e.g., CHG-0001), and error codes inside semantic_query.\n"
            f"Return valid JSON matching this schema:\n{schema_json}"
        )

        raw_json = self._call_llm(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "query_filter_plan",
                    "strict": False,
                    "schema": QueryFilterPlan.model_json_schema(),
                },
            },
        )

        cleaned = raw_json.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()

        plan = QueryFilterPlan.model_validate_json(cleaned)

        # Keep canonical services AND explicit hyphenated/snake_case service slugs
        validated_services: List[str] = []
        for s in plan.services:
            norm_s = s.strip().lower()
            if not norm_s:
                continue
            if norm_s in self._known_services or _EXPLICIT_SERVICE_SLUG_PATTERN.match(norm_s):
                if norm_s not in validated_services:
                    validated_services.append(norm_s)
        plan.services = validated_services

        if plan.priority:
            p_norm = plan.priority.strip().upper()
            plan.priority = p_norm if p_norm in {"P1", "P2", "P3", "P4"} else None
        if plan.category:
            cat_map = {c.lower(): c for c in self._known_categories}
            plan.category = cat_map.get(plan.category.strip().lower())
        if plan.related_change_id:
            plan.related_change_id = plan.related_change_id.strip().upper()

        # Prevent upstream service over-filtering on change-log or downstream cascade queries
        if plan.related_change_id or _CASCADE_PATTERN.search(question):
            plan.services = []

        # Primary-key lookup: clear secondary metadata filters so exact INC-XXXXXX tickets are never excluded
        mentioned_inc_ids = re.findall(r"\bINC-\d{6}\b", question, re.IGNORECASE)
        if mentioned_inc_ids:
            plan.services = []
            plan.category = None
            plan.priority = None
            plan.related_change_id = None
            plan.last_days = None
            plan.valid_resolutions_only = False
            for inc_id in mentioned_inc_ids:
                if inc_id.upper() not in plan.semantic_query.upper():
                    plan.semantic_query = f"{inc_id.upper()} {plan.semantic_query}".strip()

        if not plan.semantic_query.strip():
            plan.semantic_query = question

        return plan

    def ask(
        self,
        question: str,
        strategy: Optional[str] = None,
        top_k: Optional[int] = None,
        service: Optional[str] = None,
        priority: Optional[str] = None,
        category: Optional[str] = None,
        change_id: Optional[str] = None,
        last_days: Optional[int] = None,
        valid_only: bool = False,
        auto_parse_filters: bool = True,
    ) -> Dict[str, Any]:
        """Execute full RAG query and return synthesized answer + cited source tickets."""
        used_llm_extraction = False
        if auto_parse_filters:
            plan = self._extract_filters_with_llm(question)
            used_llm_extraction = True
        else:
            plan = QueryFilterPlan(semantic_query=question)

        final_services: Optional[Sequence[str]] = (
            [service.strip().lower()] if service else (plan.services or None)
        )
        final_priority: Optional[str] = (
            priority.strip().upper() if priority else plan.priority
        )
        final_category: Optional[str] = category.strip() if category else plan.category
        final_change_id: Optional[str] = (
            change_id.strip().upper() if change_id else plan.related_change_id
        )
        final_quality: Optional[str] = (
            "valid" if (valid_only or plan.valid_resolutions_only) else None
        )

        effective_days = last_days if last_days is not None else plan.last_days
        if effective_days is not None:
            cutoff_dt = datetime.fromtimestamp(self._latest_ticket_ts) - timedelta(
                days=effective_days
            )
            final_min_ts: Optional[int] = int(cutoff_dt.timestamp())
        else:
            final_min_ts = None

        active_filters = {
            "semantic_query": plan.semantic_query,
            "services": list(final_services) if final_services else None,
            "priority": final_priority,
            "category": final_category,
            "related_change_id": final_change_id,
            "last_days": effective_days,
            "min_timestamp": final_min_ts,
            "cutoff_iso": (
                datetime.fromtimestamp(final_min_ts).strftime("%Y-%m-%d %H:%M:%S")
                if final_min_ts
                else None
            ),
            "reference_latest_iso": datetime.fromtimestamp(self._latest_ticket_ts).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "resolution_quality": final_quality,
        }

        hits = self.retriever.search(
            query=plan.semantic_query,
            top_k=top_k,
            strategy=strategy,
            services=final_services,
            priority=final_priority,
            category=final_category,
            related_change_id=final_change_id,
            resolution_quality=final_quality,
            min_timestamp=final_min_ts,
        )

        if not hits:
            return {
                "question": question,
                "strategy": strategy or self.cfg.retrieval.strategy,
                "applied_filters": active_filters,
                "answer": "No matching historical tickets were found for the specified query and metadata filters.",
                "cited_ticket_ids": [],
                "sources": [],
            }

        if used_llm_extraction and self.cfg.llm.request_delay_sec > 0:
            time.sleep(self.cfg.llm.request_delay_sec)

        answer_text = self._generate_grounded_answer(question, hits, active_filters)
        cited_ids = [h.ticket_id for h in hits]

        return {
            "question": question,
            "strategy": strategy or self.cfg.retrieval.strategy,
            "applied_filters": active_filters,
            "answer": answer_text,
            "cited_ticket_ids": cited_ids,
            "sources": [
                {
                    "rank": h.rank,
                    "ticket_id": h.ticket_id,
                    "score": h.score,
                    "dense_score": h.dense_score,
                    "bm25_score": h.bm25_score,
                    "rerank_score": h.rerank_score,
                    "service": h.ticket_data.get("affected_service"),
                    "priority": h.ticket_data.get("priority"),
                    "category": h.ticket_data.get("category"),
                    "created_at": h.ticket_data.get("created_at"),
                    "short_description": h.ticket_data.get("short_description"),
                    "resolution_quality": h.ticket_data.get("resolution_quality"),
                    "resolution_notes": h.ticket_data.get("resolution_notes"),
                }
                for h in hits
            ],
        }

    def _generate_grounded_answer(
        self,
        question: str,
        hits: List[RetrievedTicket],
        active_filters: Dict[str, Any],
    ) -> str:
        """Synthesize a grounded answer from retrieved tickets with explicit ticket ID citations."""
        context_blocks: List[str] = []
        for h in hits:
            t = h.ticket_data
            res_text = (
                t.get("resolution_notes")
                if t.get("resolution_quality") == "valid" and t.get("resolution_notes")
                else "Not documented (stub/empty)"
            )
            block = (
                f"[{t['ticket_id']}] Service: {t['affected_service']} | Priority: {t['priority']} | "
                f"Category: {t['category']} | Created: {t['created_at']} | "
                f"Change: {t.get('related_change_id') or 'None'}\n"
                f"Summary: {t['short_description']}\n"
                f"Description: {t['description']}\n"
                f"Verified Resolution: {res_text}"
            )
            context_blocks.append(block)

        system_prompt = (
            "You are an IT Incident Intelligence Assistant. Answer the user's question using ONLY "
            "the retrieved incident tickets provided below. All retrieved tickets have ALREADY passed "
            "the applied metadata and date filters (relative windows like 'last 30 days' are anchored to "
            "reference_latest_iso in the dataset). When a specific INC-XXXXXX ticket is requested and present, "
            "report its exact summary, root cause, and verified resolution directly. Across multi-ticket summaries, "
            "include all documented root causes and remediation steps from the matching tickets. Cite every factual "
            "claim, root cause, or resolution step with its exact ticket ID in brackets (e.g., [INC-000680]). "
            "End with a 'Referenced Ticket IDs:' line listing all cited IDs."
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Applied Filters (Already Enforced): {json.dumps(active_filters)}\n\n"
            f"Retrieved Incident Tickets:\n" + "\n\n---\n\n".join(context_blocks)
        )

        return self._call_llm(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ask natural-language questions over IT incident tickets."
    )
    parser.add_argument("--question", "-q", required=True, help="Natural language question.")
    parser.add_argument("--strategy", default=None, help="dense | hybrid | hybrid_rerank")
    parser.add_argument("--top-k", type=int, default=None, help="Number of tickets to retrieve.")
    parser.add_argument("--service", default=None, help="Optional explicit service filter.")
    parser.add_argument("--priority", default=None, help="Optional explicit priority filter (P1-P4).")
    parser.add_argument("--category", default=None, help="Optional explicit category filter.")
    parser.add_argument("--change-id", default=None, help="Optional explicit change ID filter.")
    parser.add_argument("--last-days", type=int, default=None, help="Optional lookback window in days.")
    parser.add_argument("--valid-only", action="store_true", help="Only retrieve tickets with valid fixes.")
    parser.add_argument("--no-auto-parse", action="store_true", help="Disable LLM filter extraction.")
    parser.add_argument("--json", action="store_true", help="Print full JSON output.")
    args = parser.parse_args()

    config = load_config()
    assistant = TicketRAGAssistant(config)
    result = assistant.ask(
        question=args.question,
        strategy=args.strategy,
        top_k=args.top_k,
        service=args.service,
        priority=args.priority,
        category=args.category,
        change_id=args.change_id,
        last_days=args.last_days,
        valid_only=args.valid_only,
        auto_parse_filters=not args.no_auto_parse,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("\n=== Extracted Search Plan & Applied Filters ===")
        print(json.dumps(result["applied_filters"], indent=2))
        print("\n=== Grounded Answer ===")
        print(result["answer"])
        print("\n=== Top Retrieved Sources ===")
        for src in result["sources"]:
            print(
                f"  #{src['rank']} {src['ticket_id']} | {src['service']} | {src['priority']} | "
                f"{src['created_at']} | score={src['score']} | {src['short_description']}"
            )