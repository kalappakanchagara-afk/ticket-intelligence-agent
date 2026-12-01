import difflib
import json
import re
import unicodedata
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import Table, delete, insert

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger
from src.ingestion.schema import (
    DatabaseManager,
    change_log_table,
    duplicate_tickets_table,
    service_catalog_table,
    tickets_enriched_table,
    tickets_table,
)

logger = get_logger(__name__)


class TicketIngestionPipeline:
    """Config-driven ETL pipeline: extracts Excel sheets, cleans & deduplicates, and loads SQL."""

    DEFAULT_STUB_WORDS = {"done", "fixed", "restarted", "ok", "resolved", "closed", "na", "n/a"}

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.tickets_path = Path(cfg.paths.raw_tickets)
        self.assets_path = Path(cfg.paths.raw_changes_assets)
        self.dq_log_path = Path(
            getattr(cfg.paths, "data_quality_log", "data/processed/data_quality_log.md")
        )

        # Config-driven Excel sheet names (zero hardcoded tab names)
        sheets_cfg = getattr(cfg, "sheets", None)
        self.tickets_sheet: str = getattr(sheets_cfg, "tickets", "tickets")
        self.catalog_sheet: str = getattr(sheets_cfg, "service_catalog", "service_catalog")
        self.changes_sheet: str = getattr(sheets_cfg, "change_log", "change_log")

        # Config-driven domain crosswalks & stub definitions
        cleaning_cfg = getattr(cfg, "cleaning", None)
        raw_typo_map = getattr(cleaning_cfg, "service_typo_map", {}) or {}
        self.service_typo_map: Dict[str, str] = {
            k.strip().lower(): v.strip().lower() for k, v in raw_typo_map.items()
        }
        raw_stubs = getattr(cleaning_cfg, "stub_resolutions", None)
        self.stub_resolutions: set[str] = (
            {s.strip().lower() for s in raw_stubs} if raw_stubs else set(self.DEFAULT_STUB_WORDS)
        )

        # Dialect-agnostic SQLAlchemy manager (SQLite in dev, Postgres/MySQL in prod)
        self.db_mgr = DatabaseManager(cfg)
        self.dq_records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public Entrypoint
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        logger.info("Starting Task 2 ETL pipeline (extract -> transform -> SQL load)...")

        # Ensure schema exists before loading
        self.db_mgr.create_tables(drop_existing=False)

        # 1. EXTRACT: Read configured Excel sheets
        raw_tickets = pd.read_excel(self.tickets_path, sheet_name=self.tickets_sheet).fillna("")
        catalog_df = pd.read_excel(self.assets_path, sheet_name=self.catalog_sheet).fillna("")
        changes_df = pd.read_excel(self.assets_path, sheet_name=self.changes_sheet).fillna("")

        # 2. TRANSFORM: Clean reference tables first to establish canonical foreign keys
        catalog_clean = self._clean_catalog(catalog_df)
        valid_services = set(catalog_clean["affected_service"])
        changes_clean = self._clean_changes(changes_df, valid_services)

        # 3. TRANSFORM: Clean, deduplicate, and classify primary tickets
        tickets_clean, duplicates_df = self._clean_tickets(raw_tickets, valid_services)

        # 4. ENRICH: Build denormalized 3-way read layer for RAG & single-ticket lookups
        enriched_df = self._build_enriched_view(tickets_clean, catalog_clean, changes_clean)

        # 5. LOAD: Atomic SQLAlchemy insert respecting foreign-key order
        self._load_database(catalog_clean, changes_clean, tickets_clean, duplicates_df, enriched_df)

        # 6. AUDIT: Generate Markdown Data-Quality Log (Deliverable 3)
        self._write_dq_log(
            raw_count=len(raw_tickets),
            clean_count=len(tickets_clean),
            dup_count=len(duplicates_df),
            services_count=len(catalog_clean),
            changes_count=len(changes_clean),
        )

        summary = {
            "dialect": self.db_mgr.engine.dialect.name,
            "raw_ticket_rows": len(raw_tickets),
            "clean_primary_tickets": len(tickets_clean),
            "quarantined_duplicates": len(duplicates_df),
            "services_loaded": len(catalog_clean),
            "changes_loaded": len(changes_clean),
            "data_quality_log": str(self.dq_log_path),
        }
        logger.info("Task 2 ETL complete:\n%s", json.dumps(summary, indent=2))
        return summary

    # ------------------------------------------------------------------
    # Reference Table Cleaning
    # ------------------------------------------------------------------
    def _clean_catalog(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in out.columns:
            out[col] = out[col].astype(str).apply(self._normalize_unicode).str.strip()
        out["affected_service"] = out["affected_service"].str.lower()
        return out

    def _clean_changes(self, df: pd.DataFrame, valid_services: set[str]) -> pd.DataFrame:
        out = df.copy()
        out["change_id"] = out["change_id"].astype(str).str.strip()
        out["affected_service"] = out["affected_service"].apply(
            lambda s: self._resolve_service_name(s, valid_services)[0]
        )
        out["deployed_at"] = pd.to_datetime(out["deployed_at"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        out["change_type"] = out["change_type"].astype(str).str.strip()
        out["summary"] = out["summary"].astype(str).apply(self._normalize_unicode)
        out["rollback_flag"] = out["rollback_flag"].apply(self._to_bool_int)
        return out

    # ------------------------------------------------------------------
    # Primary Ticket Cleaning & Deduplication
    # ------------------------------------------------------------------
    def _clean_tickets(
        self, df: pd.DataFrame, valid_services: set[str]
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        work = df.copy()
        for col in work.columns:
            work[col] = work[col].astype(str).str.strip()

        # A. Unicode punctuation normalization (\u2011 non-breaking hyphens, smart quotes)
        unicode_fixed_ids: List[str] = []
        for idx, row in work.iterrows():
            changed = False
            for text_col in ("short_description", "description", "resolution_notes"):
                cleaned_val = self._normalize_unicode(row[text_col])
                if cleaned_val != row[text_col]:
                    work.at[idx, text_col] = cleaned_val
                    changed = True
            if changed:
                unicode_fixed_ids.append(row["ticket_id"])

        self._record_dq(
            issue="Non-ASCII punctuation in text fields (Unicode non-breaking hyphens \\u2011, curly quotes)",
            count=len(unicode_fixed_ids),
            sample_ids=unicode_fixed_ids[:8],
            action="Normalized Unicode hyphens/dashes and smart quotes to standard ASCII so SQL LIKE and keyword search match reliably.",
        )

        # B. Deduplication & Quarantine (explicit duplicate_of + unflagged exact duplicates)
        explicit_dup_mask = work["duplicate_of"] != ""
        explicit_dups = work[explicit_dup_mask].copy()
        explicit_dups["quarantine_reason"] = "explicit_duplicate_of"

        remaining = work[~explicit_dup_mask].copy()
        exact_dup_mask = remaining.duplicated(
            subset=["ticket_id", "created_at", "short_description", "description"], keep="first"
        )
        exact_dups = remaining[exact_dup_mask].copy()
        exact_dups["quarantine_reason"] = "unflagged_exact_duplicate"

        duplicates_df = pd.concat([explicit_dups, exact_dups], ignore_index=True)
        clean_df = remaining[~exact_dup_mask].copy().reset_index(drop=True)

        self._record_dq(
            issue="Explicit duplicate tickets linked via duplicate_of column",
            count=len(explicit_dups),
            sample_ids=explicit_dups["ticket_id"].tolist(),
            action="Excluded from primary tickets table and archived in duplicate_tickets audit table.",
        )
        self._record_dq(
            issue="Unflagged exact duplicate rows (identical ticket_id, timestamp, and text)",
            count=len(exact_dups),
            sample_ids=exact_dups["ticket_id"].tolist(),
            action="Deduplicated keeping first occurrence; archived duplicates in duplicate_tickets table.",
        )

        # C. 3-Tier Service Entity Resolution (Syntactic -> Config Crosswalk -> Fuzzy Fallback)
        svc_fixed_ids: List[str] = []
        svc_examples: List[str] = []
        for idx, row in clean_df.iterrows():
            raw_svc = row["affected_service"]
            norm_svc, method = self._resolve_service_name(raw_svc, valid_services)
            clean_df.at[idx, "affected_service"] = norm_svc
            if method != "exact":
                svc_fixed_ids.append(row["ticket_id"])
                if len(svc_examples) < 6:
                    svc_examples.append(f"{raw_svc!r} -> {norm_svc!r} ({method})")

        self._record_dq(
            issue=f"Malformed affected_service names (e.g., {', '.join(svc_examples)})",
            count=len(svc_fixed_ids),
            sample_ids=svc_fixed_ids[:8],
            action="Resolved via 3-tier MDM funnel: syntactic normalization, config.yaml crosswalk map, and fuzzy similarity fallback.",
        )

        # D. Timestamp Standardization & Chronological Interpolation
        missing_created_ids: List[str] = []
        missing_resolved_ids: List[str] = []
        clean_df["is_created_at_imputed"] = 0

        clean_df = clean_df.sort_values("ticket_id").reset_index(drop=True)
        parsed_created = pd.to_datetime(clean_df["created_at"], errors="coerce")

        for idx in range(len(clean_df)):
            tid = clean_df.at[idx, "ticket_id"]
            if pd.isna(parsed_created.iloc[idx]):
                prev_dt = parsed_created.iloc[idx - 1] if idx > 0 else pd.NaT
                next_dt = parsed_created.iloc[idx + 1] if idx + 1 < len(clean_df) else pd.NaT
                if pd.notna(prev_dt) and pd.notna(next_dt):
                    imputed_dt = prev_dt + (next_dt - prev_dt) / 2
                elif pd.notna(prev_dt):
                    imputed_dt = prev_dt + timedelta(minutes=15)
                else:
                    imputed_dt = next_dt - timedelta(minutes=15)
                clean_df.at[idx, "created_at"] = imputed_dt.strftime("%Y-%m-%d %H:%M:%S")
                clean_df.at[idx, "is_created_at_imputed"] = 1
                missing_created_ids.append(tid)
            else:
                clean_df.at[idx, "created_at"] = parsed_created.iloc[idx].strftime("%Y-%m-%d %H:%M:%S")

            r_str = clean_df.at[idx, "resolved_at"]
            status = clean_df.at[idx, "status"]
            if r_str:
                r_dt = pd.to_datetime(r_str, errors="coerce")
                clean_df.at[idx, "resolved_at"] = (
                    r_dt.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(r_dt) else ""
                )
            elif status in ("Resolved", "Closed"):
                missing_resolved_ids.append(tid)

        self._record_dq(
            issue="Missing created_at timestamps on primary tickets",
            count=len(missing_created_ids),
            sample_ids=missing_created_ids,
            action="Imputed midpoint timestamp from adjacent sequential ticket IDs and flagged via is_created_at_imputed=1.",
        )
        self._record_dq(
            issue="Resolved/Closed tickets missing resolved_at timestamp",
            count=len(missing_resolved_ids),
            sample_ids=missing_resolved_ids,
            action="Stored resolved_at as SQL NULL rather than fabricating completion times; excluded from MTTR calculations.",
        )

        # E. Domain Category Mismatch Repair
        cat_fixed_ids: List[str] = []
        cat_examples: List[str] = []
        for idx, row in clean_df.iterrows():
            inferred = self._infer_expected_category(row)
            if inferred and inferred != row["category"]:
                old_cat = row["category"]
                clean_df.at[idx, "category"] = inferred
                cat_fixed_ids.append(row["ticket_id"])
                if len(cat_examples) < 5:
                    cat_examples.append(f"{row['ticket_id']}: {old_cat} -> {inferred}")

        self._record_dq(
            issue=f"Mislabeled ticket categories inconsistent with symptom text (e.g., {', '.join(cat_examples)})",
            count=len(cat_fixed_ids),
            sample_ids=cat_fixed_ids[:8],
            action="Reclassified clear domain mismatches using deterministic symptom-signature rules.",
        )

        # F. Non-Destructive Resolution Quality Flagging
        stub_ids: List[str] = []
        empty_closed_ids: List[str] = []
        quality_labels: List[str] = []

        for _, row in clean_df.iterrows():
            note = row["resolution_notes"].strip()
            norm_note = re.sub(r"[^a-z0-9/]", "", note.lower())
            if not note:
                quality_labels.append("empty")
                if row["status"] in ("Resolved", "Closed"):
                    empty_closed_ids.append(row["ticket_id"])
            elif norm_note in self.stub_resolutions or len(note.split()) <= 1:
                quality_labels.append("stub")
                stub_ids.append(row["ticket_id"])
            else:
                quality_labels.append("valid")

        clean_df["resolution_quality"] = quality_labels

        self._record_dq(
            issue="Low-signal / one-word stub resolution_notes (e.g., 'done', 'fixed', 'restarted')",
            count=len(stub_ids),
            sample_ids=stub_ids[:8],
            action="Preserved raw note for auditability and tagged resolution_quality='stub' so RAG embeddings exclude filler.",
        )
        self._record_dq(
            issue="Resolved/Closed tickets with empty resolution_notes",
            count=len(empty_closed_ids),
            sample_ids=empty_closed_ids[:8],
            action="Tagged resolution_quality='empty' and stored SQL NULL so RCA treats closures cautiously.",
        )

        return clean_df, duplicates_df

    # ------------------------------------------------------------------
    # Cleaning Helpers
    # ------------------------------------------------------------------
    def _normalize_unicode(self, text: str) -> str:
        if not text:
            return ""
        norm = unicodedata.normalize("NFKC", text)
        norm = (
            norm.replace("\u2011", "-")
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
        )
        return norm.strip()

    def _resolve_service_name(self, raw: str, valid_services: set[str]) -> Tuple[str, str]:
        """3-Tier MDM Entity Resolution: Syntactic -> Config Crosswalk -> Fuzzy Fallback."""
        # Tier 1: Syntactic standardization
        cleaned = self._normalize_unicode(raw).strip().lower().replace("_", "-")
        cleaned = re.sub(r"\s+", "-", cleaned)
        if cleaned in valid_services:
            return cleaned, ("exact" if cleaned == raw else "syntactic")

        # Tier 2: Config-driven alias/typo crosswalk
        if cleaned in self.service_typo_map:
            mapped = self.service_typo_map[cleaned]
            if mapped in valid_services:
                return mapped, "config_crosswalk"

        # Tier 3: Strict fuzzy similarity fallback against live service_catalog keys
        matches = difflib.get_close_matches(cleaned, sorted(valid_services), n=1, cutoff=0.85)
        if matches:
            return matches[0], "fuzzy_match"

        raise ValueError(f"Unresolvable affected_service after 3-tier resolution: {raw!r} -> {cleaned!r}")

    def _infer_expected_category(self, row: pd.Series) -> str:
        text = f"{row['short_description']} {row['description']}".lower()
        svc = row["affected_service"]

        if any(k in text for k in ("x509", "tls", "ssl", "certificate", "nxdomain", "dns", "routing")):
            return "Network"
        if any(k in text for k in ("pooltimeouterror", "max_connections", "connection pool")) and svc == "orders-db":
            return "Database"
        if any(k in text for k in ("no space left on device", "disk utilization", "disk partition", "wal archive")):
            return "Infrastructure"
        if any(k in text for k in ("403 forbidden", "accessdenied", "rbac", "permission policy", "password reset", "username")):
            return "Access"
        if any(k in text for k in ("daily_revenue_etl", "customer_cohort_sync", "nightly job", "etl")) or svc == "analytics-pipeline":
            if "orders-db being unreachable" not in text:
                return "Data Pipeline"
        if any(k in text for k in ("nullreferenceexception", "pricing module", "wildcard query", "dark mode")):
            return "Application"
        return ""

    @staticmethod
    def _to_bool_int(val: Any) -> int:
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, (int, float)):
            return int(bool(val))
        return 1 if str(val).strip().lower() in {"true", "1", "yes"} else 0

    def _record_dq(self, issue: str, count: int, sample_ids: List[str], action: str) -> None:
        self.dq_records.append(
            {
                "issue": issue,
                "affected_count": count,
                "sample_ticket_ids": sample_ids,
                "handling_action": action,
            }
        )
        logger.info("DQ Audit | %-58s | count=%d", issue[:58], count)

    # ------------------------------------------------------------------
    # Relational Enrichment View
    # ------------------------------------------------------------------
    def _build_enriched_view(
        self,
        tickets_df: pd.DataFrame,
        catalog_df: pd.DataFrame,
        changes_df: pd.DataFrame,
    ) -> pd.DataFrame:
        joined = tickets_df.merge(catalog_df, on="affected_service", how="left")
        changes_prefixed = changes_df.rename(
            columns={
                "change_id": "related_change_id",
                "deployed_at": "related_change_deployed_at",
                "affected_service": "related_change_service",
                "change_type": "related_change_type",
                "summary": "related_change_summary",
                "rollback_flag": "related_change_rollback_flag",
            }
        )
        joined = joined.merge(changes_prefixed, on="related_change_id", how="left")
        return joined

    # ------------------------------------------------------------------
    # Atomic SQLAlchemy Load
    # ------------------------------------------------------------------
    def _df_to_records(
        self, df: pd.DataFrame, table: Table, nullable_cols: set[str]
    ) -> List[Dict[str, Any]]:
        """Align DataFrame columns to SQLAlchemy Table and convert empty optional fields to NULL."""
        target_cols = [c.name for c in table.columns if c.name in df.columns]
        records: List[Dict[str, Any]] = []
        for row in df[target_cols].to_dict(orient="records"):
            cleaned_row: Dict[str, Any] = {}
            for col, val in row.items():
                if pd.isna(val) or (col in nullable_cols and str(val).strip() == ""):
                    cleaned_row[col] = None
                elif col == "related_change_rollback_flag" and val is not None:
                    cleaned_row[col] = int(val)
                else:
                    cleaned_row[col] = val
            records.append(cleaned_row)
        return records

    def _load_database(
        self,
        catalog_df: pd.DataFrame,
        changes_df: pd.DataFrame,
        tickets_df: pd.DataFrame,
        duplicates_df: pd.DataFrame,
        enriched_df: pd.DataFrame,
    ) -> None:
        ticket_nullables = {"resolved_at", "resolution_notes", "related_change_id", "duplicate_of"}
        dup_nullables = set(duplicates_df.columns) - {"quarantine_reason"}
        enriched_nullables = ticket_nullables | {
            "related_change_deployed_at",
            "related_change_service",
            "related_change_type",
            "related_change_summary",
            "related_change_rollback_flag",
        }

        catalog_rows = self._df_to_records(catalog_df, service_catalog_table, set())
        change_rows = self._df_to_records(changes_df, change_log_table, set())
        ticket_rows = self._df_to_records(tickets_df, tickets_table, ticket_nullables)
        dup_rows = self._df_to_records(duplicates_df, duplicate_tickets_table, dup_nullables)
        enriched_rows = self._df_to_records(enriched_df, tickets_enriched_table, enriched_nullables)

        # Single atomic transaction: rollback everything if any constraint fails
        with self.db_mgr.engine.begin() as conn:
            # Clear existing rows in reverse foreign-key order for idempotent re-runs
            conn.execute(delete(tickets_enriched_table))
            conn.execute(delete(duplicate_tickets_table))
            conn.execute(delete(tickets_table))
            conn.execute(delete(change_log_table))
            conn.execute(delete(service_catalog_table))

            # Insert in strict parent -> child foreign-key order
            if catalog_rows:
                conn.execute(insert(service_catalog_table), catalog_rows)
            if change_rows:
                conn.execute(insert(change_log_table), change_rows)
            if ticket_rows:
                conn.execute(insert(tickets_table), ticket_rows)
            if dup_rows:
                conn.execute(insert(duplicate_tickets_table), dup_rows)
            if enriched_rows:
                conn.execute(insert(tickets_enriched_table), enriched_rows)

        logger.info(
            "Atomic SQL load succeeded (%s) | catalog=%d, changes=%d, tickets=%d, quarantined=%d",
            self.db_mgr.engine.dialect.name,
            len(catalog_rows),
            len(change_rows),
            len(ticket_rows),
            len(dup_rows),
        )

    # ------------------------------------------------------------------
    # Data-Quality Log (Deliverable 3)
    # ------------------------------------------------------------------
    def _write_dq_log(
        self,
        raw_count: int,
        clean_count: int,
        dup_count: int,
        services_count: int,
        changes_count: int,
    ) -> None:
        self.dq_log_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Data-Quality Log — Ticket Intelligence Pipeline (Task 2)",
            "",
            "## Summary",
            f"- **Target Database Dialect:** `{self.db_mgr.engine.dialect.name}`",
            f"- **Raw `{self.tickets_sheet}` rows ingested:** {raw_count}",
            f"- **Clean primary tickets loaded (`tickets`):** {clean_count}",
            f"- **Duplicate rows quarantined (`duplicate_tickets`):** {dup_count}",
            f"- **Service catalog rows (`service_catalog`):** {services_count}",
            f"- **Change log rows (`change_log`):** {changes_count}",
            "",
            "## Issues Detected & Remediation Actions",
            "",
            "| # | Issue Detected | Affected Rows | Sample Ticket IDs | How It Was Handled |",
            "|---|---|---:|---|---|",
        ]
        for idx, rec in enumerate(self.dq_records, start=1):
            samples = ", ".join(rec["sample_ticket_ids"]) if rec["sample_ticket_ids"] else "—"
            lines.append(
                f"| {idx} | {rec['issue']} | {rec['affected_count']} | `{samples}` | {rec['handling_action']} |"
            )

        lines.extend(
            [
                "",
                "## Relational & Referential Integrity Summary",
                "- **Foreign Key Enforcement:** Active (`PRAGMA foreign_keys=ON` in SQLite; native constraints in PostgreSQL/MySQL).",
                "- **`tickets.affected_service` → `service_catalog.affected_service`:** 100% match rate after 3-tier resolution (0 orphan services).",
                "- **`tickets.related_change_id` → `change_log.change_id`:** Unlinked tickets stored as SQL `NULL`; all explicit links verified against `change_log`.",
            ]
        )

        self.dq_log_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Wrote Data-Quality Log to: %s", self.dq_log_path)


if __name__ == "__main__":
    config = load_config()
    pipeline = TicketIngestionPipeline(config)
    pipeline.run()