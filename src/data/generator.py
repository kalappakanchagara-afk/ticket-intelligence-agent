import json
import random
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.core.config import AppConfig, load_config
from src.core.llm_factory import get_llm
from src.core.logger import get_logger
from src.data.scenarios import (
    BACKGROUND_NOISE_HINTS,
    DECOY_GROUPS,
    SCENARIOS,
    SERVICE_CATALOG,
)

logger = get_logger(__name__)


class TicketDataGenerator:
    """Deterministic synthetic dataset generator aligned with Onboarding_Assignment_Nov2026.pdf."""

    BASE_START = datetime(2026, 8, 1, 8, 0, 0)  # Fixed 90-day anchor for reproducibility
    WINDOW_DAYS = 90

    VALID_CATEGORIES = [
        "Application", "Database", "Network", "Infrastructure", "Access", "Data Pipeline", "Other"
    ]
    REPORTER_TEAMS = [
        "customer-support", "checkout-ops", "finance-reporting",
        "mobile-team", "sre-monitoring", "platform-ops", "partner-support",
    ]
    REGIONS = ["ap-south-1", "us-east-1", "eu-west-1"]

    def __init__(self, cfg: AppConfig, use_llm: bool = True) -> None:
        self.cfg = cfg
        self.use_llm = use_llm
        self.rng = random.Random(cfg.project.seed)
        self.llm = get_llm(cfg.llm) if use_llm else None
        self.owner_map = {s.affected_service: s.owner_team for s in SERVICE_CATALOG}

    # ------------------------------------------------------------------
    # Public Entrypoint
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        """Generate tickets.xlsx, changes_and_assets.xlsx, and isolated answer_key.csv."""
        logger.info(
            "Starting synthetic dataset generation (seed=%s, num_tickets=%s, use_llm=%s)",
            self.cfg.project.seed,
            self.cfg.project.num_tickets,
            self.use_llm,
        )

        service_df = self._build_service_catalog()
        change_df, scenario_change_map, decoy_change_map = self._build_change_log()
        logger.info(
            "Built service_catalog (%d services) and change_log (%d changes).",
            len(service_df),
            len(change_df),
        )

        tickets, answer_key = self._build_tickets_and_key(
            scenario_change_map, decoy_change_map
        )

        # Inject controlled ~10% realistic data mess into raw tickets only
        messy_tickets_df, mess_stats = self._inject_data_mess(pd.DataFrame(tickets))
        answer_key_df = pd.DataFrame(answer_key)

        self._write_outputs(service_df, change_df, messy_tickets_df, answer_key_df)

        summary = {
            "services": len(service_df),
            "changes": len(change_df),
            "raw_tickets": len(messy_tickets_df),
            "unique_answer_key_rows": len(answer_key_df),
            "mess_stats": mess_stats,
        }
        logger.info("Dataset generation complete:\n%s", json.dumps(summary, indent=2))
        return summary

    # ------------------------------------------------------------------
    # 1. Service Catalog & Change Log 
    # ------------------------------------------------------------------
    def _build_service_catalog(self) -> pd.DataFrame:
        rows = [
            {
                "affected_service": s.affected_service,
                "owner_team": s.owner_team,
                "tier": s.tier,
                "depends_on": ", ".join(s.depends_on) if s.depends_on else "none",
                "runbook_link": s.runbook_link,
            }
            for s in SERVICE_CATALOG
        ]
        return pd.DataFrame(rows)

    def _build_change_log(
        self,
    ) -> Tuple[pd.DataFrame, Dict[str, Tuple[str, datetime]], Dict[str, Tuple[str, datetime]]]:
        changes: List[Dict[str, Any]] = []
        scenario_change_map: Dict[str, Tuple[str, datetime]] = {}
        decoy_change_map: Dict[str, Tuple[str, datetime]] = {}
        change_counter = 1

        # A. Scenario changes (for scenarios that have a change_type)
        change_scenarios = [s for s in SCENARIOS if s.change_type is not None]
        for idx, sc in enumerate(change_scenarios):
            chg_id = f"CHG-{change_counter:04d}"
            change_counter += 1
            day_offset = 6 + idx * 12 + self.rng.randint(0, 2)
            deployed_at = self.BASE_START + timedelta(
                days=day_offset, hours=self.rng.randint(1, 13), minutes=self.rng.randint(0, 59)
            )
            changes.append({
                "change_id": chg_id,
                "deployed_at": deployed_at.strftime("%Y-%m-%d %H:%M:%S"),
                "affected_service": sc.root_cause_service,
                "change_type": sc.change_type,
                "summary": sc.change_summary,
                "rollback_flag": sc.scenario_id in ("RC-01", "RC-05", "RC-06"),
            })
            scenario_change_map[sc.scenario_id] = (chg_id, deployed_at)

        # B. Decoy changes (harmless / non-causal changes)
        for idx, dec in enumerate(DECOY_GROUPS):
            chg_id = f"CHG-{change_counter:04d}"
            change_counter += 1
            day_offset = 20 + idx * 35
            deployed_at = self.BASE_START + timedelta(
                days=day_offset, hours=self.rng.randint(2, 12), minutes=self.rng.randint(0, 59)
            )
            changes.append({
                "change_id": chg_id,
                "deployed_at": deployed_at.strftime("%Y-%m-%d %H:%M:%S"),
                "affected_service": dec["affected_service"],
                "change_type": dec["change_type"],
                "summary": dec["change_summary"],
                "rollback_flag": False,
            })
            decoy_change_map[dec["decoy_id"]] = (chg_id, deployed_at)

        # C. Routine benign background changes
        routine_changes = [
            ("Deployment", "Deployed minor UI copy update and health-check metrics endpoint"),
            ("Config change", "Adjusted non-critical debug log sampling rate"),
            ("Certificate renewal", "Routine automated TLS certificate renewal completed on schedule"),
            ("Patch", "Applied routine OS security patch during maintenance window"),
            ("Migration", "Completed zero-downtime read-replica index compaction"),
        ]
        for _ in range(16):
            chg_id = f"CHG-{change_counter:04d}"
            change_counter += 1
            svc = self.rng.choice(SERVICE_CATALOG).affected_service
            ctype, summary = self.rng.choice(routine_changes)
            deployed_at = self.BASE_START + timedelta(
                days=self.rng.randint(1, self.WINDOW_DAYS - 2),
                hours=self.rng.randint(0, 23),
                minutes=self.rng.randint(0, 59),
            )
            changes.append({
                "change_id": chg_id,
                "deployed_at": deployed_at.strftime("%Y-%m-%d %H:%M:%S"),
                "affected_service": svc,
                "change_type": ctype,
                "summary": summary,
                "rollback_flag": self.rng.random() < 0.1,
            })

        change_df = pd.DataFrame(changes).sort_values("deployed_at").reset_index(drop=True)
        return change_df, scenario_change_map, decoy_change_map

    # ------------------------------------------------------------------
    # 2. Batched LLM Text Variation (with Deterministic Fallback)
    # ------------------------------------------------------------------
    def _generate_text_variants(
        self,
        group_name: str,
        service: str,
        symptom_hints: List[str],
        resolution_hints: List[str],
        count: int = 12,
    ) -> List[Dict[str, str]]:
        """Generate varied realistic (short_description, description, resolution_notes) templates."""
        fallback = [
            {
                "short_description": f"[{service}] {symptom_hints[i % len(symptom_hints)][:72]}",
                "description": (
                    f"Reported issue on {service}: {symptom_hints[i % len(symptom_hints)]}. "
                    f"Observed by users and flagged for investigation."
                ),
                "resolution_notes": resolution_hints[i % len(resolution_hints)],
            }
            for i in range(count)
        ]

        if not self.use_llm or self.llm is None or group_name == "RC-10":
            return fallback

        prompt = (
            f"Generate {count} distinct, realistic IT service-desk ticket templates as a JSON array.\n"
            f"Service: {service}\n"
            f"Symptom cues: {json.dumps(symptom_hints)}\n"
            f"Resolution cues: {json.dumps(resolution_hints)}\n"
            "Rules:\n"
            "- Return ONLY valid JSON: a list of objects with keys 'short_description', 'description', 'resolution_notes'.\n"
            "- Vary reporter style (end-user reports, L1 support escalations, automated monitoring alerts).\n"
            "- Do NOT mention any scenario IDs (like RC-01) or change IDs (like CHG-0001).\n"
            "- Keep short_description to one concise line and description to 1-3 sentences."
        )

        try:
            logger.info("Requesting %d LLM text variants for group=%s (service=%s)", count, group_name, service)
            time.sleep(self.cfg.llm.request_delay_sec)
            resp = self.llm.invoke(prompt).content
            match = re.search(r"\[.*\]", resp, re.DOTALL)
            if not match:
                logger.warning("No JSON array in LLM response for %s; using fallback.", group_name)
                return fallback
            parsed = json.loads(match.group(0))
            valid = [
                {
                    "short_description": str(item.get("short_description", "")).strip(),
                    "description": str(item.get("description", "")).strip(),
                    "resolution_notes": str(item.get("resolution_notes", "")).strip(),
                }
                for item in parsed
                if isinstance(item, dict) and item.get("short_description") and item.get("description")
            ]
            if len(valid) >= 3:
                return valid
            logger.warning("Too few valid variants (%d) for %s; using fallback.", len(valid), group_name)
            return fallback
        except Exception as exc:
            logger.warning("LLM batch failed for %s (%s); using deterministic fallback.", group_name, exc)
            return fallback

    # ------------------------------------------------------------------
    # 3. Build 700 Tickets + Isolated Answer Key
    # ------------------------------------------------------------------
    def _build_tickets_and_key(
        self,
        scenario_change_map: Dict[str, Tuple[str, datetime]],
        decoy_change_map: Dict[str, Tuple[str, datetime]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        raw_records: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        # A. 10 Root-Cause Scenarios (RC-01 to RC-10 -> 200 tickets, 14-24 per cluster)
        for sc in SCENARIOS:
            variants = self._generate_text_variants(
                sc.scenario_id,
                sc.affected_services[0],
                sc.symptom_hints,
                sc.resolution_hints,
                count=12,
            )
            linked_chg, anchor_time = scenario_change_map.get(sc.scenario_id, (None, None))

            for i in range(sc.ticket_count):
                svc = sc.affected_services[i % len(sc.affected_services)]
                created_at = self._sample_scenario_time(sc.time_pattern, anchor_time)
                tpl = variants[i % len(variants)]

                # Link change ID on ~40% of tickets when a linked change exists (realistic partial linking)
                rel_chg = linked_chg if (linked_chg and self.rng.random() < 0.4) else ""

                rec = self._make_ticket_record(
                    created_at=created_at,
                    priority=sc.priority,
                    category=sc.category,
                    service=svc,
                    environment="prod",
                    tpl=tpl,
                    related_change_id=rel_chg,
                    forced_region=sc.forced_region,
                    forced_reporter_team=sc.forced_reporter_team,
                    force_empty_resolution=(sc.scenario_id == "RC-10"),
                )
                key = {
                    "true_root_cause_id": sc.scenario_id,
                    "can_be_diagnosed": "yes" if sc.can_be_diagnosed else "no",
                    "root_cause_service": sc.root_cause_service,
                    "root_cause_label": sc.root_cause_label,
                    "linked_change_id": linked_chg or "NONE",
                }
                raw_records.append((rec, key))

        # B. 2 Decoy Groups (DECOY-01, DECOY-02 -> 50 tickets)
        for dec in DECOY_GROUPS:
            variants = self._generate_text_variants(
                dec["decoy_id"],
                dec["affected_service"],
                dec["symptom_hints"],
                dec["resolution_hints"],
                count=10,
            )
            _, anchor_time = decoy_change_map[dec["decoy_id"]]

            for i in range(dec["ticket_count"]):
                created_at = anchor_time + timedelta(minutes=self.rng.randint(15, 36 * 60))
                tpl = variants[i % len(variants)]
                rec = self._make_ticket_record(
                    created_at=created_at,
                    priority=self.rng.choice(["P2", "P3"]),
                    category=dec["category"],
                    service=dec["affected_service"],
                    environment="prod",
                    tpl=tpl,
                )
                key = {
                    "true_root_cause_id": dec["decoy_id"],
                    "can_be_diagnosed": "no",
                    "root_cause_service": "none",
                    "root_cause_label": "DECOY: Benign/client issue unrelated to recent change",
                    "linked_change_id": "NONE",
                }
                raw_records.append((rec, key))

        # C. ~15% Background Noise (105 of 700 tickets)
        noise_count = int(round(self.cfg.project.num_tickets * 0.15))
        noise_hints_only = [h[1] for h in BACKGROUND_NOISE_HINTS]
        noise_variants = self._generate_text_variants(
            "NOISE",
            "api-gateway",
            noise_hints_only,
            ["Completed routine user request and closed ticket."],
            count=12,
        )
        for i in range(noise_count):
            cat, _ = BACKGROUND_NOISE_HINTS[i % len(BACKGROUND_NOISE_HINTS)]
            svc = self.rng.choice(SERVICE_CATALOG).affected_service
            created_at = self._random_window_time()
            tpl = noise_variants[i % len(noise_variants)]
            rec = self._make_ticket_record(
                created_at=created_at,
                priority="P4",
                category=cat,
                service=svc,
                environment=self.rng.choices(["prod", "staging"], weights=[85, 15], k=1)[0],
                tpl=tpl,
            )
            key = {
                "true_root_cause_id": "NOISE",
                "can_be_diagnosed": "no",
                "root_cause_service": "none",
                "root_cause_label": "NOISE: Routine non-incident request",
                "linked_change_id": "NONE",
            }
            raw_records.append((rec, key))

        # D. Remaining Routine Operational Tickets (to reach exact 700 unique tickets)
        routine_count = self.cfg.project.num_tickets - len(raw_records)
        routine_hints = [
            "Transient HTTP 502 retry succeeded on second attempt",
            "Staging environment test suite triggered alert during load test",
            "Minor UI alignment issue on order history table",
            "Slow export query on non-critical reporting endpoint",
        ]
        routine_variants = self._generate_text_variants(
            "ROUTINE",
            "checkout-web",
            routine_hints,
            ["Monitored service; transient spike resolved automatically."],
            count=12,
        )
        for i in range(routine_count):
            svc = self.rng.choice(SERVICE_CATALOG).affected_service
            created_at = self._random_window_time()
            tpl = routine_variants[i % len(routine_variants)]
            rec = self._make_ticket_record(
                created_at=created_at,
                priority=self.rng.choice(["P3", "P4"]),
                category=self.rng.choice(["Application", "Infrastructure", "Other"]),
                service=svc,
                environment=self.rng.choices(["prod", "staging"], weights=[75, 25], k=1)[0],
                tpl=tpl,
            )
            key = {
                "true_root_cause_id": "NONE",
                "can_be_diagnosed": "no",
                "root_cause_service": "none",
                "root_cause_label": "ROUTINE: Standalone operational ticket outside RC scenarios",
                "linked_change_id": "NONE",
            }
            raw_records.append((rec, key))

        # Sort chronologically and assign sequential INC-000001..INC-000700 IDs
        raw_records.sort(key=lambda pair: pair[0]["_created_dt"])

        tickets: List[Dict[str, Any]] = []
        answer_key: List[Dict[str, Any]] = []
        for idx, (rec, key) in enumerate(raw_records, start=1):
            tid = f"INC-{idx:06d}"
            rec.pop("_created_dt")
            tickets.append({"ticket_id": tid, **rec})
            answer_key.append({"ticket_id": tid, **key})

        return tickets, answer_key

    def _random_window_time(self) -> datetime:
        return self.BASE_START + timedelta(
            days=self.rng.randint(0, self.WINDOW_DAYS - 1),
            hours=self.rng.randint(0, 23),
            minutes=self.rng.randint(0, 59),
        )

    def _sample_scenario_time(
        self, pattern: str, anchor_time: Optional[datetime]
    ) -> datetime:
        if pattern == "after_change" and anchor_time is not None:
            return anchor_time + timedelta(minutes=self.rng.randint(10, 48 * 60))
        if pattern == "peak_hours":
            day = self.rng.randint(2, self.WINDOW_DAYS - 2)
            peak_hour = self.rng.choice([10, 11, 12, 13, 18, 19, 20])
            return self.BASE_START.replace(hour=0, minute=0) + timedelta(
                days=day, hours=peak_hour, minutes=self.rng.randint(0, 59)
            )
        if pattern == "daily_cron":
            day = self.rng.randint(3, self.WINDOW_DAYS - 2)
            return self.BASE_START.replace(hour=0, minute=0) + timedelta(
                days=day, hours=2, minutes=self.rng.randint(5, 25)
            )
        return self._random_window_time()

    def _make_ticket_record(
        self,
        created_at: datetime,
        priority: str,
        category: str,
        service: str,
        environment: str,
        tpl: Dict[str, str],
        related_change_id: str = "",
        forced_region: Optional[str] = None,
        forced_reporter_team: Optional[str] = None,
        force_empty_resolution: bool = False,
    ) -> Dict[str, Any]:
        status = self.rng.choices(
            ["Resolved", "Closed", "Open", "In Progress"], weights=[55, 30, 8, 7], k=1
        )[0]
        resolved_at: Optional[str] = ""
        if status in ("Resolved", "Closed"):
            res_dt = created_at + timedelta(minutes=self.rng.randint(25, 16 * 60))
            resolved_at = res_dt.strftime("%Y-%m-%d %H:%M:%S")

        region = forced_region or self.rng.choice(self.REGIONS)
        reporter_team = forced_reporter_team or self.rng.choice(self.REPORTER_TEAMS)
        assignment_group = self.owner_map.get(service, "platform-ops")
        req_id = f"req-{self.rng.randint(100000, 999999)}"
        desc = f"{tpl['description']} (region={region}, trace={req_id})"

        res_notes = "" if (force_empty_resolution or not resolved_at) else tpl["resolution_notes"]

        return {
            "_created_dt": created_at,
            "created_at": created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "resolved_at": resolved_at,
            "priority": priority,
            "category": category,
            "affected_service": service,
            "environment": environment,
            "reporter_team": reporter_team,
            "assignment_group": assignment_group,
            "short_description": tpl["short_description"],
            "description": desc,
            "resolution_notes": res_notes,
            "status": status,
            "related_change_id": related_change_id,
            "duplicate_of": "",
        }

    # ------------------------------------------------------------------
    # 4. Controlled ~10% Data Mess Injection (Exact PDF Mess Types)
    # ------------------------------------------------------------------
    def _inject_data_mess(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Inject ~10% realistic mess: typos, empty/one-word resolution notes, wrong category, missing timestamps, duplicates."""
        messy = df.copy()
        n = len(messy)
        indices = list(range(n))
        self.rng.shuffle(indices)

        # ~10% of 700 = 70 rows split across the 5 mess types listed in PDF Section 3
        typo_idx = indices[0:16]          # Service name typos / casing / underscore variants
        res_note_idx = indices[16:32]     # Empty or one-word resolution notes ("done", "restarted", "fixed")
        wrong_cat_idx = indices[32:46]    # Wrong category assigned
        missing_ts_idx = indices[46:56]   # Missing created_at or missing resolved_at on Resolved ticket
        dup_idx = indices[56:70]          # 14 duplicate rows (7 flagged via duplicate_of, 7 unflagged exact/near dups)

        for i in typo_idx:
            svc = str(messy.at[i, "affected_service"])
            style = self.rng.choice(["upper", "underscore", "spaces", "typo"])
            if style == "upper":
                messy.at[i, "affected_service"] = svc.upper()
            elif style == "underscore":
                messy.at[i, "affected_service"] = svc.replace("-", "_")
            elif style == "spaces":
                messy.at[i, "affected_service"] = f"  {svc}  "
            else:
                messy.at[i, "affected_service"] = svc.replace("payments", "paymnts").replace("service", "servce")

        for i in res_note_idx:
            messy.at[i, "resolution_notes"] = self.rng.choice(["", "done", "fixed", "restarted", "ok"])

        for i in wrong_cat_idx:
            cur = str(messy.at[i, "category"])
            other_cats = [c for c in self.VALID_CATEGORIES if c != cur]
            messy.at[i, "category"] = self.rng.choice(other_cats)

        for i in missing_ts_idx:
            if self.rng.random() < 0.5:
                messy.at[i, "created_at"] = ""
            else:
                messy.at[i, "status"] = "Resolved"
                messy.at[i, "resolved_at"] = ""

        # Add duplicates (half explicitly linked via duplicate_of, half unflagged duplicate rows)
        dup_rows = []
        for pos, i in enumerate(dup_idx):
            row_copy = messy.iloc[i].copy()
            if pos < len(dup_idx) // 2:
                orig_id = row_copy["ticket_id"]
                row_copy["ticket_id"] = f"INC-{n + pos + 1:06d}"
                row_copy["duplicate_of"] = orig_id
            dup_rows.append(row_copy)

        messy = pd.concat([messy, pd.DataFrame(dup_rows)], ignore_index=True)

        stats = {
            "service_typos_and_casing": len(typo_idx),
            "empty_or_one_word_resolution_notes": len(res_note_idx),
            "wrong_category_rows": len(wrong_cat_idx),
            "missing_timestamps": len(missing_ts_idx),
            "duplicate_rows_added": len(dup_idx),
        }
        return messy, stats

    # ------------------------------------------------------------------
    # 5. Write Outputs
    # ------------------------------------------------------------------
    def _write_outputs(
        self,
        service_df: pd.DataFrame,
        change_df: pd.DataFrame,
        tickets_df: pd.DataFrame,
        answer_key_df: pd.DataFrame,
    ) -> None:
        raw_tickets_path = Path(self.cfg.paths.raw_tickets)
        raw_assets_path = Path(self.cfg.paths.raw_changes_assets)
        answer_key_path = Path(self.cfg.paths.answer_key)

        for p in (raw_tickets_path, raw_assets_path, answer_key_path):
            p.parent.mkdir(parents=True, exist_ok=True)

        with pd.ExcelWriter(raw_assets_path, engine="openpyxl") as writer:
            service_df.to_excel(writer, sheet_name="service_catalog", index=False)
            change_df.to_excel(writer, sheet_name="change_log", index=False)

        with pd.ExcelWriter(raw_tickets_path, engine="openpyxl") as writer:
            tickets_df.to_excel(writer, sheet_name="tickets", index=False)

        answer_key_df.to_csv(answer_key_path, index=False)
        logger.info(
            "Saved outputs: %s, %s, %s",
            raw_assets_path,
            raw_tickets_path,
            answer_key_path,
        )


if __name__ == "__main__":
    config = load_config()
    generator = TicketDataGenerator(config, use_llm=True)
    generator.run()