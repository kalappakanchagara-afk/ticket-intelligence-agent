import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.core.config import AppConfig, load_config
from src.core.logger import get_logger
from src.data.scenarios import SCENARIOS

logger = get_logger(__name__)


class DatasetValidator:
    """Validates generated raw Excel files and isolated evaluation answer key against assignment rules."""

    EXPECTED_TICKET_COLS = [
        "ticket_id", "created_at", "resolved_at", "priority", "category",
        "affected_service", "environment", "reporter_team", "assignment_group",
        "short_description", "description", "resolution_notes", "status",
        "related_change_id", "duplicate_of",
    ]
    EXPECTED_CHANGE_COLS = [
        "change_id", "deployed_at", "affected_service",
        "change_type", "summary", "rollback_flag",
    ]
    EXPECTED_CATALOG_COLS = [
        "affected_service", "owner_team", "tier", "depends_on", "runbook_link",
    ]
    EXPECTED_ANSWER_KEY_COLS = [
        "ticket_id", "true_root_cause_id", "can_be_diagnosed",
    ]

    VALID_ENUMS = {
        "priority": {"P1", "P2", "P3", "P4"},
        "category": {
            "Application", "Database", "Network",
            "Infrastructure", "Access", "Data Pipeline", "Other",
        },
        "environment": {"prod", "staging"},
        "status": {"Open", "In Progress", "Resolved", "Closed"},
        "change_type": {
            "Deployment", "Config change", "Certificate renewal", "Patch", "Migration",
        },
        "tier": {"Tier 1", "Tier 2", "Tier 3"},
    }

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.tickets_path = Path(cfg.paths.raw_tickets)
        self.assets_path = Path(cfg.paths.raw_changes_assets)
        self.answer_key_path = Path(cfg.paths.answer_key)

    def run(self) -> Dict[str, Any]:
        """Execute all integrity checks and return a structured audit report."""
        logger.info("Starting dataset validation...")

        for path in (self.tickets_path, self.assets_path, self.answer_key_path):
            if not path.exists():
                raise FileNotFoundError(f"Required dataset file missing: {path}")

        tickets_df = pd.read_excel(self.tickets_path, sheet_name="tickets").fillna("")
        catalog_df = pd.read_excel(self.assets_path, sheet_name="service_catalog").fillna("")
        changes_df = pd.read_excel(self.assets_path, sheet_name="change_log").fillna("")
        key_df = pd.read_csv(self.answer_key_path).fillna("")

        errors: List[str] = []

        # 1. Schema & Enum checks
        errors.extend(self._check_columns(tickets_df, self.EXPECTED_TICKET_COLS, "tickets.xlsx"))
        errors.extend(self._check_columns(catalog_df, self.EXPECTED_CATALOG_COLS, "service_catalog"))
        errors.extend(self._check_columns(changes_df, self.EXPECTED_CHANGE_COLS, "change_log"))
        errors.extend(self._check_columns(key_df, self.EXPECTED_ANSWER_KEY_COLS, "answer_key.csv"))
        errors.extend(self._check_enums(tickets_df, catalog_df, changes_df))

        # 2. ID uniqueness & Duplicate accounting
        errors.extend(self._check_ids_and_duplicates(tickets_df, catalog_df, changes_df, key_df))

        # 3. Foreign key integrity
        errors.extend(self._check_foreign_keys(tickets_df, catalog_df, changes_df))

        # 4. Timestamp ordering (resolved_at >= created_at)
        errors.extend(self._check_timestamps(tickets_df))

        # 5. Scenario cluster sizes, decoy count & noise proportions
        prop_errors, prop_stats = self._check_proportions(key_df)
        errors.extend(prop_errors)

        # 6. Zero ground-truth leakage check
        errors.extend(self._check_no_leakage(tickets_df))

        unique_primary_count = len(set(tickets_df[tickets_df["duplicate_of"] == ""]["ticket_id"]))
        report = {
            "status": "PASSED" if not errors else "FAILED",
            "error_count": len(errors),
            "errors": errors,
            "stats": {
                "raw_ticket_rows": len(tickets_df),
                "unique_primary_tickets": unique_primary_count,
                "services_count": len(catalog_df),
                "changes_count": len(changes_df),
                **prop_stats,
            },
        }

        if errors:
            logger.error("Dataset validation FAILED:\n%s", json.dumps(report, indent=2))
            raise ValueError(f"Dataset validation failed with {len(errors)} error(s).")

        logger.info("Dataset validation PASSED:\n%s", json.dumps(report, indent=2))
        self._log_sample_tickets(tickets_df, key_df)
        return report

    # ------------------------------------------------------------------
    # Validation Helpers
    # ------------------------------------------------------------------
    def _check_columns(self, df: pd.DataFrame, expected: List[str], name: str) -> List[str]:
        missing = [c for c in expected if c not in df.columns]
        return [f"{name} missing columns: {missing}"] if missing else []

    def _check_enums(
        self, tickets_df: pd.DataFrame, catalog_df: pd.DataFrame, changes_df: pd.DataFrame
    ) -> List[str]:
        errors: List[str] = []
        checks = [
            (tickets_df, "priority", "tickets.xlsx"),
            (tickets_df, "category", "tickets.xlsx"),
            (tickets_df, "environment", "tickets.xlsx"),
            (tickets_df, "status", "tickets.xlsx"),
            (catalog_df, "tier", "service_catalog"),
            (changes_df, "change_type", "change_log"),
        ]
        for df, col, source in checks:
            invalid = set(df[col]) - self.VALID_ENUMS[col]
            if invalid:
                errors.append(f"{source} has invalid {col} values: {invalid}")
        return errors

    def _check_ids_and_duplicates(
        self,
        tickets_df: pd.DataFrame,
        catalog_df: pd.DataFrame,
        changes_df: pd.DataFrame,
        key_df: pd.DataFrame,
    ) -> List[str]:
        errors: List[str] = []
        if catalog_df["affected_service"].nunique() != len(catalog_df):
            errors.append("Duplicate affected_service found in service_catalog.")
        if changes_df["change_id"].nunique() != len(changes_df):
            errors.append("Duplicate change_id found in change_log.")
        if key_df["ticket_id"].nunique() != len(key_df):
            errors.append("Duplicate ticket_id found in answer_key.csv.")

        unflagged_df = tickets_df[tickets_df["duplicate_of"] == ""]
        unique_ticket_ids = set(unflagged_df["ticket_id"])
        if unique_ticket_ids != set(key_df["ticket_id"]):
            errors.append(
                f"Mismatch between primary ticket_ids ({len(unique_ticket_ids)}) "
                f"and answer_key ({len(key_df)})."
            )
        return errors

    def _check_foreign_keys(
        self, tickets_df: pd.DataFrame, catalog_df: pd.DataFrame, changes_df: pd.DataFrame
    ) -> List[str]:
        errors: List[str] = []
        valid_services = set(catalog_df["affected_service"])
        valid_changes = set(changes_df["change_id"])
        all_ticket_ids = set(tickets_df["ticket_id"])

        bad_change_services = set(changes_df["affected_service"]) - valid_services
        if bad_change_services:
            errors.append(f"change_log references unknown services: {bad_change_services}")

        for _, row in catalog_df.iterrows():
            deps = [
                d.strip()
                for d in str(row["depends_on"]).split(",")
                if d.strip() and d.strip() != "none"
            ]
            unknown_deps = set(deps) - valid_services
            if unknown_deps:
                errors.append(
                    f"service_catalog '{row['affected_service']}' has unknown depends_on: {unknown_deps}"
                )

        rel_changes = {c for c in tickets_df["related_change_id"] if str(c).strip() != ""}
        bad_rel_changes = rel_changes - valid_changes
        if bad_rel_changes:
            errors.append(f"tickets.xlsx references unknown related_change_id: {bad_rel_changes}")

        dup_targets = {d for d in tickets_df["duplicate_of"] if str(d).strip() != ""}
        bad_dup_targets = dup_targets - all_ticket_ids
        if bad_dup_targets:
            errors.append(f"tickets.xlsx references unknown duplicate_of ticket IDs: {bad_dup_targets}")

        # Verify messy service names still normalize cleanly to valid catalog keys
        unmapped_services = set()
        for raw_svc in tickets_df["affected_service"]:
            norm = (
                str(raw_svc).strip().lower()
                .replace("_", "-")
                .replace("paymnts", "payments")
                .replace("servce", "service")
            )
            if norm not in valid_services:
                unmapped_services.add(raw_svc)
        if unmapped_services:
            errors.append(f"Unmappable affected_service values in tickets.xlsx: {unmapped_services}")

        return errors

    def _check_timestamps(self, tickets_df: pd.DataFrame) -> List[str]:
        bad_timestamps = 0
        for _, row in tickets_df.iterrows():
            c_str = str(row["created_at"]).strip()
            r_str = str(row["resolved_at"]).strip()
            if c_str and r_str:
                if pd.to_datetime(r_str) < pd.to_datetime(c_str):
                    bad_timestamps += 1
        return (
            [f"Found {bad_timestamps} tickets where resolved_at < created_at."]
            if bad_timestamps > 0
            else []
        )

    def _check_proportions(self, key_df: pd.DataFrame) -> tuple[List[str], Dict[str, Any]]:
        errors: List[str] = []
        counts = key_df["true_root_cause_id"].value_counts().to_dict()

        for sc in SCENARIOS:
            c = counts.get(sc.scenario_id, 0)
            if not (5 <= c <= 25):
                errors.append(f"Scenario {sc.scenario_id} has {c} tickets (expected 5..25).")
            expected_diag = "yes" if sc.can_be_diagnosed else "no"
            actual_diag = set(
                key_df[key_df["true_root_cause_id"] == sc.scenario_id]["can_be_diagnosed"]
            )
            if actual_diag != {expected_diag}:
                errors.append(
                    f"Scenario {sc.scenario_id} diagnosable flag mismatch: {actual_diag} != {expected_diag}"
                )

        decoy_counts = {k: v for k, v in counts.items() if str(k).startswith("DECOY")}
        if len(decoy_counts) < 2:
            errors.append(f"Expected at least 2 decoy groups, found {len(decoy_counts)}.")

        noise_ratio = counts.get("NOISE", 0) / len(key_df)
        if not (0.12 <= noise_ratio <= 0.18):
            errors.append(f"Noise ratio {noise_ratio:.2%} outside expected ~15% window.")

        stats = {
            "noise_ratio": round(noise_ratio, 4),
            "scenario_counts": {sc.scenario_id: counts.get(sc.scenario_id, 0) for sc in SCENARIOS},
            "decoy_counts": decoy_counts,
        }
        return errors, stats

    def _check_no_leakage(self, tickets_df: pd.DataFrame) -> List[str]:
        errors: List[str] = []
        forbidden_cols = {"true_root_cause_id", "can_be_diagnosed", "root_cause_label"}
        if forbidden_cols & set(tickets_df.columns):
            errors.append("Ground-truth columns leaked into tickets.xlsx!")

        leaked_tokens = tickets_df[
            tickets_df["description"].str.contains(r"\bRC-\d{2}\b|\bDECOY-\d{2}\b", regex=True)
            | tickets_df["short_description"].str.contains(r"\bRC-\d{2}\b|\bDECOY-\d{2}\b", regex=True)
        ]
        if len(leaked_tokens) > 0:
            errors.append(
                f"Found {len(leaked_tokens)} tickets containing leaked scenario/decoy IDs in text."
            )
        return errors

    def _log_sample_tickets(self, tickets_df: pd.DataFrame, key_df: pd.DataFrame) -> None:
        """Log sample tickets across categories for manual realism inspection."""
        merged = tickets_df.merge(
            key_df[["ticket_id", "true_root_cause_id"]], on="ticket_id", how="inner"
        )
        samples = []
        for label in ("RC-01", "RC-06", "DECOY-01", "NOISE"):
            subset = merged[merged["true_root_cause_id"] == label]
            if not subset.empty:
                row = subset.iloc[0]
                samples.append({
                    "ticket_id": row["ticket_id"],
                    "true_group": label,
                    "service": row["affected_service"],
                    "priority": row["priority"],
                    "short_description": row["short_description"],
                    "description": row["description"],
                    "resolution_notes": row["resolution_notes"],
                })
        logger.info("Sample tickets for realism verification:\n%s", json.dumps(samples, indent=2))


if __name__ == "__main__":
    config = load_config()
    validator = DatasetValidator(config)
    validator.run()