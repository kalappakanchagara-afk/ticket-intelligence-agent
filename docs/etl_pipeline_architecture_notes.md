# Task 2 ETL Pipeline & Architecture Notes

**Project:** Ticket Intelligence Agent (RAG + RCA)  
**Module:** `src/ingestion/pipeline.py` & `src/ingestion/schema.py`  
**Target Storage:** Relational Database (`data/processed/tickets.db` in dev; PostgreSQL/MySQL via `DATABASE_URL` in prod)

---

## 1. Architectural Decisions & Trade-Offs ("Why This Over That")

| Design Choice | Alternative Considered | Architectural Justification |
| :--- | :--- | :--- |
| **Dual Storage: SQLite + ChromaDB** | Vector-only storage (dumping all Excel rows into Chroma) | Vector databases measure semantic similarity, not exact counts or causal timelines. SQL handles aggregations (`COUNT`, `GROUP BY`), foreign keys, and deployment lookbacks deterministically; Chroma handles unstructured symptom search. |
| **Contract-First DDL (`schema.py`)** | `pandas.to_sql()` auto-inference | `pandas.to_sql()` guesses loose column types and skips primary/foreign keys. Explicit SQLAlchemy Core DDL enforces `PRIMARY KEY`, `FOREIGN KEY`, `NOT NULL`, and indexes before any data is inserted. |
| **Dialect-Neutral SQLAlchemy Core** | Raw `sqlite3` SQL scripts | Decouples schema and ETL logic from the database engine. Switching from local SQLite (`config.yaml`) to production PostgreSQL (`DATABASE_URL` in `.env`) requires zero code changes. |
| **Quarantine Table (`duplicate_tickets`)** | Hard-deleting duplicate rows | Deleting duplicates destroys audit lineage. Moving the 14 duplicate rows to `duplicate_tickets` keeps primary analytics accurate (700 unique tickets) while preserving full auditability. |
| **Non-Destructive Quality Flags** | Overwriting stub notes or guessing blank end times | Preserves raw engineer notes (`"fixed"`) for compliance while tagging `resolution_quality = "stub"` so Task 3 excludes filler words from embeddings. Leaving missing `resolved_at` as SQL `NULL` prevents fabricating Mean Time to Resolution (MTTR) metrics. |
| **Normalized Base + `tickets_enriched`** | Single flat table or runtime 3-way joins everywhere | Keeps `tickets`, `service_catalog`, and `change_log` normalized to prevent update anomalies and support multi-hop dependency queries, while `tickets_enriched` gives the RAG indexer a single-table read. |
| **Query-Driven `change_log` Correlation** | Pre-joining all changes to tickets by timestamp window | Only ~40% of change-caused tickets carry an explicit `related_change_id`. For unlinked and cascading upstream faults, the RCA agent dynamically traverses `depends_on` and queries `change_log` by time window—preventing static join bias. |

---

## 2. Database Schema Blueprint (`data/processed/tickets.db`)

Ground-truth labels (`data/eval/answer_key.csv`) are strictly excluded from the database so neither the RAG pipeline nor the RCA agent can ever access evaluation answers.

1. **`service_catalog` (13 rows — Master Reference):** Stores `affected_service` (PK), `owner_team`, `tier`, `depends_on` (upstream dependency graph), and `runbook_link`.
2. **`change_log` (23 rows — Deployment Timeline):** Stores `change_id` (PK), `deployed_at`, `affected_service` (FK), `change_type`, `summary`, and `rollback_flag` (`0`/`1`).
3. **`tickets` (700 rows — Cleaned Core Store):** Stores deduplicated primary tickets with normalized `affected_service` (FK), optional `related_change_id` (FK), standardized ISO timestamps, `is_created_at_imputed`, and `resolution_quality` (`valid`, `stub`, `empty`).
4. **`duplicate_tickets` (14 rows — Governance Quarantine):** Archives the 7 explicit `duplicate_of` rows and 7 unflagged exact duplicate rows alongside `quarantine_reason`.
5. **`tickets_enriched` (700 rows — Pre-Joined Read Layer):** Left-joins `tickets` with `service_catalog` (on `affected_service`) and `change_log` (on `related_change_id`) for fast vector indexing and single-ticket lookups.

---

## 3. Codebase & Configuration Map

| File | Responsibility | Configurable vs. Structural Contract |
| :--- | :--- | :--- |
| **`config.yaml` & `.env`** | Runtime environment configuration | Database URL/pool settings, file paths, Excel tab names (`sheets`), service alias crosswalks (`service_typo_map`), and `stub_resolutions`. |
| **`src/core/config.py`** | Typed configuration loader (`@dataclass(frozen=True)`) | Parses YAML into `DatabaseConfig`, `SheetsConfig`, and `CleaningConfig`; prioritizes `DATABASE_URL` env var over YAML defaults. |
| **`src/ingestion/schema.py`** | Dialect-neutral DDL & `DatabaseManager` | Defines the 5 SQLAlchemy `Table` objects, foreign keys, and 5 query indexes; executes `PRAGMA foreign_keys=ON` on every SQLite connection. |
| **`src/ingestion/pipeline.py`** | `TicketIngestionPipeline` (ETL engine) | Extracts configured Excel tabs, runs reference-first cleaning and 6-stage ticket hygiene, performs atomic SQL inserts, and writes `data_quality_log.md`. |

---

## 4. Step-by-Step ETL Execution Flow (`pipeline.py`)

### Stage 1: Extract (`run`)
* Reads `tickets`, `service_catalog`, and `change_log` using sheet names from `cfg.sheets` (`pd.read_excel(...).fillna("")`) so blank cells load as empty strings rather than `NaN` floats.

### Stage 2: Reference-First Cleaning (`_clean_catalog`, `_clean_changes`)
* Cleans `service_catalog` first to build `valid_services` (the set of 13 canonical service keys).
* Cleans `change_log` against `valid_services`, standardizes `deployed_at` to `YYYY-MM-DD HH:MM:SS`, and normalizes `rollback_flag` to integer `0`/`1`.

### Stage 3: Six-Stage Non-Destructive Ticket Cleaning (`_clean_tickets`)
1. **Unicode Punctuation Normalization (`_normalize_unicode`):** Applies NFKC and replaces non-breaking hyphens (`\u2011`) and curly quotes with standard ASCII so SQL `LIKE` and keyword filters never miss matches.
2. **Two-Pass Deduplication & Quarantine:** Splits out explicit duplicates (`duplicate_of != ""`) and unflagged exact duplicates (matching `ticket_id`, `created_at`, `short_description`, `description`), routing all 14 rows into `duplicate_tickets` with an explicit `quarantine_reason`.
3. **3-Tier MDM Service Resolution (`_resolve_service_name`):**
   * *Tier 1 (Syntactic):* Trims whitespace, lowercases, and converts underscores/spaces to hyphens (`"  PAYMENTS_API  "` → `"payments-api"`).
   * *Tier 2 (Config Crosswalk):* Maps known aliases from `cfg.cleaning.service_typo_map` (`"paymnts-api"` → `"payments-api"`).
   * *Tier 3 (Fuzzy Fallback):* Uses `difflib.get_close_matches(..., cutoff=0.85)` against `valid_services` to catch unseen typos dynamically; raises `ValueError` (fail-fast) if an unknown service cannot be matched safely.
4. **Selective Timestamp Imputation:** Sorts primary tickets by sequential `ticket_id`. Missing `created_at` values are interpolated as the midpoint between adjacent tickets and flagged with `is_created_at_imputed = 1`. Missing `resolved_at` values on `Resolved`/`Closed` tickets remain blank (`NULL`) to protect MTTR accuracy.
5. **Domain Category Repair (`_infer_expected_category`):** Reclassifies clear domain mismatches (e.g., `orders-db` connection pool timeouts mislabeled as `Network` → `Database`) using deterministic symptom rules.
6. **Resolution Quality Tagging:** Classifies `resolution_notes` into `empty` (blank), `stub` (single-word or configured filler like `"done"`, `"fixed"`, `"restarted"`), or `valid` (actionable multi-word explanation) without altering the raw text.

### Stage 4: Enrichment & Atomic SQL Load (`_build_enriched_view`, `_load_database`)
* **Left Joins:** Merges `tickets_clean` with `service_catalog` (`affected_service`) and `change_log` (`related_change_id`) to build `tickets_enriched`.
* **`NULL` Conversion (`_df_to_records`):** Converts empty strings `""` in optional columns (`resolved_at`, `resolution_notes`, `related_change_id`, `duplicate_of`) into Python `None` so SQLite (`PRAGMA foreign_keys=ON`) and PostgreSQL store true SQL `NULL`s and pass foreign-key checks.
* **Single Transaction (`engine.begin()`):** Deletes existing rows in child-to-parent order (`tickets_enriched` → `duplicate_tickets` → `tickets` → `change_log` → `service_catalog`) for idempotent re-runs, then inserts fresh rows in parent-to-child order. Any constraint violation triggers an automatic full rollback.

### Stage 5: Audit Reporting (`_write_dq_log`)
* Writes `data/processed/data_quality_log.md` documenting exact affected row counts, sample ticket IDs, remediation actions, and referential integrity verification.

---

## 5. Stakeholder & Team Q&A Defense Cheat Sheet

* **"Why aren't table and column names in `config.yaml`?"**  
  Runtime settings (database URLs, credentials, file paths, Excel sheet names, service aliases, stub word lists) are completely externalized in `config.yaml` and `.env`. Table and column names live in `schema.py` because they define the application's relational data contract enforced by SQLAlchemy.
* **"How do we switch from SQLite to production PostgreSQL?"**  
  Set `DATABASE_URL=postgresql+psycopg2://...` in `.env` (or update `database.url` in `config.yaml`) and run `schema.py` followed by `pipeline.py`. SQLAlchemy Core translates the DDL, connection pooling, and transactions automatically with zero code modifications.
* **"Why impute `created_at` when missing, but leave `resolved_at` as `NULL`?"**  
  Sequential ticket IDs (`INC-000001`–`INC-000700`) preserve strict chronological order, so midpoint interpolation keeps time-window clustering accurate while `is_created_at_imputed = 1` flags the estimate. Resolution times vary widely by severity, so guessing `resolved_at` would corrupt SLA and MTTR metrics.
* **"Why keep `"stub"` resolution notes instead of deleting them?"**  
  Compliance and audit logs require preserving what the engineer originally entered. Tagging `resolution_quality = "stub"` lets the SQL layer retain full history while instructing Task 3's vector indexer to omit low-signal words from embeddings and warning Task 5's RCA agent not to treat `"fixed"` as a verified root-cause fix.
* **"Why run ETL into SQLite before indexing into ChromaDB?"**  
  SQLite acts as a deterministic, auditable checkpoint. Decoupling cleaning from embedding ensures Chroma indexes deduplicated, typo-free, service-enriched records—and lets us iterate on chunking or embedding models in Task 3 without re-parsing raw Excel files.