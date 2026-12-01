# Database Schema & Data Architecture Design
**Project:** Ticket Intelligence Agent (RAG + RCA)  
**Database Engine:** SQLite (`data/processed/tickets.db`)  
**Scope:** Relational Data Layer, Data Governance Lineage, and Query Optimization

---

## 1. Architectural Overview & Storage Split

In production service-desk intelligence systems, relying on a single storage paradigm creates critical blind spots:
* **Pure Vector Search (ChromaDB)** excels at semantic similarity across unstructured human descriptions, but fails at multi-hop dependency joins, exact time-window comparisons, and analytical aggregations (e.g., counting `P1` incidents per service over a 30-day window).
* **Pure Relational SQL (SQLite)** excels at deterministic joins, foreign-key integrity, and exact counts, but cannot match fuzzy symptom phrasing across varied user reports.

To solve both problems cleanly, the storage layer separates **deterministic relational state (`tickets.db`)** from **semantic embeddings (`chroma_db`)**, with SQLite acting as the single cleaned source of truth that feeds both the RAG pipeline and the RCA agent.

### Ground-Truth Isolation Principle
The evaluation benchmark (`data/eval/answer_key.csv`) is **never ingested into SQLite or ChromaDB**. Keeping ground-truth root-cause labels physically separated from operational tables guarantees zero data leakage into retrieval or agent reasoning.

---

## 2. Entity-Relationship Architecture

The SQLite database contains **five tables** organized across three functional layers:
1. **Normalized Core Tables (`tickets`, `service_catalog`, `change_log`):** Enforce primary/foreign keys and support dynamic multi-hop dependency and time-window queries.
2. **Data-Governance Quarantine (`duplicate_tickets`):** Preserves removed duplicate rows for auditability without inflating metrics.
3. **Denormalized Read Layer (`tickets_enriched`):** Pre-joins ticket records with service metadata and explicit change links to simplify vector indexing and single-ticket lookups.

```text
+-----------------------+          +---------------------------+
|    service_catalog    |          |        change_log         |
|       (13 rows)       |          |         (23 rows)         |
+-----------------------+          +---------------------------+
| PK affected_service   |<----+    | PK change_id              |<---+
|    owner_team         |     |    | FK affected_service ------+----+
|    tier               |     |    |    deployed_at            |    |
|    depends_on         |     |    |    change_type            |    |
|    runbook_link       |     |    |    summary                |    |
+-----------------------+     |    |    rollback_flag          |    |
                              |    +---------------------------+    |
                              |                                     |
                              |    +---------------------------+    |
                              |    |          tickets          |    |
                              |    |        (700 rows)         |    |
                              |    +---------------------------+    |
                              |    | PK ticket_id              |    |
                              +----| FK affected_service       |    |
                                   | FK related_change_id -----+----+
                                   |    created_at, resolved_at|
                                   |    priority, category     |
                                   |    environment, status    |
                                   |    short_description      |
                                   |    description            |
                                   |    resolution_notes       |
                                   |    is_created_at_imputed  |
                                   |    resolution_quality     |
                                   +-------------+-------------+
                                                 |
                       +-------------------------+-------------------------+
                       |                                                   |
                       v                                                   v
         +---------------------------+                       +---------------------------+
         |     tickets_enriched      |                       |     duplicate_tickets     |
         |        (700 rows)         |                       |         (14 rows)         |
         +---------------------------+                       +---------------------------+
         | Denormalized 3-way join:  |                       | Quarantined raw rows:     |
         | tickets + service_catalog |                       | 7 explicit duplicate_of + |
         | + explicit change_log     |                       | 7 unflagged exact dups    |
         +---------------------------+                       +---------------------------+
```

---

## 3. Table-by-Table Schema Specification

### 3.1 `tickets` (700 Rows — Core Operational Store)
Stores deduplicated, normalized primary service-desk tickets spanning the 90-day operational window (`2026-08-01` to `2026-10-30`).

| Column | SQLite Type | Key / Constraint | Description & Cleaning Transformation |
|---|---|---|---|
| `ticket_id` | `TEXT` | **Primary Key** | Unique sequential identifier (`INC-000001` to `INC-000700`). |
| `created_at` | `TEXT` | `NOT NULL` | Standardized ISO-8601 timestamp (`YYYY-MM-DD HH:MM:SS`). Missing values are chronologically interpolated from adjacent sequential tickets. |
| `resolved_at` | `TEXT` | Nullable (`""`) | Standardized ISO-8601 resolution timestamp; left blank for `Open`/`In Progress` tickets or incomplete closures rather than fabricating completion times. |
| `priority` | `TEXT` | Enum | Severity classification (`P1`, `P2`, `P3`, `P4`). |
| `category` | `TEXT` | Enum | Domain classification (`Application`, `Database`, `Network`, `Infrastructure`, `Access`, `Data Pipeline`, `Other`) after deterministic repair of mislabeled records. |
| `affected_service` | `TEXT` | **Foreign Key** | Canonical service name referencing `service_catalog(affected_service)`, normalized from casing, underscore, whitespace, and typo variants. |
| `environment` | `TEXT` | Enum | Deployment target (`prod` or `staging`). |
| `reporter_team` | `TEXT` | `NOT NULL` | Team or regional unit (e.g., `europe-ops`, `checkout-ops`) that raised the ticket. |
| `assignment_group` | `TEXT` | `NOT NULL` | Engineering team assigned to investigate and resolve the ticket. |
| `short_description` | `TEXT` | `NOT NULL` | Concise one-line incident summary normalized to standard ASCII punctuation. |
| `description` | `TEXT` | `NOT NULL` | Detailed symptom description, error messages, region tags, and request trace IDs normalized to ASCII. |
| `resolution_notes` | `TEXT` | Nullable (`""`) | Raw remediation notes preserved verbatim for auditability. |
| `status` | `TEXT` | Enum | Ticket lifecycle state (`Open`, `In Progress`, `Resolved`, `Closed`). |
| `related_change_id` | `TEXT` | **Foreign Key** (Optional) | Explicit reference to `change_log(change_id)` when linked by an operator; empty when unlinked. |
| `duplicate_of` | `TEXT` | Nullable (`""`) | Empty for all 700 primary rows (flagged duplicates are moved to `duplicate_tickets`). |
| `is_created_at_imputed` | `INTEGER` | Lineage Flag (`0`/`1`) | `1` if `created_at` was missing in raw data and imputed via midpoint interpolation; `0` otherwise. |
| `resolution_quality` | `TEXT` | Lineage Flag | Quality classification of `resolution_notes`: `valid`, `stub` (one-word notes like `"fixed"` or `"done"`), or `empty`. |

---

### 3.2 `service_catalog` (13 Rows — System Topology & Ownership)
Models the microservice architecture, business criticality, and directed dependency graph extracted from `changes_and_assets.xlsx`.

| Column | SQLite Type | Key / Constraint | Description |
|---|---|---|---|
| `affected_service` | `TEXT` | **Primary Key** | Canonical microservice name serving as the join key across `tickets` and `change_log`. |
| `owner_team` | `TEXT` | `NOT NULL` | Owning engineering squad (e.g., `dba-team`, `payments-core`, `commerce-core`). |
| `tier` | `TEXT` | Enum | Service criticality level (`Tier 1`, `Tier 2`, `Tier 3`). |
| `depends_on` | `TEXT` | `NOT NULL` | Comma-separated list of upstream dependencies (e.g., `checkout-web` depends on `api-gateway, payments-api, cart-service`), or `none` for leaf data stores. |
| `runbook_link` | `TEXT` | `NOT NULL` | Operational runbook URL cited by the RCA agent in remediation recommendations. |

---

### 3.3 `change_log` (23 Rows — Deployment & Infrastructure Events)
Records all production and staging deployments, configuration updates, certificate renewals, patches, and migrations across the 90-day window.

| Column | SQLite Type | Key / Constraint | Description |
|---|---|---|---|
| `change_id` | `TEXT` | **Primary Key** | Unique change identifier (`CHG-0001` to `CHG-0023`). |
| `deployed_at` | `TEXT` | `NOT NULL` | Standardized ISO-8601 execution timestamp (`YYYY-MM-DD HH:MM:SS`). |
| `affected_service` | `TEXT` | **Foreign Key** | Canonical service name referencing `service_catalog(affected_service)`. |
| `change_type` | `TEXT` | Enum | Change classification (`Deployment`, `Config change`, `Certificate renewal`, `Patch`, `Migration`). |
| `summary` | `TEXT` | `NOT NULL` | Technical summary of what changed—inspected by the RCA agent to verify causal mechanism alignment. |
| `rollback_flag` | `INTEGER` | Boolean (`0`/`1`) | `1` if the change was rolled back during mitigation; `0` otherwise. |

---

### 3.4 `duplicate_tickets` (14 Rows — Data-Quality Quarantine)
Archives duplicate rows excluded from `tickets` during Task 2 ingestion (7 explicitly linked via `duplicate_of` and 7 unflagged exact duplicates).

| Column Group | SQLite Type | Description |
|---|---|---|
| *(All 15 raw `tickets.xlsx` columns)* | `TEXT` | Exact snapshot of the quarantined record prior to removal from the primary table. |
| `quarantine_reason` | `TEXT` | Audit reason classifying why the row was quarantined (`explicit_duplicate_of` or `unflagged_exact_duplicate`). |

---

### 3.5 `tickets_enriched` (700 Rows — Pre-Joined Read Layer)
A denormalized table created by left-joining `tickets` with `service_catalog` (on `affected_service`) and `change_log` (on `related_change_id`).

| Column Group | Source Table | Purpose |
|---|---|---|
| All 17 columns from `tickets` | `tickets` | Cleaned incident fields and data-quality lineage flags. |
| `owner_team`, `tier`, `depends_on`, `runbook_link` | `service_catalog` | Attaches service ownership, tier, upstream graph, and runbook links directly to each ticket. |
| `related_change_deployed_at`, `related_change_service`, `related_change_type`, `related_change_summary`, `related_change_rollback_flag` | `change_log` | Populated when an explicit `related_change_id` exists; empty string otherwise. |

---

## 4. Indexing Strategy

Five indexes are created on `tickets.db` to optimize the exact read patterns required by the RAG pipeline and RCA agent tools:

| Index Name | Target Table & Column(s) | Query Pattern Accelerated |
|---|---|---|
| `idx_tickets_id` | `tickets(ticket_id)` (`UNIQUE`) | Instant $O(1)$ lookup for `get_ticket_details` and RAG citation hydration. |
| `idx_tickets_service` | `tickets(affected_service)` | Fast filtering by service for metadata-scoped counts and cluster analysis. |
| `idx_tickets_created` | `tickets(created_at)` | Accelerates date-range queries (e.g., *"last 30 days"*) and `get_ticket_timeline` hourly bucketing. |
| `idx_changes_service` | `change_log(affected_service)` | Speeds up RCA lookups across a target service and its upstream `depends_on` services. |
| `idx_changes_deployed` | `change_log(deployed_at)` | Optimizes temporal lookback windows (`deployed_at <= ticket.created_at`) during causal correlation. |

---

## 5. Key Design Decisions & Architectural Trade-Offs

1. **Quarantine Table vs. Hard Deletion (`duplicate_tickets`):**
   * *Decision:* Move duplicate rows to `duplicate_tickets` rather than deleting them in memory.
   * *Trade-off:* Slightly larger database file size in exchange for full audit traceability and accurate downstream counts (`700` primary rows instead of `714`).
2. **Non-Destructive Data-Quality Lineage Flags (`is_created_at_imputed`, `resolution_quality`):**
   * *Decision:* Preserve original text and imputed fields alongside explicit quality flags instead of overwriting or dropping imperfect records.
   * *Trade-off:* Adds two metadata columns per ticket, enabling the Task 3 vector indexer to exclude `"stub"` resolution notes (`"done"`, `"fixed"`) from semantic embeddings while retaining raw audit history in SQLite.
3. **Normalized Core Tables + Denormalized `tickets_enriched`:**
   * *Decision:* Maintain normalized base tables (`tickets`, `service_catalog`, `change_log`) alongside a pre-joined `tickets_enriched` table.
   * *Trade-off:* Minimal storage duplication (700 rows) eliminates repetitive 3-way SQL joins during vector indexing and single-ticket lookups while keeping dependency and change-log queries clean.
4. **Query-Driven Change Correlation vs. Static Time Joins:**
   * *Decision:* Only join `change_log` into `tickets_enriched` on explicit `related_change_id` links (~40% of change-driven tickets), leaving time-window and upstream dependency correlation to the RCA agent's SQL tools.
   * *Trade-off:* Prevents static ingestion heuristics from falsely attaching decoy changes (`DECOY-01`, `DECOY-02`) to tickets or missing multi-hop upstream deployments (`RC-06`).

---

## 6. How Downstream Components Consume This Schema

* **RAG Pipeline (Task 3):**
  * Reads `tickets_enriched` to build whole-ticket semantic documents (`1 clean ticket = 1 vector chunk`) in ChromaDB, mapping `affected_service`, `category`, `priority`, `environment`, `status`, and numeric `created_ts` into filterable metadata.
  * Routes analytical/aggregation queries (counts, trends, top services) directly to parameterized SQL queries against `tickets` and `tickets_enriched`.
* **RCA Agent (Task 5):**
  * Executes deterministic tool calls against `tickets.db`: `get_ticket_details` (`tickets_enriched`), `get_service_dependencies` (`service_catalog`), `query_change_log` (`change_log`), and `get_ticket_timeline` (`tickets`).