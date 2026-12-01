# Ticket Intelligence Agent (RAG + RCA)

**Current Milestone:** Data Generation, Validation, Relational Schema & Config-Driven ETL Pipeline (Tasks 1 & 2)

An enterprise-grade service-desk intelligence system designed to ingest messy operational ticket and infrastructure change data into a clean, relational source of truth (`SQLite` / `PostgreSQL`), enabling hybrid Retrieval-Augmented Generation (RAG) and automated Root Cause Analysis (RCA).

---

## 1. Repository & Interim Documentation Map

All architecture decisions, database specifications, and development logs are organized in `docs/` for team alignment:

| Document / Path | Description |
| :--- | :--- |
| **`docs/database_schema_design.md`** | Entity-Relationship diagram, 5-table relational schema (`tickets`, `service_catalog`, `change_log`, `duplicate_tickets`, `tickets_enriched`), indexing strategy, and ground-truth isolation rules. |
| **`docs/etl_pipeline_notes.md`** | Architectural trade-offs ("Why This Over That"), SQLAlchemy Core rationale, 6-stage data hygiene walkthrough, and Q&A defense notes. |
| **`docs/prompt_log.md`** | Iterative, constraint-driven prompting workflow used to design and build the codebase and documentation. |
| **`data/processed/data_quality_log.md`** | *(Generated on ETL run)* Automated audit report logging exact row counts, sample ticket IDs, and remediation actions for every data-quality issue detected. |

---

## 2. Project Structure (Current Development)

```text
ticket-intelligence-agent/
├── config.yaml                     # Runtime config (DB URL, file paths, Excel sheet names, cleaning rules)
├── .env.example                    # Environment overrides (DATABASE_URL for production PostgreSQL/MySQL)
├── requirements.txt                # Python dependencies
├── data/
│   ├── raw/                        # Raw Excel workbooks (tickets.xlsx, changes_and_assets.xlsx)
│   ├── eval/                       # Isolated evaluation benchmark (answer_key.csv — never ingested into DB)
│   └── processed/                  # Generated SQLite DB (tickets.db) & data_quality_log.md
├── docs/
│   ├── database_schema_design.md   # Relational schema blueprint
│   ├── etl_pipeline_notes.md       # ETL design decisions & walkthrough
│   └── prompt_log.md               # Development prompt log
└── src/
    ├── core/
    │   ├── config.py               # Typed YAML + .env configuration loader
    │   └── logger.py               # Centralized structured logging
    ├── data/
    │   ├── scenarios.py            # 13-service catalog, dependency graph, and 10 RCA scenarios
    │   ├── generator.py            # Deterministic synthetic dataset generator (seed=42)
    │   └── validator.py            # 6-gate dataset quality & leakage validator
    └── ingestion/
        ├── schema.py               # Dialect-neutral SQLAlchemy Core DDL & DatabaseManager
        └── pipeline.py             # Config-driven ETL pipeline (Extract -> Clean -> Enrich -> Load)
```

---

## 3. Prerequisites & Environment Setup

### Step 1: Clone & Create Virtual Environment
Ensure **Python 3.11+** (tested on Python 3.12) is installed:

```bash
git clone <your-repo-url>
cd ticket-intelligence-agent

python3.12 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment (Optional for Local Dev)
By default, `config.yaml` uses local SQLite (`sqlite:///data/processed/tickets.db`). To override with a production database (e.g., PostgreSQL) without changing any code:

```bash
cp .env.example .env
# Edit .env and set:
# DATABASE_URL=postgresql+psycopg2://user:password@host:5432/ticket_intelligence
```

---

## 4. Step-by-Step Execution Guide

### Step 1: Generate Raw Excel Datasets *(Skip if `data/raw/*.xlsx` is already present)*
Generates `data/raw/tickets.xlsx` (714 rows including planted data-quality edge cases), `data/raw/changes_and_assets.xlsx` (`service_catalog` + `change_log`), and the isolated `data/eval/answer_key.csv`:

```bash
python3.12 -m src.data.generator
```

### Step 2: Run Automated Dataset Validation (6 Quality Gates)
Verifies schema/enum integrity, primary & foreign keys, chronological ordering, scenario proportions, and zero ground-truth leakage before ingestion:

```bash
python3.12 -m src.data.validator
```

### Step 3: Initialize Relational Database Schema
Creates all 5 tables (`service_catalog`, `change_log`, `tickets`, `duplicate_tickets`, `tickets_enriched`), foreign-key constraints (`PRAGMA foreign_keys=ON` in SQLite), and query indexes:

```bash
python3.12 -m src.ingestion.schema
```

### Step 4: Execute the Task 2 ETL Ingestion Pipeline
Extracts configured Excel sheets, runs 3-tier service entity resolution, quarantines duplicate rows, imputes missing creation timestamps with lineage flags, tags stub resolution notes, loads all tables atomically, and writes `data/processed/data_quality_log.md`:

```bash
python3.12 -m src.ingestion.pipeline
```

---

## 5. Verifying the Output

After running Step 4, inspect the generated artifacts:

1. **Data-Quality Audit Log:** Open `data/processed/data_quality_log.md` to review exact transformation counts and sample ticket IDs.
2. **Database Row Counts (Quick SQLite Check):**
   ```bash
   python3.12 -c "
   import sqlite3
   conn = sqlite3.connect('data/processed/tickets.db')
   for t in ['service_catalog', 'change_log', 'tickets', 'duplicate_tickets', 'tickets_enriched']:
       print(f'{t:20s}: {conn.execute(f\"SELECT COUNT(*) FROM {t}\").fetchone()[0]} rows')
   "
   ```
   Expected output:
   * `service_catalog`: `13 rows`
   * `change_log`: `23 rows`
   * `tickets`: `700 rows`
   * `duplicate_tickets`: `14 rows`
   * `tickets_enriched`: `700 rows`

---

## 6. Upcoming Roadmap (Next Milestones)

* **Task 3 — Hybrid RAG Pipeline:** Whole-ticket semantic indexing into ChromaDB (`1 clean ticket = 1 chunk`, excluding `"stub"`/`"empty"` resolution notes) + deterministic SQL query routing for analytical aggregations.
* **Task 4 — RAG Evaluation:** Precision@K, Recall@K, MRR, and latency benchmarking across semantic, metadata-filtered, and aggregation queries.
* **Task 5 — Multi-Step RCA Agent:** Tool-calling agent (`get_ticket_details`, `get_service_dependencies`, `query_change_log`, `get_ticket_timeline`) with temporal correlation and upstream dependency traversal.