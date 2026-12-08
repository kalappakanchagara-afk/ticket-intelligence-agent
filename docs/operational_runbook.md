# Operational Runbook — Ticket Intelligence & SRE RCA Agent

This runbook provides step-by-step commands to set up the environment, generate and validate the synthetic dataset, run the ETL ingestion pipeline, build the hybrid vector index, and execute both the Hybrid RAG CLI and the LangGraph SRE RCA Agent.

---

## 1. Environment Setup & Configuration

### 1.1 Install Dependencies
Ensure Python 3.12+ is active and install project requirements:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1.2 Configure API Keys
Create a `.env` file in the repository root with your LLM provider key (Groq is configured by default in `config.yaml`):

```bash
cp .env.example .env
# Edit .env and set:
# GROQ_API_KEY=your_groq_api_key_here
```

### 1.3 Key Settings (`config.yaml`)
- **Dataset:** `seed: 42`, `num_tickets: 700`
- **Database:** `sqlite:///data/processed/tickets.db` (override via `DATABASE_URL` in production)
- **Embeddings:** `BAAI/bge-small-en-v1.5` (`device: "cpu"`)
- **Vector Store:** ChromaDB (`data/processed/vectorstore`, collection `service_tickets`)
- **LLM:** `groq` provider (`openai/gpt-oss-20b` or `openai/gpt-oss-120b`, `temperature: 0.0`)

---

## 2. Stage 1 — Synthetic Dataset Generation & Validation

### 2.1 Generate Raw Dataset (`generator.py`)
Generates `data/raw/tickets.xlsx` (700 primary rows + 14 injected duplicates = 714 rows), `data/raw/changes_and_assets.xlsx` (`service_catalog` + `change_log`), and `data/eval/answer_key.csv`:

```bash
python3.12 -m src.data.generator
```

### 2.2 Validate Raw Files & Zero Leakage (`validator.py`)
Audits schemas, enums, foreign keys, timestamp ordering, scenario proportions, and verifies zero ground-truth leakage into `tickets.xlsx`:

```bash
python3.12 -m src.data.validator
```

---

## 3. Stage 2 — ETL Ingestion & Relational Schema

### 3.1 Initialize Database Schema (`schema.py`, Optional Standalone Reset)
Creates the 5 SQLAlchemy tables (`service_catalog`, `change_log`, `tickets`, `duplicate_tickets`, `tickets_enriched`) with foreign-key enforcement:

```bash
python3.12 -m src.ingestion.schema
```

### 3.2 Run Config-Driven ETL Pipeline (`pipeline.py`)
Extracts Excel sheets, normalizes Unicode, quarantines 14 duplicates, resolves malformed service names (`paymnts-api`, `cart-servce`), interpolates missing timestamps, flags stub resolutions (`done`, `fixed`), loads SQLite atomically, and writes `data/processed/data_quality_log.md`:

```bash
python3.12 -m src.ingestion.pipeline
```

---

## 4. Stage 3 — Vector Indexing & Hybrid RAG Q&A

### 4.1 Build ChromaDB Vector Index (`indexer.py`)
Reads `tickets_enriched`, filters out low-signal stub resolutions, and embeds ticket documents with `BAAI/bge-small-en-v1.5` using SHA-256 `content_hash` incremental upserts:

```bash
# Incremental upsert (skips unchanged records)
python3.12 -m src.rag.indexer

# Full drop and rebuild
python3.12 -m src.rag.indexer --rebuild
```

### 4.2 Test Direct Hybrid Retriever (`retriever.py`)
Runs metadata-filtered dense + Okapi BM25 RRF retrieval directly on CPU without calling an LLM:

```bash
# Hybrid search for upstream patch cascade
python3.12 -m src.rag.retriever --query "CHG-0004 upstream orders-db" --strategy hybrid --top-k 5

# Service-scoped search restricted to tickets with verified fixes
python3.12 -m src.rag.retriever --query "x509 certificate expired" --service payments-api --valid-only --strategy hybrid_rerank
```

### 4.3 Run Self-Querying RAG Assistant (`cli.py`)
Translates natural-language questions into a structured `QueryFilterPlan`, retrieves matching tickets, and synthesizes grounded answers with `[INC-XXXXXX]` citations:

```bash
# Upstream change cascade query (auto-clears service filter for downstream discovery)
python3.12 -m src.rag.cli -q "What caused the downstream cascading failures after CHG-0004, and how was it fixed?"

# Service & remediation query
python3.12 -m src.rag.cli -q "How were TLS certificate expiration errors on payments-api resolved?" --valid-only

# Specific ticket lookup with JSON output
python3.12 -m src.rag.cli -q "Summarize incident INC-000353 and its resolution" --json

# Relative timeframe query (anchored to dataset latest timestamp)
python3.12 -m src.rag.cli -q "Show critical P1 database incidents from the last 30 days"
```

---

## 5. Stage 4 — Bounded LangGraph SRE RCA Agent

### 5.1 Smoke-Test Diagnostic Tools (`tools.py`)
Verifies deterministic SQLite + Hybrid RAG tool execution (`get_ticket_details`, `get_service_dependencies`, `query_change_log`) on a specific incident:

```bash
python3.12 -m src.agent.tools --ticket INC-000353
```

### 5.2 Run Single-Shot RCA Investigations (`rca_agent.py`)
Executes the 4-node LangGraph workflow (`max_tool_calls=6`) and writes full JSON audit traces to `logs/rca_runs/<TICKET_ID>.json`:

```bash
# 1. Diagnosable Upstream Cascade (RC-06: inventory-api -> upstream orders-db patch CHG-0004)
python3.12 -m src.agent.rca_agent --ticket INC-000353

# 2. Diagnosable Bad Deployment (RC-01: cart-service v2.14.0 regression CHG-0001)
python3.12 -m src.agent.rca_agent --ticket INC-000051

# 3. Diagnosable Infrastructure Failure without Change Log (RC-03: orders-db connection pool exhaustion)
python3.12 -m src.agent.rca_agent --ticket INC-000120

# 4. Out-of-Scope Intermittent Latency -> Must Escalate (RC-09: checkout-web random 90s slowdown)
python3.12 -m src.agent.rca_agent --ticket INC-000043

# 5. Free-Text Symptom Query (no ticket ID provided; starts with search_similar_tickets)
python3.12 -m src.agent.rca_agent -q "Europe regional users seeing NXDOMAIN and routing resets on api-gateway after migration" --json
```

### 5.3 Launch Interactive SRE RCA CLI (`cli_2.py`)
Starts the interactive REPL for live walkthroughs and step-by-step trace inspection:

```bash
python3.12 -m src.agent.cli
```

#### Tested Interactive REPL Prompts & Commands
Once inside `rca-agent>`, run the following tested inputs and built-in commands:

```text
rca-agent> INC-000353
rca-agent> /trace
rca-agent> INC-000043
rca-agent> /trace
rca-agent> Users getting 403 Forbidden on auth-service after RBAC policy update
rca-agent> /budget 8
rca-agent> /json
rca-agent> /exit
```

---

## 6. End-to-End Quick-Start Sequence (Clean Run)

To rebuild the entire pipeline from scratch and run a verification diagnosis in sequence:

```bash
python3.12 -m src.data.generator && \
python3.12 -m src.data.validator && \
python3.12 -m src.ingestion.pipeline && \
python3.12 -m src.rag.indexer --rebuild && \
python3.12 -m src.agent.rca_agent --ticket INC-000353
```