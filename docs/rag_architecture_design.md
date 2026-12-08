# Task 3: RAG Architecture Design, CLI Pipeline & Benchmark Decisions

## 1. Overview & Design Principles

The Retrieval-Augmented Generation (RAG) layer in **Ticket Intelligence Agent** bridges structured relational incident records (`SQLite: tickets_enriched`) with semantic and lexical similarity search (`ChromaDB`). This architecture enforces five core engineering principles:

1. **Local-First & Zero-Infrastructure Portability:** Runs completely offline inside Python 3.12 using embedded ChromaDB storage and open-weight Hugging Face models (`BAAI/bge-small-en-v1.5`), eliminating external vector-DB daemons and per-token embedding costs.
2. **Configuration-Driven Strategy Selection:** Model identifiers, vector store paths, retrieval strategies (`dense`, `hybrid`, `hybrid_rerank`), and `top_k` thresholds are externalized in `config.yaml` (`src/core/config.py`) so retrieval pipelines can be benchmarked and switched without code changes.
3. **Quality-Gated Indexing:** Low-signal ticket closures (`"fixed"`, `"done"`, `"ok"`) flagged during Task 2 ETL (`resolution_quality = "stub"` or `"empty"`) are masked out of embedded resolution text so noise never pollutes similarity rankings.
4. **Authoritative SQL Hydration:** ChromaDB stores only compact vectors, serialized text, and a lean 7-field filterable metadata payload. Final search results are always hydrated from SQLite `tickets_enriched` so downstream synthesis and RCA agents inspect authoritative relational records.
5. **Schema-Driven Natural-Language Filtering (Zero Hardcoded Regex):** The terminal CLI (`src/rag/cli.py`) uses Pydantic-validated LLM Structured Outputs (`QueryFilterPlan`) anchored to live SQLite catalog values rather than brittle regex rules.

---

## 2. End-to-End Architecture & Data Flow

```text
====================================================================================================
                          PART A: OFFLINE INDEXING PIPELINE (src/rag/indexer.py)
====================================================================================================

+-----------------------------------+      +------------------------------------+
| SQLite: tickets_enriched          |      | Quality-Gated Document Serializer  |
| (data/processed/tickets.db)       | ---> | • 1 ticket row = 1 semantic doc    |
| • 700 cleaned incident records    |      | • Embeds valid fixes only          |
| • Enriched with catalog & changes |      | • Masks stub/empty notes           |
+-----------------------------------+      +-----------------+------------------+
                                                             |
                                                             v
+-----------------------------------+      +------------------------------------+
| ChromaDB Persistent Vector Store  |      | Incremental Change Detector &      |
| (data/processed/vectorstore)      | <--- | Bi-Encoder Embedding               |
| • Collection: service_tickets     |      | • SHA-256 content_hash check       |
| • Metric: Cosine (L2-normalized)  |      | • BAAI/bge-small-en-v1.5 (384-dim) |
| • ID: ticket_id                   |      | • Skips unchanged rows on re-run   |
| • Metadata: Lean 7-field payload  |      +------------------------------------+
+-----------------+-----------------+
                  |
                  |  (Persisted HNSW Index + Metadata on Disk)
                  v
====================================================================================================
                  PART B: ONLINE HYBRID RETRIEVAL PIPELINE (src/rag/retriever.py)
====================================================================================================

+-----------------------------------+      +------------------------------------+
| Structured Search Plan            |      | Stage 1: Metadata Pre-Filtering    |
| • semantic_query                  | ---> | • ChromaDB native 'where' clause   |
| • Filters: services, priority,    |      | • Filters by service ($eq/$in),    |
|   category, resolution_quality,   |      |   priority, quality, change_id,    |
|   min_timestamp, related_change   |      |   and timestamp window ($gte/$lte) |
+-----------------------------------+      +-----------------+------------------+
                                                             |
                                                             v
                                           +------------------------------------+
                                           | Stage 2: Hybrid Candidate Pool     |
                                           | (Shortlist: max(top_k * 3, 15))    |
                                           |  +------------------------------+  |
                                           |  | Dense Vector Search (0.7)    |  |
                                           |  | • BAAI/bge-small-en-v1.5     |  |
                                           |  +--------------+---------------+  |
                                           |                 |                  |
                                           |  +--------------v---------------+  |
                                           |  | Okapi BM25 Lexical (0.3)     |  |
                                           |  | • IT regex: [a-z0-9_-]+      |  |
                                           |  +--------------+---------------+  |
                                           |                 |                  |
                                           |  +--------------v---------------+  |
                                           |  | Weighted RRF Fusion (k=60)   |  |
                                           |  | • Default Strategy: hybrid   |  |
                                           |  +--------------+---------------+  |
                                           +-----------------|------------------+
                                                             |
                                                             v
+-----------------------------------+      +------------------------------------+
| Stage 4: SQLite Hydration         |      | Stage 3: Top-K Selection &         |
| • SELECT * FROM tickets_enriched  | <--- | Optional Cross-Encoder Rerank      |
|   WHERE ticket_id IN (top_k_ids)  |      | • Slices top_k=5 (default: hybrid) |
| • Attaches dense, bm25, RRF score |      | • Optional MiniLM rerank if enabled|
+-----------------+-----------------+      +------------------------------------+
                  |
                  v
====================================================================================================
                  PART C: NATURAL-LANGUAGE CLI & SYNTHESIS (src/rag/cli.py)
====================================================================================================

+-----------------------------------+      +------------------------------------+
| User Natural-Language Question    |      | Step 1: LLM Self-Querying          |
| e.g. "P1 tickets on orders-db     | ---> | • QueryFilterPlan (Pydantic JSON)  |
|       in the last 30 days"        |      | • Validates against SQLite catalog |
+-----------------------------------+      | • Anchors lookback to corpus clock |
                                           +-----------------+------------------+
                                                             |
                                                             v
+-----------------------------------+      +------------------------------------+
| Final CLI Output                  |      | Step 2: Clock-Aligned Synthesis    |
| • Extracted Search Plan JSON      | <--- | • Receives hydrated tickets +      |
| • Grounded Summary + Citations    |      |   active_filters context           |
|   ([INC-000680], [INC-000528]...) |      | • Cites exact [INC-XXXXXX] IDs     |
| • Ranked Source Metadata Table    |      | • Flags stub/empty resolutions     |
+-----------------------------------+      +------------------------------------+
```

---

## 3. Architectural Decisions & Trade-Off Analysis

### 3.1 Vector Database Selection: ChromaDB

| Candidate | Deployment Footprint | Metadata Filtering | Persistence & Portability | Decision & Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **ChromaDB (Selected)** | Embedded Python library (`PersistentClient`), zero background daemon | Native pre-filtering (`$and`, `$eq`, `$in`, `$gte`, `$lte`) before similarity scoring | Local disk directory (`data/processed/vectorstore`) | **Selected:** Matches SQLite's zero-setup portability across macOS, Windows, and Linux while supporting native metadata pre-filtering and idempotent `upsert()` operations. |
| **PostgreSQL (`pgvector`)** | Requires running PostgreSQL server + `pgvector` extension | Full SQL `WHERE` joins and transactional ACID updates | Production RDBMS persistence | **Production Upgrade Path:** Best fit when scaling past 50,000 tickets on managed PostgreSQL (`pgvector` + `tsvector`), encapsulated behind `TicketHybridRetriever`. |
| **Qdrant** | Embedded mode or standalone Docker container | Rich payload indexing and fast filtered HNSW search | Local disk snapshots or networked service | High throughput at million-vector scale, but adds heavier operational footprint than needed for 700–10,000 tickets. |
| **FAISS** | In-memory C++ / Python index | No native metadata filtering (requires manual ID post-filtering) | Manual binary index serialization | Fast raw distance search, but lacks native CRUD upserts and pre-filter execution. |
| **Managed Cloud Vector DB** | External SaaS API | Native metadata filtering | Cloud-hosted | **Rejected:** Introduces network latency, recurring SaaS billing, and enterprise incident data-privacy concerns. |

---

### 3.2 Embedding Model Selection: `BAAI/bge-small-en-v1.5`

Each serialized incident ticket is approximately 150–300 tokens long, fitting comfortably inside a 512-token context window.

| Model Candidate | Parameters | Vector Dims | Context Window | License | Decision & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`BAAI/bge-small-en-v1.5` (Selected)** | 33M (~130 MB) | 384 | 512 tokens | MIT | **Selected:** Embeds all 700 tickets in seconds on CPU with minimal RAM while delivering strong semantic recall when paired with BM25 lexical fusion. |
| **`BAAI/bge-base-en-v1.5`** | 109M (~440 MB) | 768 | 512 tokens | MIT | Drop-in upgrade candidate in `config.yaml` if larger corpus sizes require higher embedding capacity. |
| **`Qwen/Qwen3-Embedding-0.6B`** | 600M (~1.2 GB) | Up to 1024 | 32K tokens | Apache 2.0 | High retrieval accuracy, but 18x larger parameter footprint than needed for 200-word tickets. |
| **`all-MiniLM-L6-v2`** | 22M (~90 MB) | 384 | 256 tokens | Apache 2.0 | Truncates longer ticket descriptions at 256 tokens and underperforms BGE on technical terminology. |

* **Vector Normalization:** Embeddings are generated with `normalize_embeddings=True` and indexed in ChromaDB with `"hnsw:space": "cosine"` so inner-product calculations directly yield exact cosine similarity (`dense_score = 1.0 - cosine_distance`).

---

### 3.3 Lexical Search & IT-Domain Tokenization (Okapi BM25)

Dense bi-encoder embeddings capture paraphrased symptoms (e.g., *"checkout hanging"* matching *"payment gateway latency"*), but can blur exact error codes, HTTP status numbers, or change identifiers. To prevent exact-match misses, Stage 2 computes **Okapi BM25** ($k_1 = 1.5$, $b = 0.75$) over the metadata-filtered corpus.

#### Custom IT Tokenization Regex: `[a-z0-9_-]+`
Standard whitespace or word-boundary tokenizers split hyphenated service names (`payments-api` $\rightarrow$ `["payments", "api"]`) or strip numeric error codes (`504`, `x509`). Using `re.compile(r"[a-z0-9_-]+")` preserves domain identifiers as atomic searchable tokens while stripping punctuation:

* **Preserves Microservices & IDs (`-`):** `payments-api`, `orders-db`, `inc-000314`, `chg-0011`
* **Preserves Schema & Error Identifiers (`_`):** `max_connections`, `pool_timeout`, `order_items`
* **Preserves Status & Error Codes (`0-9`):** `502`, `504`, `429`, `x509`
* **Strips Noise Punctuation:** Periods, parentheses, colons, and quotes are automatically removed.

---

### 3.4 Score Fusion: Weighted Reciprocal Rank Fusion (RRF)

Raw `dense_score` ($[0.0, 1.0]$) and `bm25_score` ($[0.0, 20.0+]$) operate on incompatible numerical scales. Adding them directly allows BM25's larger magnitude to drown out semantic similarity, while min-max rescaling breaks whenever a single keyword-heavy outlier ticket spikes BM25 scores.

Stage 2 merges both rankings using **Weighted Reciprocal Rank Fusion**:

$$\text{RRF\_Score}(d) = w_{\text{dense}} \cdot \frac{1}{k + \text{rank}_{\text{dense}}(d)} + w_{\text{bm25}} \cdot \frac{1}{k + \text{rank}_{\text{bm25}}(d)}$$

* **Parameters:** $k = 60$, $w_{\text{dense}} = 0.7$ (semantic weight), $w_{\text{bm25}} = 0.3$ (exact lexical weight).
* **Behavior:** Tickets that rank strongly across *both* semantic similarity and exact keyword matching rise cleanly to the top without requiring score calibration.

---

### 3.5 Optional Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

`TicketHybridRetriever` supports an optional Stage 3 Cross-Encoder reranker (`strategy: "hybrid_rerank"`) that scores a 15-candidate shortlist (`max(top_k * 3, 15)`) jointly as `(query, serialized_ticket)` pairs before slicing back to `top_k = 5`.

* **Empirical Finding:** As documented in Section 7, benchmarking across 30 queries revealed that while `ms-marco-MiniLM-L-6-v2` performs well on narrow single-service queries, its MS MARCO web-search pretraining causes it to over-rank generic symptom phrasing across unrelated microservices on unfiltered queries while adding $+103.89\text{ ms}$ of CPU latency. Consequently, **`hybrid` (Dense + BM25 RRF)** is set as the default strategy, while `hybrid_rerank` remains available via configuration or CLI flag.

---

## 4. Document Serialization & Chunking Strategy

### 4.1 Record-Level Chunking (`1 Ticket Row = 1 Vector`)
Each incident ticket in `tickets_enriched` is a self-contained ~200-word unit. Splitting a single ticket into smaller chunks would separate the symptom description from its affected service, linked change, and verified resolution. Therefore, each SQL row is serialized as one structured document.

### 4.2 Quality-Gated Resolution Template
During Task 2 ETL, every ticket's `resolution_notes` was classified into `valid`, `stub` (e.g., `"fixed"`, `"done"`, `"restarted"`), or `empty`. `TicketVectorIndexer.serialize_ticket()` injects `resolution_notes` **only when `resolution_quality == "valid"`**:

```text
Ticket: INC-000314 | Service: orders-db (Tier-1, Owner: Data-Platform)
Category: Database | Priority: P1 | Environment: prod
Summary: L1 ticket: orders-db connection pool timeout errors
Symptom Details: Application services reporting connection acquisition timeouts against orders-db primary pool during peak traffic.
Related Change: CHG-0011 (Config - Increased connection timeout threshold, Rollback: No)
Verified Resolution: Restarted the connection pooler and increased max_connections pool size on orders-db.
```

*(When `resolution_quality` is `"stub"` or `"empty"`, the final line renders as `Verified Resolution: Not documented`.)*

---

## 5. Lean 7-Field Metadata Schema & SQL Hydration

To eliminate data duplication and prevent metadata drift when mutable ticket fields (such as `status` or `owner_team`) change in SQLite, ChromaDB stores **only the 7 immutable/filterable fields** required for pre-filtering and incremental upserts:

### ChromaDB Metadata Payload (`build_metadata`)

```json
{
  "affected_service": "orders-db",
  "category": "Database",
  "priority": "P1",
  "resolution_quality": "valid",
  "created_at_ts": 1786702200,
  "related_change_id": "CHG-0011",
  "content_hash": "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3"
}
```

### Field Allocation Audit

| Field | Storage Location | Architectural Justification |
| :--- | :--- | :--- |
| `ticket_id` | Chroma Vector `id` + SQLite PK | Stored as ChromaDB's primary document ID; omitted from metadata to avoid duplication. |
| `affected_service` | Chroma Metadata + SQLite | Enables single-service (`$eq`) and dependency blast-radius (`$in`) pre-filtering. |
| `category` | Chroma Metadata + SQLite | Disambiguates generic symptoms (e.g., `"timeout"`) across `Database`, `Network`, and `Application`. |
| `priority` | Chroma Metadata + SQLite | Allows isolating high-severity (`P1`/`P2`) historical precedents. |
| `resolution_quality` | Chroma Metadata + SQLite | Enables `resolution_quality == "valid"` filtering when retrieving proven fixes while remaining unfiltered during symptom frequency checks. |
| `created_at_ts` | Chroma Metadata (Unix `int`) | Supports numeric range queries (`$gte`, `$lte`) around deployment timestamps inside ChromaDB. |
| `related_change_id` | Chroma Metadata + SQLite | Supports exact change correlation (`== "CHG-0011"`) and deployment-linked filtering. |
| `content_hash` | Chroma Metadata (`str`) | SHA-256 digest of serialized document text enabling idempotent incremental indexing. |
| `status`, `owner_team`, `tier`, `environment`, `runbook_link`, `depends_on` | **SQLite Only** | Mutable or relational fields fetched authoritatively during Stage 4 SQL hydration (`_hydrate_from_sql`). |

---

## 6. Natural-Language Q&A CLI & Grounded Synthesis (`src/rag/cli.py`)

`TicketRAGAssistant` in `src/rag/cli.py` provides an end-to-end terminal interface that translates natural-language questions into metadata-filtered searches and returns grounded answers with explicit ticket citations:

1. **LLM Self-Querying (`QueryFilterPlan`):**
   * Rather than relying on brittle regex patterns, `_extract_filters_with_llm()` sends the user's question alongside the live list of distinct `affected_service` and `category` values queried from SQLite.
   * The LLM outputs a Pydantic-validated JSON plan (`semantic_query`, `services`, `priority`, `category`, `related_change_id`, `last_days`, `valid_resolutions_only`), stripping filter boilerplate from `semantic_query` so vector and BM25 scoring focus strictly on technical symptoms.
   * Extracted service names and categories are verified against live SQLite catalog values (with explicit CLI flags `--service`, `--priority`, `--category`, `--change-id`, `--last-days`, and `--valid-only` overriding inferred values).
2. **Corpus-Anchored Time Window Alignment (`reference_latest_iso`):**
   * Relative date phrases (`"in the last 30 days"`) are resolved relative to the latest incident timestamp in SQLite (`2026-10-30 05:06:00`) to compute `min_timestamp` (`cutoff_iso: "2026-09-30 05:06:00"`).
   * The resolved `active_filters` dictionary—including `reference_latest_iso`—is passed to `_generate_grounded_answer()` so the synthesizer respects the exact filter window applied by ChromaDB rather than comparing historical dataset dates against the system wall clock.
3. **Citation Enforcement & Stub Transparency:**
   * The generator prompt strictly restricts claims to the hydrated ticket context, requires inline `[INC-XXXXXX]` citations on every root cause or resolution step, appends a `Referenced Ticket IDs:` summary line, and explicitly notes when a matching incident has a `"stub"` or `"empty"` resolution rather than fabricating a fix.
4. **Cross-Platform TLS/SSL Portability:**
   * `_call_llm()` constructs an explicit `ssl.create_default_context(cafile=certifi.where())`, ensuring HTTPS requests to Groq/OpenAI succeed out-of-the-box across macOS, Windows, and Linux virtual environments without requiring manual OS certificate installation.

---

## 7. Empirical Retrieval Benchmark & Strategy Selection (`src/rag/benchmark.py`)

### 7.1 Evaluation Methodology
To select the optimal retrieval configuration with quantitative evidence, `src/rag/benchmark.py` evaluated all three strategies (`dense`, `hybrid`, and `hybrid_rerank`) across **30 multi-archetype queries** at `top_k = 5` on local CPU (after a warm-up pass to exclude cold model load times):

* **Query Archetypes:** (1) Unfiltered technical-identifier queries (`CHG-XXXX`, error classes, `snake_case` fields, HTTP codes), (2) unfiltered natural-language symptom descriptions across all 700 tickets, and (3) service-filtered category queries.
* **Metrics Tracked:**
  * **`Hit@5`:** Fraction of queries where at least one ground-truth cluster ticket appeared in the top 5 results.
  * **`Recall@5`:** Capped fraction of ground-truth relevant tickets captured within the top 5 slots ($\frac{\text{matched}}{\min(|\text{relevant}|, 5)}$).
  * **`MRR` (Mean Reciprocal Rank):** Average of $\frac{1}{\text{rank}}$ for the highest-ranked relevant ticket.
  * **`Avg Latency (ms)`:** Mean end-to-end query execution time on CPU.

### 7.2 Measured Results (`top_k = 5`, `queries = 30`)

| Strategy | Queries | Hit@5 | Recall@5 | MRR | Avg Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`dense`** (`BAAI/bge-small-en-v1.5` only) | 30 | 0.8333 | 0.5533 | 0.7122 | 17.09 ms |
| **`hybrid` (Dense + BM25 RRF — Selected)** | **30** | **0.8667** | **0.5733** | **0.7333** | **24.19 ms** |
| **`hybrid_rerank`** (+ MiniLM Cross-Encoder) | 30 | 0.7667 | 0.5300 | 0.6944 | 128.08 ms |

### 7.3 Final Decision: `hybrid` as Production Default
1. **Superior Accuracy Across Every Metric:** `hybrid` outperformed pure `dense` search by **+3.34 percentage points on `Hit@5`** (`83.33%` $\rightarrow$ `86.67%`), **+2.00 points on `Recall@5`** (`55.33%` $\rightarrow$ `57.33%`), and **+0.0211 on `MRR`** (`0.7122` $\rightarrow$ `0.7333`), confirming that Okapi BM25 with `[a-z0-9_-]+` IT tokenization rescues exact technical identifiers that dense embeddings blur.
2. **Negligible Latency Cost ($+7.10\text{ ms}$):** RRF fusion over the filtered corpus adds only `7.10 ms` per query (`24.19 ms` total), keeping interactive CLI and multi-step agent tool calls virtually instantaneous.
3. **Why `hybrid_rerank` Was Not Chosen as Default:** `cross-encoder/ms-marco-MiniLM-L-6-v2` was trained on general MS MARCO web Q&A passages rather than microservice topologies. On unfiltered cross-service queries, it favored surface-level symptom wording across unrelated services over exact service/token alignment—dropping `Hit@5` by `10.00` percentage points (`76.67%`) while increasing CPU latency **5.3x** (`128.08 ms`). It remains available as an opt-in strategy (`--strategy hybrid_rerank`) for targeted single-service deep dives.

---

## 8. Incremental Indexing & Idempotency Contract

`src/rag/indexer.py` guarantees safe, repeatable execution:

1. **Incremental Mode (Default):** Computes a SHA-256 `content_hash` for each serialized ticket and compares it against existing hashes in ChromaDB. Unchanged rows are skipped without running embedding inference (`vectors_upserted: 0` on clean re-runs); only new or modified SQLite rows are embedded and upserted.
2. **Full Rebuild Mode (`--rebuild`):** Deletes and recreates the `service_tickets` collection before embedding all rows. Used when swapping `embeddings.model` in `config.yaml` or updating the serialization template.

---

## 9. Configuration & CLI Execution Reference

### Active `config.yaml` Parameters

```yaml
paths:
  sqlite_db: "data/processed/tickets.db"
  vectorstore_dir: "data/processed/vectorstore"

embeddings:
  provider: "huggingface"
  model: "BAAI/bge-small-en-v1.5"
  device: "cpu"

vectorstore:
  provider: "chroma"
  collection_name: "service_tickets"

retrieval:
  strategy: "hybrid"             # Selected via Task 3 benchmark (Hit@5: 0.8667, MRR: 0.7333, 24.19 ms)
  top_k: 5
  reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

### Terminal Commands

```bash
# 1. Build or incrementally update the ChromaDB vector index
python -m src.rag.indexer

# 2. Force a full collection rebuild (e.g., after changing embeddings.model)
python -m src.rag.indexer --rebuild

# 3. Ask a natural-language question with automatic LLM metadata filter extraction & citations
python -m src.rag.cli -q "P1 tickets on orders-db in the last 30 days"

# 4. Run raw hybrid retrieval with explicit metadata filters
python -m src.rag.retriever --query "connection pool timeout" --service "orders-db" --valid-only

# 5. Re-run the 3-way retrieval configuration benchmark
python -m src.rag.benchmark
```