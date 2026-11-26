# Engineering Decision Log — Ticket Intelligence Agent (RAG + RCA)

## ADR-01: Spec Ambiguity on Non-Diagnosable Scenarios
- **Context:** Section 4 prose says "the last three scenarios" are non-diagnosable, whereas the Scenario Table and Section 6 explicitly mark only **RC-09** and **RC-10** as non-diagnosable (`RC-08` is marked `Yes`).
- **Decision:** Follow the Scenario Table and Section 6: **RC-01 to RC-08** are diagnosable; **RC-09** (intermittent unexplained latency spikes) and **RC-10** (vague ticket with insufficient detail) must trigger escalation.
- **Walkthrough Talking Point:** "I spotted a small wording conflict around RC-08, aligned with the evaluation rubric in Section 6, and documented the assumption upfront in the README."

## ADR-02: Decoupled Config & Factory Architecture (`config.yaml` + `src/core/`)
- **Context:** The assignment requires a local-only open-source stack, a swappable LLM layer, reproducibility via one command, and strict separation of configuration from code.
- **Decision:** Centralize all settings (paths, seed, LLM, embeddings, vector DB, retrieval, agent limits) in `config.yaml` (validated with Pydantic) and secrets in `.env`. Wrap LLM, embeddings, and vector DB behind factory modules in `src/core/` so RAG and agent code never import provider SDKs directly.
- **Alternatives Considered:** Hardcoding Groq/Chroma calls inside pipeline files.
- **Walkthrough Talking Point:** "Swapping Groq for local Ollama or Chroma for FAISS is a one-line change in `config.yaml` with zero code edits."

## ADR-03: LLM Choice — Groq (`openai/gpt-oss-120b`)
- **Context:** We need an LLM for synthetic ticket text generation (600–1,000 tickets), RAG answer synthesis, and multi-step RCA tool calling across a full batch evaluation. Groq has deprecated/removed the older Llama models from its active model lineup.
- **Decision:** Default to **Groq** with `openai/gpt-oss-120b`, `temperature: 0.0`, `max_retries: 3`, and `request_delay_sec: 1.5`.
- **Why:**
  - **Active Availability & Open-Weight Alignment:** `openai/gpt-oss-120b` is currently supported on Groq and is an open-weight model, aligning well with the assignment's open-source philosophy.
  - **Strong Reasoning & Tool-Calling:** As a 120B-parameter model, it handles multi-step RCA reasoning, structured tool calls, and strict escalation logic (refusing to guess on RC-09/RC-10) more reliably than smaller models.
  - **Speed & Iteration:** Groq's low-latency inference makes running 20+ RAG evaluations and batch RCA evaluations practical locally.
  - **Determinism & Rate-Limit Resilience:** `temperature: 0.0` keeps outputs reproducible; built-in retries and request pacing handle Groq free-tier TPM/RPM limits cleanly.
- **Alternatives Considered:** Older Groq Llama models (removed/deprecated), local Ollama (too slow on CPU for 120B-class reasoning), OpenAI proprietary API (higher cost, though supported via the same factory).
- **Walkthrough Talking Point:** "Groq retired its older Llama models, so I selected `openai/gpt-oss-120b`—an open-weight 120B model that gives strong tool-calling and reasoning for RCA at Groq's inference speed, while remaining a one-line swap in `config.yaml`."



## ADR-04: Local Embedding Model — `BAAI/bge-small-en-v1.5`
- **Context:** Embeddings must run 100% locally using an open-weight model.
- **Decision:** Use `BAAI/bge-small-en-v1.5` via `sentence-transformers` (384 dimensions, runs on CPU or Apple Silicon MPS).
- **Why:**
  - Strong retrieval benchmark performance (MTEB) relative to its small footprint (~130 MB download).
  - Fast local indexing and query embedding for ~800 tickets without requiring a GPU.
- **Alternatives Considered:** `all-MiniLM-L6-v2` (faster but slightly weaker semantic retrieval on technical text), `bge-large-en-v1.5` (slower and heavier on CPU with marginal gains at 800 tickets).
- **Walkthrough Talking Point:** "`bge-small-en-v1.5` gives strong semantic recall for technical incident text while staying lightweight enough to run locally on CPU in seconds."

## ADR-05: Local Vector Store & Structured Storage — Chroma (+ FAISS swappable) + SQLite
- **Context:** Must run locally (no cloud vector DBs) and support metadata filtering (e.g., *"P1 tickets on payments-api in the last 30 days"*) plus relational joins across tickets, change logs, and service dependencies.
- **Decision:**
  - **Chroma** as the default local vector store (with **FAISS** supported in `vectorstore_factory.py`).
  - **SQLite** as the local relational store for cleaned, joined tables (`tickets`, `change_log`, `service_catalog`).
- **Why:**
  - Chroma persists cleanly to disk and supports native rich metadata filtering (`priority`, `affected_service`, `created_at` timestamps) out of the box, whereas raw FAISS requires manual post-filtering.
  - Pure vector search is weak at exact counts, aggregations, and relational joins (like `depends_on` or time-window change-log lookups); SQLite solves those deterministically.
- **Walkthrough Talking Point:** "I paired Chroma for semantic search + metadata filtering with SQLite for exact joins, timelines, and aggregations—because vector DBs shouldn't be forced to do SQL's job."

## ADR-06: Retrieval Strategy & Reranker — Hybrid (BM25 + Dense) + Cross-Encoder
- **Context:** Service tickets contain both natural-language symptoms (*"checkout page hangs"*) and exact technical identifiers (*"INC-000123"*, *"TLS handshake error"*, *"payments-api"*). Task 3 also requires benchmarking at least two retrieval configurations.
- **Decision:** Support three configurable modes in `config.yaml`: `dense`, `hybrid` (BM25 + Dense vector search), and `hybrid_rerank` using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Why:**
  - **BM25 (`rank-bm25`)** catches exact error codes, service names, and job names that dense embeddings can blur.
  - **Dense vectors** catch paraphrased symptoms written by different users.
  - **Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`)** jointly scores `(query, ticket)` pairs on the top candidates, boosting precision@k while staying fast locally.
- **Walkthrough Talking Point:** "Because incident tickets mix vague user phrasing with exact error strings, I built a configurable pipeline to measure Dense vs. Hybrid vs. Hybrid + Cross-Encoder Reranking so our final choice is backed by recall metrics, not guesswork."

## ADR-07: Core Python Stack & Guardrail Defaults
- **Framework:** **LangChain** (unified retriever/LLM abstractions) + **LangGraph** (explicit state machine for the RCA agent, clean step limits, and auditable tool-call logging).
- **CLI:** **Typer + Rich** for a clean, terminal-first interface with subcommands (`generate`, `ingest`, `ask`, `diagnose`, `eval`).
- **Data & Validation:** **Pandas + OpenPyXL** (Excel I/O) and **Pydantic** (strict schema and config validation).
- **Reproducibility & Safety Defaults:**
  - `seed: 42`, `num_tickets: 800` (right in the middle of the 600–1,000 range).
  - `agent.max_steps: 8` (prevents infinite tool-calling loops and caps token usage).
  - `agent.confidence_threshold: "medium"` (forces escalation instead of guessing on weak evidence).
  - **Answer Key Isolation:** `data/eval/answer_key.csv` is strictly separated from `data/raw/` and `data/processed/` and is never loaded by ingestion, RAG, or the RCA agent.
