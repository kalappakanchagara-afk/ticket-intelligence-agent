# Task 4: RAG System Evaluation & Failure Analysis Report

- **Retrieval Strategy Evaluated:** `hybrid` (`BAAI/bge-small-en-v1.5` + Okapi BM25 RRF, `top_k = 5`)
- **Total Evaluation Questions:** 25 (5 categories × 5 questions)

## 1. Summary Results by Question Category

| Question Category | Count | Hit@5 | Recall@5 | MRR | Citation Precision | Answer Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simple_lookup` | 5 | 1.0000 | 1.0000 | 0.8667 | 1.0000 | 1.0000 |
| `multi_ticket_summary` | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9000 |
| `change_log` | 5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `aggregation` | 5 | 0.6000 | 0.5600 | 0.6000 | 1.0000 | 0.0000 |
| `no_answer` | 5 | 0.8000 | 0.8000 | 0.8000 | 1.0000 | 1.0000 |
| **Overall (All 25 Queries)** | **25** | **0.8800** | **0.8720** | **0.8533** | **1.0000** | **0.7800** |
| **RAG-Scoped (Excluding Aggregations)** | **20** | **0.9500** | **0.9500** | **0.9167** | **1.0000** | **0.9750** |

## 2. Failure Analysis & Architectural Handling of Aggregations

### Why Pure Vector / Top-K RAG Fails at Aggregation Questions
1. **Hard `top_k = 5` Context Ceiling:** Even when `Recall@5` is `1.0000` (all 5 retrieved slots contain valid `RC-03` or `CHG-0004` tickets), the generator only sees **5 tickets** out of 20–24 matching incidents in SQLite. Any count computed from retrieved chunks is capped at `<= 5`.
2. **Absence of Relational Operators (`COUNT`, `GROUP BY`, `SUM`):** Vector similarity and BM25 rank individual documents by relevance to a query string; they cannot scan all 700 rows to compute global service distributions or priority totals.
3. **How Our Architecture Handles This Boundary:**
   - **In Task 4 (RAG Layer):** Aggregation queries are explicitly tagged (`category: "aggregation"`) in `rag_eval_set.json` so we measure the exact accuracy delta between RAG-scoped queries and global aggregations rather than masking the limitation.
   - **In Task 5 (RCA Agent Layer):** Quantitative questions (*"How many tickets..."*, *"Which service has the most..."*) are routed to a dedicated **SQL Analytics Tool** executing deterministic `SELECT COUNT(*) ... GROUP BY` queries against `tickets_enriched`, while `TicketHybridRetriever` handles symptom similarity, change correlation, and verified resolution lookup.

## 3. Logged Failure Cases

| Query ID | Category | Failure Type | Question | Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| `Q-SUMMARY-03` | `multi_ticket_summary` | `synthesis_omission` | Summarize the recurring 02:00 UTC failures on analytics-pipeline. | The answer captures the 02:00 UTC timing and the remediation of patching customer_cohort_sync, but misidentifies the core root cause by adding unrelated schema‑mapping errors, deviating from the reference's single root cause of the scheduled analytics‑pipeline ETL job failing. |
| `Q-AGG-01` | `aggregation` | `top_k_aggregation_ceiling` | How many total tickets in the dataset were caused by orders-db connection pool exhaustion? | Top-K truncation error: expected exact count 24, but RAG only inspected 5 retrieved tickets. |
| `Q-AGG-02` | `aggregation` | `top_k_aggregation_ceiling` | How many incidents were linked to change CHG-0004 on orders-db? | Top-K truncation error: expected exact count 24, but RAG only inspected 5 retrieved tickets. |
| `Q-AGG-03` | `aggregation` | `top_k_aggregation_ceiling` | What is the total count of P1 priority tickets across the entire incident database? | Top-K truncation error: expected exact count 108, but RAG only inspected 5 retrieved tickets. |
| `Q-AGG-04` | `aggregation` | `top_k_aggregation_ceiling` | Which affected service has the highest total number of tickets overall, and how many tickets does it have? | Top-K truncation error: expected exact count 98, but RAG only inspected 5 retrieved tickets. |
| `Q-AGG-05` | `aggregation` | `top_k_aggregation_ceiling` | How many total tickets were caused by the expired TLS certificate on payments-api (CHG-0002)? | Top-K truncation error: expected exact count 20, but RAG only inspected 5 retrieved tickets. |