# Prompt Engineering & Development Workflow Log

**Project:** Ticket Intelligence Agent (RAG + RCA)

**Methodology:** Iterative, Constraint-Driven Engineering (Design-First Checkpoints, Zero-Hardcoding Enforcement, and Milestone Documentation)

---

## 1. Prompting Methodology Overview

Rather than relying on a single monolithic system prompt, the codebase and technical documentation were built through an **iterative, constraint-driven prompting workflow**:

1. **Architecture & Design Before Code:** Locking down relational schema boundaries, storage separation (SQLite vs. ChromaDB), and data-leakage rules prior to generating implementation modules.
2. **Configuration-First Constraints:** Enforcing strict separation between runtime configuration (`config.yaml` and `.env`) and structural schema contracts (`schema.py`) so switching environments or onboarding client Excel files requires zero code modifications.
3. **Intermediate State Verification:** Inspecting raw-to-cleaned DataFrame transformations and edge cases (e.g., `"stub"` resolution notes, Unicode normalization, and duplicate quarantine) before committing database writes.
4. **Milestone Documentation Export:** Generating standalone Markdown architecture and schema documents immediately after completing each subsystem.

---

## 2. Prompts Used for Code Generation

### Phase 1: Synthetic Domain Blueprint, Generator & Validator
* **Modules:** `src/data/scenarios.py`, `src/core/logger.py`, `src/data/generator.py`, `src/data/validator.py`
* **Architectural & Data Generation Prompt:**
  > *"Build a professional-grade Ticket Intelligence Agent (RAG + RCA) as a blueprint for a client project. Include a 13-microservice catalog with dependencies, 10 root-cause scenarios, decoy traps, ~10% realistic data mess, deterministic generation (`seed=42`), centralized logging, and an isolated ground-truth answer key."*
* **Multi-Gate Dataset Validation Prompt:**
  > *"Create an automated multi-gate dataset validator to verify schema/enum rules, primary and foreign keys, timestamp ordering, cluster proportions, and zero ground-truth leakage before moving to ingestion."*

### Phase 2: Config-Driven Database Schema & Engine Setup
* **Modules:** `config.yaml`, `.env.example`, `src/core/config.py`, `src/ingestion/schema.py`
* **Design-First Sequencing Prompts:**
  > *"When can we do DB design and architecture of the RAG and agent? Because during the presentation they will ask me about architecture and design and why I chose it."*
  >
  > *"What do we need to do first—database design or ingestion pipeline?"*
* **Dialect-Neutral DDL & Production Portability Prompt:**
  > *"So first we will create the tables right? Can you give me the scripts and configuration so in production we will just change the configuration for the DB?"*
* **Zero-Hardcoding & Externalized Sheet/Cleaning Rules Prompts:**
  > *"We are not hardcoding anything right? Just column names are hardcoded, other than that everything is configurable right?"*
  >
  > *"I think we need to keep the sheet names in the config file because when we get client data or files that may contain separate sheet names, if we write the sheet names in the code that might be hardcoded—so let's switch them to config files so sheet names fetch from the config file, not from the code."*

### Phase 3: Non-Destructive ETL Ingestion Pipeline
* **Module:** `src/ingestion/pipeline.py`
* **Pipeline Implementation & Walkthrough Prompt:**
  > *"I have updated the config file—give me the pipeline code now, and explain it to me with the code."*
* **Data-Transformation & Edge-Case Verification Prompts:**
  > *"I need to see those three DataFrames so that I can understand the code easily—what data cleaning is happening?"*
  >
  > *"What is this `stub` in the `resolution_quality`?"*

---

## 3. Prompts Used for Design Documentation

### Database Schema Specification (`docs/database_schema_design.md`)
* **Pre-Implementation Schema Review & Export Prompts:**
  > *"Can you give me the SQL schema design before writing the schema tables? I need to understand what data is stored in which table so that I can explain it to the team."*
  >
  > *"Can you generate the document for the same content so I can keep that and provide it to the team during submission?"*

### ETL Pipeline & Architecture Notes (`docs/etl_pipeline_notes.md`)
* **Architectural Decision Record & Export Prompts:**
  > *"Once we complete the ETL process, I need 1-to-1 notes on the decisions we made, the code we wrote, and the architecture."*
  >
  > *"Give me the notes for the pipeline now."*
  >
  > *"Should I share the documents as-is, or will you give me an `.md` file?"*

### Prompt Engineering Log (`docs/prompt_log.md`)
* **Workflow Documentation Export Prompt:**
  > *"Can you give me an `.md` file for the prompts used to generate the code and documents?"*