# Somna — Complete End-to-End Build Roadmap

This roadmap takes **Somna** from initial concept to a complete, tested personal AI agent running on the **Dev Server (`100.92.14.48`)** with **Google Colab GPU** sleep consolidation, culminating in a gated production release.

---

## Phase 0: Foundation, Specs & Code Skeleton *(Current Phase)*
**Goal:** Establish documentation, architecture contracts, repo layout, and a runnable, tested skeleton.

- [x] Author [WHITEPAPER.md](WHITEPAPER.md) (theory, memory wall, sleep consolidation).
- [x] Author [BLUEPRINT.md](BLUEPRINT.md) (module contracts, schemas, Dev Server + Colab topology).
- [x] Author [ROADMAP.md](ROADMAP.md) (complete phased build plan).
- [x] Scaffold `src/somna/` package, `configs/somna.dev.yaml`, `pyproject.toml`, and `README.md`.
- [x] Create Google Colab Sleep Worker notebook (`notebooks/somna_sleep_worker_colab.ipynb`).
- [x] Write and pass baseline `pytest` suite covering Parallel Veto, Two-Phase Commit, Episodic Memory, Sleep Staging/Replay, and Adapter Rollback.

**Exit Criteria:** `pytest` passes 100% locally; `somna demo` and `somna sleep --dry-run` execute cleanly.

---

## Phase 1: Parallel Veto Engine & Two-Phase Commit Hardening *(Completed on `dev`)*
**Goal:** Make the runtime orchestrator production-grade for real-time streaming and safe tool execution.

- [x] **Streaming Token Interception:** Extended `ParallelVetoOrchestrator` and `ModelBackend` to stream tokens through a rolling buffer while Watchdogs inspect chunks mid-stream and cancel generation early.
- [x] **Pluggable Watchdog Classifiers & Telemetry:** Added `classifier_fn` hooks on Layer 1 & Layer 2 plus structured `TurnTelemetry` (`watchdog_ms`, `optimistic_ms`, `tokens_generated`, `veto_token_index`, `estimated_tokens_saved`).
- [x] **Sandboxed Tool Registry:** Implemented `SandboxedToolRegistry` (workspace-jailed filesystem tools blocking path traversal) and defense-in-depth `confirmation_token` enforcement for `DESTRUCTIVE` actions in `TwoPhaseCommitBroker`.

**Verification:** Automated `pytest` suite (`test_phase1_veto_and_sandbox.py`) passes with 0% side-effect leakage on adversarial prompt-injection tests and verified mid-stream token savings.

---

## Phase 2: Episodic Memory & Shared-Backbone Multi-Adapter Inference *(Completed on `dev`)*
**Goal:** Connect Layer 3 (Personality) and Layer 4 (Knowledge) to real LLM inference and semantic retrieval.

- [x] **Semantic Episodic Retrieval:** Upgraded `EpisodicMemoryStore` with pluggable `EmbeddingProvider` (`HashEmbeddingProvider` offline + `OpenAICompatibleEmbeddingProvider` for Ollama/vLLM), automatic SQLite schema migration, and hybrid cosine + keyword ranking.
- [x] **Shared-Backbone Multi-LoRA Inference:** Implemented `OpenAICompatibleBackend` supporting vLLM Multi-LoRA (`extra_body.lora_modules`), Ollama, and llama.cpp with compact KV-cache prompts and real async SSE streaming wired to mid-stream Watchdog preemption.
- [x] **Domain Router:** Added `DomainRouter` in Layer 4 to automatically route prompts to modular adapters (`domain_tech`, `habits`, `personality`, `general`) without loading unnecessary weights.

**Verification:** Automated `pytest` suite (`test_phase2_memory_and_inference.py`) passes with real localhost HTTP SSE streaming, automatic Multi-LoRA routing, and mid-stream Safety preemption.

---

## Phase 3: Sleep Consolidation Pipeline & Google Colab GPU Worker *(Completed on `dev`)*
**Goal:** Turn daily episodic interactions into real, incrementally trained LoRA adapters.

- [x] **Sleep Staging & Replay Buffer:** Implemented `SleepStagingCurator` (noise filtering + contradiction deprecation) and `ExperienceReplaySampler` (70% historical : 30% new daily samples).
- [x] **Colab GPU Training Loop (`notebooks/somna_sleep_worker_colab.ipynb`):** Ready-to-run QLoRA/PEFT notebook with **L2 Anchor Loss** (`0.5 * lambda * ||theta - theta_prev||^2`) and SHA-256 `candidate_receipt.json` export.
- [x] **Colab Bundle Export & Import:** Implemented `ColabBundleExporter` and `ColabCandidateImporter` with cryptographic checksum verification.

## Phase 4: Automated Regression Gate, Hot-Swap & Rollback *(Completed on `dev`)*
**Goal:** Guarantee zero silent degradation across sleep cycles.

- [x] **Category-Gated Regression Evaluator:** Upgraded `RegressionEvaluator` (`EvalBreakdown`) to enforce independent thresholds across `historical_retention`, `new_knowledge`, and `persona_stability`.
- [x] **Atomic Hot-Swap, Quarantine & Rollback:** `AdapterRegistry` + `ColabCandidateImporter` atomically promote verified candidates, quarantine failing ones, and expose instant rollback via CLI (`somna adapters rollback`) and HTTP API.

## Phase 5: Dev Server (`100.92.14.48`) Integration & Hardening *(Completed on `dev`)*
**Goal:** Run Somna continuously as a personal dev agent on `100.92.14.48`.

- [x] **HTTP/JSON API Service:** Implemented `SomnaDevServer` (`somna serve`) with `/health`, `/v1/chat`, `/v1/adapters`, `/v1/adapters/<domain>/rollback`, `/v1/sleep/export`, and `/v1/sleep/import`.
- [x] **Nightly Scheduler:** Implemented `NightlySleepScheduler` for multi-domain idle-hour Sleep Bundle exports.
- [x] **Observability:** Implemented thread-safe `JsonAuditLogger` writing structured JSONL logs for every chat turn, veto event, 2PC receipt, sleep cycle, and rollback.

**Verification:** End-to-end `pytest` suite (`test_phase3_4_5_end_to_end.py`) passes 100% locally against a live `SomnaDevServer` instance.

---

## Phase 6: Production Release Gate *(Requires Explicit User Approval)*
**Goal:** Promote validated Dev build to personal production usage.

- [ ] Review 7-day soak-test metrics (latency, veto accuracy, memory retention, rollback logs).
- [ ] Security audit of tool sandbox, credentials, and network bindings.
- [ ] User explicitly approves promotion from Dev to Production configuration.
