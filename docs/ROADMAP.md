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

## Phase 3: Sleep Consolidation Pipeline & Google Colab GPU Worker
**Goal:** Turn daily episodic interactions into real, incrementally trained LoRA adapters.

1. **LLM-Assisted Sleep Staging:**
   - Replace heuristic-only noise filter with a small judge model pass to classify `active` vs `noise` vs `deprecated` and synthesize high-density `Instruction / Input / Output` pairs.
2. **Replay Buffer Management:**
   - Implement stratified Experience Replay (70% historical high-importance samples : 30% new daily samples) per domain.
3. **Colab GPU Training Loop (`somna_sleep_worker_colab.ipynb`):**
   - Load Sleep Bundle (Google Drive or authenticated HTTP pull from Dev Server `100.92.14.48`).
   - Fine-tune target domain adapter using QLoRA (`peft` + `bitsandbytes`), low LR (`1e-5`–`5e-5`), 1–2 epochs, and **L2 Anchor Loss** (`lambda * ||theta - theta_prev||^2`) to prevent catastrophic forgetting.
   - Export `lora_<domain>_vN.safetensors` + SHA-256 checksum + training metrics.

**Verification:** Complete one full end-to-end sleep cycle on Colab GPU and verify the resulting `.safetensors` adapter loads cleanly into the inference backend.

---

## Phase 4: Automated Regression Gate, Hot-Swap & Rollback
**Goal:** Guarantee zero silent degradation across sleep cycles.

1. **Curated Regression Benchmark (`eval_suite.json`):**
   - Build a 30-prompt evaluation suite split across:
     - *Historical Retention* (must not forget prior personal facts/preferences),
     - *New Knowledge Acquisition* (must reflect today's consolidated facts),
     - *Persona & Formatting Stability* (must preserve Layer 3 tone and instruction compliance).
2. **Automated Judge & Scoring:**
   - Run exact-match + semantic-similarity + LLM-as-a-judge scoring during the sleep worker's post-training phase.
3. **Atomic Hot-Swap & Rollback:**
   - Update `AdapterRegistry` to atomically swap `active_version` only when all category thresholds pass.
   - Quarantine failed candidates with full diagnostic logs and keep `vN-1` active.

**Verification:** Deliberately poison a daily batch with contradictory/noisy data and confirm the regression gate automatically rejects `vN` and retains `vN-1`.

---

## Phase 5: Dev Server (`100.92.14.48`) Integration & Hardening
**Goal:** Run Somna continuously as a personal dev agent on `100.92.14.48`.

1. **API & Daemon Layer:**
   - Expose FastAPI service on `100.92.14.48` (bound to private/Tailscale interface only) for chat, adapter status, and Sleep Bundle export/import.
2. **Nightly Scheduler:**
   - Schedule automated Sleep Staging & Bundle Export at idle hours (e.g., 02:00 local time) with notification/trigger for the Colab GPU worker.
3. **Observability:**
   - Structured JSON logging for every veto event, 2PC decision, memory write, and sleep cycle score trajectory.

**Verification:** 7-day continuous soak test on Dev Server `100.92.14.48` with nightly sleep cycles and zero unhandled exceptions or regressions.

---

## Phase 6: Production Release Gate *(Requires Explicit User Approval)*
**Goal:** Promote validated Dev build to personal production usage.

- [ ] Review 7-day soak-test metrics (latency, veto accuracy, memory retention, rollback logs).
- [ ] Security audit of tool sandbox, credentials, and network bindings.
- [ ] User explicitly approves promotion from Dev to Production configuration.
