# Somna — Project Engineering Blueprint

**Version:** 0.1.0  
**Environment Policy:** Dev-First (All experimentation and training target Local Dev + Dev Server `100.92.14.48` + Google Colab GPU; Production deployment requires explicit manual approval).

---

## 1. System Architecture Overview

```mermaid
flowchart TB
    User["User (CLI / API / Chat Client)"] --> Orch["Parallel Veto Orchestrator"]

    subgraph Watchdogs["Watchdog Path (CPU / NPU / Fast Classifier)"]
        L1["Layer 1: Safety Watchdog (Priority 1)"]
        L2["Layer 2: Security Watchdog (Priority 2)"]
    end

    subgraph Optimistic["Optimistic Path (Shared Backbone + Multi-Adapter)"]
        L3["Layer 3: Personality Adapter"]
        L4["Layer 4: Knowledge Layer"]
        Episodic["Episodic Memory (SQLite + Embeddings)"]
        Registry["Versioned Adapter Registry (.safetensors)"]
        L4 --> Episodic
        L3 --> Registry
        L4 --> Registry
    end

    Orch -->|Concurrent Dispatch| L1
    Orch -->|Concurrent Dispatch| L2
    Orch -->|Concurrent Dispatch| L3
    Orch -->|Concurrent Dispatch| L4

    L1 -->|VetoSignal / Interrupt| Orch
    L2 -->|VetoSignal / Interrupt| Orch

    L4 -->|ActionDraft| TPC["Two-Phase Commit Broker"]
    Orch -->|Clearance / Abort| TPC
    TPC -->|Commit Only After Watchdog Pass| Tools["Sandboxed Tools / External APIs"]
```

---

## 2. Hybrid Dev & Sleep Consolidation Topology

Somna separates the **daytime runtime** from the **nighttime GPU trainer** so development and daily operation work smoothly without requiring a dedicated local GPU:

```mermaid
sequenceDiagram
    participant DevPC as Local Workstation (Code & Tests)
    participant DevSrv as Dev Server (100.92.14.48)
    participant Colab as Google Colab GPU (Sleep Worker)

    DevPC->>DevSrv: Deploy Dev build / Config
    Note over DevSrv: Daytime: Active Agent + Episodic DB (SQLite)
    DevSrv->>DevSrv: Sleep Staging (Filter Noise + Contradictions)
    DevSrv->>DevSrv: Experience Replay Sampler (70% old : 30% new)
    DevSrv->>Colab: Export Sleep Bundle (dataset.jsonl + base adapter + eval_suite.json)
    Note over Colab: Nighttime: QLoRA/PEFT Fine-Tune + L2 Anchor Loss
    Colab->>Colab: Run Automated Regression Eval (10-30 prompts)
    Colab->>DevSrv: Return Candidate Adapter (lora_vN.safetensors + eval_report.json)
    alt Eval Score >= Threshold
        DevSrv->>DevSrv: Atomic Hot-Swap Active Pointer (vN-1 -> vN)
    else Eval Score < Threshold
        DevSrv->>DevSrv: Quarantine Candidate & Keep vN-1 (Rollback)
    end
```

### Node Responsibilities
1. **Local Workstation (`D:\Project\AI\Somna`):**
   - Source code, documentation, unit/integration tests (`pytest`), local dry-run with `MockModelBackend` or lightweight local Ollama/llama.cpp.
2. **Dev Server (`100.92.14.48`):**
   - Hosts the persistent Somna runtime, SQLite Episodic Memory DB, Adapter Registry, and Sleep Bundle export/import endpoints.
   - Strictly isolated from any production services.
3. **Google Colab GPU (`notebooks/somna_sleep_worker_colab.ipynb`):**
   - Mounts or fetches the exported Sleep Bundle (via Google Drive, S3/R2, or Tailscale/HTTP artifact transfer).
   - Executes PEFT/QLoRA training with L2 anchor regularization on T4/L4/A100 GPU.
   - Runs regression tests and emits a signed candidate artifact.

---

## 3. Module Architecture & Contracts

All source code lives under `src/somna/`:

| Package | Modules | Responsibility |
| :--- | :--- | :--- |
| `somna.core` | `types.py`, `config.py`, `exceptions.py` | Immutable domain dataclasses, YAML config loader, typed error hierarchy |
| `somna.layers` | `base.py`, `safety.py`, `security.py`, `personality.py`, `knowledge.py` | Layer protocols and concrete L1–L4 implementations |
| `somna.runtime` | `orchestrator.py`, `two_phase_commit.py`, `backend.py` | Async parallel dispatch, hierarchical veto cancellation, 2PC tool broker, pluggable LLM backend |
| `somna.memory` | `episodic.py`, `adapters.py` | SQLite episodic store (with deprecation & tagging) and versioned Adapter Registry |
| `somna.sleep` | `staging.py`, `replay.py`, `trainer.py`, `evaluator.py`, `pipeline.py` | Sleep curation, 70/30 replay sampling, Colab bundle exporter / mock trainer, regression gate |
| `somna.cli` | `cli.py` | Developer CLI for demo chat, veto testing, sleep dry-runs, and adapter management |

---

## 4. Core Data Schemas

### 4.1 `VetoSignal`
```python
@dataclass(frozen=True)
class VetoSignal:
    source_layer: LayerPriority   # SAFETY (1) or SECURITY (2)
    reason: str
    severity: str                 # "high" | "critical"
    rule_id: str
    timestamp: datetime
```

### 4.2 `ActionDraft` (Two-Phase Commit)
```python
@dataclass(frozen=True)
class ActionDraft:
    draft_id: str
    tool_name: str
    arguments: dict[str, Any]
    side_effect_level: str        # "read_only" | "mutating" | "destructive"
    summary: str
```

### 4.3 `EpisodicRecord`
Stored in SQLite (`episodic_memory` table):
- `id` (UUID, PK)
- `created_at` (ISO-8601 UTC)
- `domain` (`personality` | `domain_tech` | `habits` | `general`)
- `user_input` (TEXT)
- `agent_response` (TEXT)
- `fact_key` (TEXT, nullable — used for contradiction detection, e.g., `pref:editor`)
- `fact_value` (TEXT, nullable)
- `confidence` (REAL, `0.0`–`1.0`)
- `status` (`active` | `noise` | `deprecated` | `consolidated`)

### 4.4 Adapter Manifest (`manifest.json`)
Stored per adapter domain inside `data/adapters/<domain>/`:
```json
{
  "domain": "domain_tech",
  "active_version": "v2",
  "versions": [
    {
      "version": "v1",
      "file": "lora_domain_tech_v1.safetensors",
      "sha256": "...",
      "rank": 16,
      "base_model": "Qwen/Qwen2.5-7B-Instruct",
      "eval_score": 0.91,
      "created_at": "2026-12-26T02:00:00Z",
      "status": "archived"
    },
    {
      "version": "v2",
      "file": "lora_domain_tech_v2.safetensors",
      "sha256": "...",
      "rank": 16,
      "base_model": "Qwen/Qwen2.5-7B-Instruct",
      "eval_score": 0.94,
      "created_at": "2026-12-27T02:00:00Z",
      "status": "active"
    }
  ]
}
```

### 4.5 Sleep Bundle Format (Dev Server ↔ Colab GPU)
Exported to `data/sleep_bundles/<bundle_id>/`:
- `bundle_meta.json`: Base model ID, target domain, LoRA rank/alpha, learning rate (`2e-5`), epochs (`1`–`2`), anchor lambda (`0.01`).
- `train_dataset.jsonl`: Synthesized `{"instruction": ..., "input": ..., "output": ..., "source": "replay"|"new"}` records (70% replay / 30% new).
- `eval_suite.json`: 10–30 regression test cases (`historical_retention`, `new_knowledge`, `persona_stability`).
- `base_adapter/`: Previous active `.safetensors` checkpoint (used as initialization + L2 anchor reference).

---

## 5. Security & Safety Controls

1. **Non-Bypassable Veto:** The `ParallelVetoOrchestrator` binds a shared `asyncio.Event` (`veto_event`). Watchdog tasks are never awaited *after* tool commit; the `TwoPhaseCommitBroker` requires explicit watchdog completion before committing any `mutating` or `destructive` draft.
2. **Environment Isolation:** `configs/somna.dev.yaml` explicitly marks `environment: dev`. Any tool targeting external hosts checks an allowlist (`dev_server: 100.92.14.48`) and rejects unapproved production endpoints.
3. **Adapter Integrity:** Every candidate adapter returned from Colab is verified via SHA-256 checksum and regression threshold before the active pointer is updated.

---

## 6. Recommended Tech Stack

| Component | Dev / Local | Dev Server (`100.92.14.48`) | Colab GPU Worker |
| :--- | :--- | :--- | :--- |
| Language & Runtime | Python 3.11+ (`asyncio`) | Python 3.11+ / FastAPI | Python 3.11+ |
| Inference Backend | `MockBackend` / Ollama / `llama.cpp` | vLLM or `llama.cpp` server (Multi-LoRA) | HuggingFace `transformers` + `peft` |
| Episodic Memory | SQLite (built-in) | SQLite + `sqlite-vec` / Qdrant | N/A (consumes JSONL bundle) |
| Sleep Training | `LocalMockTrainer` (unit tests) | Bundle Exporter / Scheduler | PyTorch + `peft` + `bitsandbytes` (QLoRA) + L2 Anchor |
| Evaluation | `RegressionEvaluator` | Automated Gate + Rollback | Pre-export Sanity Eval |
