# Somna

**A Layered, Parallel-Veto Personal AI Agent with Sleep-Consolidated Parametric Memory**

> *From Latin **somnus** (sleep) — an AI agent that runs lean during the day, enforces safety and security in parallel with hierarchical veto power, and consolidates verified daily experiences into modular LoRA weights while idle.*

---

## Core Ideas

1. **Single-User First (No Multi-Tenant Compromise):** Unlike cloud multi-tenant LLMs forced to stay *zero-personality* and re-inject massive system prompts on every turn, Somna is built for a personal agent with persistent identity and memory.
2. **Modular 4-Layer Architecture:**
   - **Layer 1 — Safety:** Input/output moderation and ethical guardrails.
   - **Layer 2 — Security:** Sandboxing, tool authorization, and prompt-injection defense.
   - **Layer 3 — Personality:** Persistent communication style and persona via lightweight LoRA adapters.
   - **Layer 4 — Knowledge:** Hybrid memory combining fast daytime episodic storage with modular domain LoRA adapters.
3. **Parallel Execution with Hierarchical Veto & Two-Phase Commit:**
   - Watchdog layers (Safety & Security) run concurrently with Optimistic Execution layers (Personality & Knowledge) to eliminate serial guardrail latency.
   - Higher-priority layers can preempt and cancel lower layers at any time.
   - Real-world side effects (tool calls) use **Two-Phase Commit (Staging vs. Commit)**: drafts are prepared in parallel, but final execution commits only after Watchdog clearance.
4. **Memory-Wall Aware:** Uses a **Shared Backbone + Multi-Adapter** design so base weights are fetched once from VRAM while small adapters/heads handle specialization, and early vetoes save memory bandwidth.
5. **Hippocampus–Neocortex Sleep Consolidation:**
   - **Daytime (Active):** Fast, editable episodic memory (SQLite / Vector store).
   - **Nighttime (Idle / Sleep):** Curated *Sleep Staging* → *Experience Replay* (70% historical / 30% new) → incremental domain-routed LoRA fine-tuning with L2 Anchor / EWC regularization → *Automated Regression Eval* → atomic *Hot-Swap* or *Rollback*.

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| [docs/WHITEPAPER.md](docs/WHITEPAPER.md) | Theoretical foundation, systems engineering rationale, and memory-wall analysis |
| [docs/BLUEPRINT.md](docs/BLUEPRINT.md) | Technical architecture, module contracts, schemas, and Dev Server + Colab GPU topology |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Complete step-by-step build plan from Phase 0 (Skeleton) to Phase 6 (Production Gate) |

---

## Hybrid Dev Topology

Somna is designed with a **Dev-First** pluggable backend:
- **Local Workstation:** Authoring, unit/integration testing, mock/lightweight runtime.
- **Dev Server (`100.92.14.48`):** Always-on Somna runtime, Episodic Memory DB, Parallel Veto Orchestrator, and Adapter Registry.
- **Google Colab GPU (T4 / L4 / A100):** On-demand **Sleep Consolidation Worker** ([notebooks/somna_sleep_worker_colab.ipynb](notebooks/somna_sleep_worker_colab.ipynb)) for QLoRA/PEFT training and regression evaluation.

---

## Quick Start (Local Dev)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
pytest
```

Run the interactive skeleton CLI:

```bash
somna demo
somna sleep --dry-run
somna adapters list
```

---

## Project Structure

```text
Somna/
├── configs/
│   └── somna.dev.yaml                    # Dev environment configuration template
├── docs/
│   ├── WHITEPAPER.md                     # Technical whitepaper
│   ├── BLUEPRINT.md                      # Engineering blueprint & schemas
│   └── ROADMAP.md                        # Complete step-by-step build roadmap
├── notebooks/
│   └── somna_sleep_worker_colab.ipynb    # Google Colab GPU sleep trainer worker
├── src/somna/
│   ├── cli.py                            # CLI entrypoint
│   ├── core/                             # Domain types, config, errors
│   ├── layers/                           # L1 Safety, L2 Security, L3 Personality, L4 Knowledge
│   ├── runtime/                          # Parallel Veto Orchestrator & Two-Phase Commit
│   ├── memory/                           # Episodic store & versioned Adapter Registry
│   └── sleep/                            # Sleep staging, replay buffer, trainer, evaluator
├── tests/                                # Unit & integration test suite
└── pyproject.toml
```
