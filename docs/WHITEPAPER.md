# Somna: A Layered, Parallel-Veto Personal AI Agent with Sleep-Consolidated Parametric Memory

**Version:** 0.1.0 (Foundational Draft)  
**Status:** Architecture & Research Specification  

---

## Abstract

Contemporary commercial Large Language Models (LLMs) are architected around a multi-tenant cloud business model. To amortize expensive GPU infrastructure across millions of users, foundation models are deliberately trained to be *zero-personality* generalists, relying on per-request context injection (long system prompts, chat history, and retrieval-augmented snippets) to simulate persona and continuity. This design introduces severe inefficiencies for **personal, single-user AI agents**: wasted context windows, recurring Key-Value (KV) Cache memory-bandwidth overhead, fragile persona drift, and high latency when safety and security checks are executed serially.

We present **Somna**, an open-source personal AI agent architecture grounded in three systems-engineering principles:
1. **Modular 4-Layer Separation** (Safety, Security, Personality, Knowledge) built atop a shared model backbone to respect the GPU *Memory Wall*.
2. **Parallel Execution with Hierarchical Veto and Two-Phase Commit**, allowing optimistic reasoning and tool-drafting to run concurrently with safety/security watchdogs without risking unvetted real-world side effects.
3. **Biologically Inspired Sleep Consolidation**, pairing fast daytime episodic memory with an asynchronous nighttime pipeline that curates daily interactions, mitigates catastrophic forgetting via Experience Replay, domain-routed LoRA adapters, and anchor regularization, and gates weight updates behind automated regression tests with atomic rollback.

---

## 1. Problem Statement: The Multi-Tenant Tax

### 1.1 Why Mainstream AI Feels Stateless
Large AI providers serve diverse enterprise and consumer workloads from a small fleet of shared base weights. Embedding a strong, opinionated persona or user-specific procedural memory directly into base weights is commercially untenable in a multi-tenant cloud. Consequently, personalization is pushed entirely into **in-context prompting**.

### 1.2 Technical Consequences for Personal Agents
When repurposing this paradigm for a dedicated single-user agent, four structural bottlenecks emerge:
- **Context Window & KV-Cache Inflation:** Every turn re-transmits persona instructions, behavioral rules, and retrieved history. During autoregressive decoding, GPU performance is bounded not by arithmetic throughput (FLOPs) but by **memory bandwidth** (the *Memory Wall*)—moving model weights and expanding KV Caches from HBM/VRAM into SRAM compute cores for every generated token.
- **Serial Guardrail Latency:** Chaining moderation, security checks, RAG retrieval, and generation sequentially (`Safety → Security → RAG → LLM → Output Safety`) compounds time-to-first-token (TTFT) and degrades conversational responsiveness.
- **Read-Only Memory Illusion:** Pure Retrieval-Augmented Generation (RAG) behaves like "reading notes" rather than developing intuition. It struggles to internalize subtle stylistic preferences, decision heuristics, and domain workflows without continuously inflating the prompt.
- **Unsafe Agentic Autonomy:** Naive parallelization of guardrails and agent reasoning is hazardous when the agent can invoke tools with irreversible side effects (deleting files, sending messages, modifying infrastructure).

---

## 2. Layered Agent Architecture

Somna decomposes agent cognition into four explicit, independently updatable layers:

| Priority | Layer | Technical Realization | Responsibility |
| :---: | :--- | :--- | :--- |
| **1 (Highest)** | **Safety** | Lightweight moderation classifier / guardrail head | Detects harmful content, policy violations, and unsafe outputs. Holds top-level veto authority. |
| **2** | **Security** | Sandbox policy engine, authz validator, prompt-injection detector | Enforces least-privilege tool access, detects injection attempts, isolates secrets and environments. |
| **3** | **Personality** | Domain-isolated LoRA adapter (`lora_personality`) | Encodes tone, communication habits, and persistent identity directly in lightweight neural weights. |
| **4 (Lowest)** | **Knowledge** | Hybrid Episodic DB + Modular Domain LoRA adapters (`lora_domain_*`, `lora_habits`) | Combines short-term factual recall with long-term consolidated procedural and domain knowledge. |

### Key Architectural Advantages
- **Partial Updatability:** Tightening Layer 2 security policies or updating Layer 4 technical knowledge requires zero retraining of the base model or Layer 3 personality.
- **Edge & Personal Scalability:** A compact shared base model can run locally or on a personal dev server while modular adapters (tens of megabytes each) are swapped dynamically.

---

## 3. Parallel Execution, Hierarchical Veto, and Two-Phase Commit

### 3.1 Speculative Execution with Watchdog Preemption
Instead of blocking lower layers behind sequential checks, Somna dispatches all layers concurrently when a user request arrives:
- **Optimistic Fast Path (Layers 3 & 4):** Immediately retrieves episodic context, loads the routed adapters, begins drafting the response, and prepares candidate tool-call payloads.
- **Watchdog Path (Layers 1 & 2):** Simultaneously inspects the incoming prompt, tool intent, and streaming output chunks.
- **Hierarchical Interrupt (Veto):** If Layer 1 or Layer 2 detects a violation (e.g., prompt injection, unauthorized tool target, or unsafe output), it emits a `VetoSignal` that immediately cancels downstream tasks and purges buffered output.

For the ~95% of benign daily interactions, the user experiences near-zero guardrail latency.

### 3.2 Protecting Real-World Side Effects: Two-Phase Commit
Text generation can be discarded from a buffer if vetoed; real-world side effects cannot. Somna enforces a strict **Two-Phase Commit (2PC)** boundary for all mutating tools:
1. **Phase 1 — Staging (Parallel):** Lower layers may read safe context and construct an `ActionDraft` (tool name, validated arguments, dry-run diff, blast-radius metadata). No external mutation occurs.
2. **Phase 2 — Commit (Gated):** The `TwoPhaseCommitBroker` executes the action *only* after receiving explicit clearance (or absence of veto) from both Layer 1 (Safety) and Layer 2 (Security). If any veto arrives before commit, the draft is aborted and logged.

---

## 4. Hardware Reality: Respecting the Memory Wall

Autoregressive LLM inference is overwhelmingly **memory-bandwidth bound**. Moving tens of gigabytes of weights across VRAM for every token dominates energy and latency.

### 4.1 Shared Backbone + Multi-Adapter
Running four separate large models concurrently on a single GPU would cause severe VRAM bandwidth contention, defeating the latency benefit of parallelism. Somna solves this via two mechanisms:
1. **Shared Backbone:** A single quantized/FP16 base model resides in VRAM. Personality and Knowledge layers attach as lightweight LoRA adapters ($r \in \{8, 16\}$, typically 20–150 MB) sharing the same base weight fetch.
2. **Heterogeneous Watchdog Offloading:** Safety and Security watchdogs run either as tiny classifier heads over shared hidden states or as compact dedicated models on **separate hardware units** (CPU / NPU / lightweight secondary GPU) with independent memory buses.

### 4.2 Bandwidth Economics of Early Veto
Under memory-bandwidth constraints, discarding a vetoed speculative draft is computationally cheap—and **net bandwidth-positive** whenever the veto triggers early (during intent classification or within the first 1–2 tokens), preventing hundreds of wasted autoregressive weight fetches.

---

## 5. Hybrid Memory & Sleep Consolidation

Updating neural weights on every chat turn is impractical due to backpropagation cost, noise ingestion (jokes, typos, transient experiments), and **Catastrophic Forgetting**. Somna mirrors the biological **Hippocampus–Neocortex** complementary learning system:

### 5.1 Daytime Phase (Episodic Memory — Hippocampus)
- Interactions, facts, and user corrections are written immediately to a structured **Episodic Memory Store** (SQLite + lightweight embeddings).
- **Properties:** Low latency, zero training cost, trivially editable or deletable if a fact is wrong or retracted.

### 5.2 Nighttime Phase (Sleep Consolidation — Neocortex)
When the system is idle (or manually triggered), Somna runs a four-stage consolidation pipeline:

1. **Sleep Staging (Curation & Synthesis):**
   - Filters conversational filler, typos, jokes, and unconfirmed hypotheses using heuristic rules + a lightweight judge model.
   - Synthesizes verified logs into dense `Instruction / Input / Output` training pairs.
   - Runs **Contradiction Detection** against existing episodic facts; superseded preferences are marked `deprecated` so stale behavior is never reinforced.

2. **Anti-Catastrophic Forgetting Strategy:**
   - **Experience Replay:** Each consolidation batch mixes ~70% curated historical replay samples with ~30% new verified daily samples, preserving the prior weight distribution.
   - **Modular Domain Routing:** Instead of one monolithic adapter, weights are partitioned by domain (e.g., `lora_personality.safetensors`, `lora_domain_tech.safetensors`, `lora_habits.safetensors`). Overfitting or regression in one domain cannot corrupt others.
   - **Conservative Optimization + Anchor Regularization:** Incremental updates use low learning rates ($1\times10^{-5}$ to $5\times10^{-5}$), 1–2 epochs, and an L2 Anchor / Elastic Weight Consolidation (EWC) penalty toward the previous checkpoint:
     $$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{task}}(\theta) + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_i^{\text{prev}})^2$$

3. **Snapshot, Eval, and Atomic Rollback:**
   - Adapters are treated as immutable, versioned artifacts (`lora_v1.safetensors` → `lora_v2.safetensors`) tracked by cryptographic checksum.
   - Before mounting `v2`, an **Automated Regression Suite** (10–30 curated benchmark prompts) verifies: (a) core historical memory retention, (b) newly consolidated knowledge acquisition, and (c) personality & instruction-following stability.
   - **Commit or Rollback:** If evaluation meets the threshold, `v2` is atomically hot-swapped into the active registry. Otherwise, `v2` is quarantined and `v1` remains active.

---

## 6. Distributed Dev-First Deployment Model

Because personal workstations often lack high-VRAM NVIDIA GPUs, Somna decouples **always-on inference/orchestration** from **periodic GPU sleep training**:
- **Always-On Runtime (Dev Server / Personal Node):** Runs the lightweight orchestrator, Watchdogs, Episodic Store, and Adapter Registry.
- **Elastic Sleep Worker (Google Colab GPU / Remote CUDA Node):** Pulls a self-contained sleep bundle (curated replay dataset + base adapter checkpoint), executes QLoRA/PEFT consolidation + regression evaluation on T4/L4/A100 GPUs, and publishes the signed candidate adapter back to the runtime node.

---

## 7. Conclusion

Somna reframes the personal AI agent from a stateless prompt-wrapped chatbot into a resilient, hardware-aware cognitive system. By uniting layered separation, parallel watchdog vetoing, two-phase tool commits, and disciplined sleep consolidation, Somna provides a practical engineering path toward an agent that genuinely learns its user over time without sacrificing speed, safety, or stability.
