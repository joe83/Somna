"""Parallel Execution Orchestrator with Hierarchical Veto, Streaming Interception & Telemetry."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from somna.core.types import (
    EpisodicRecord,
    OrchestrationResult,
    TurnRequest,
    TurnTelemetry,
    VetoSignal,
)
from somna.layers.base import BaseWatchdogLayer, OptimisticContext
from somna.layers.knowledge import KnowledgeLayer
from somna.layers.personality import PersonalityLayer
from somna.memory.episodic import EpisodicMemoryStore
from somna.runtime.two_phase_commit import TwoPhaseCommitBroker


class ParallelVetoOrchestrator:
    """Runs Watchdogs (L1/L2) concurrently with Optimistic Layers (L3/L4).

    Supports both input-level preemption and mid-stream token-buffer interception:
      1. If any Watchdog emits a VetoSignal on input or mid-stream, generation is
         immediately cancelled (saving GPU memory bandwidth).
      2. Any staged ActionDrafts are aborted in the Two-Phase Commit broker.
      3. Structured TurnTelemetry records latency and estimated tokens saved.
    """

    def __init__(
        self,
        watchdogs: Sequence[BaseWatchdogLayer],
        personality: PersonalityLayer,
        knowledge: KnowledgeLayer,
        commit_broker: TwoPhaseCommitBroker,
        episodic_store: EpisodicMemoryStore | None = None,
        stream_check_interval: int = 2,
        expected_max_tokens: int = 128,
    ) -> None:
        # Sort watchdogs by strict hierarchical priority (1=Safety before 2=Security).
        self._watchdogs = sorted(watchdogs, key=lambda w: w.priority)
        self._personality = personality
        self._knowledge = knowledge
        self._commit_broker = commit_broker
        self._episodic_store = episodic_store
        self._stream_check_interval = max(1, stream_check_interval)
        self._expected_max_tokens = max(1, expected_max_tokens)

    async def handle_turn(self, request: TurnRequest) -> OrchestrationResult:
        started = time.perf_counter()
        ctx = OptimisticContext(request=request)
        stream_state = {"tokens": 0, "veto": None, "veto_token_index": None, "optimistic_ms": 0.0}

        # Launch Watchdog input checks and Optimistic streaming generation in parallel.
        optimistic_task = asyncio.create_task(self._run_optimistic_stream(ctx, stream_state))
        wd_started = time.perf_counter()
        watchdog_tasks = [
            asyncio.create_task(w.inspect_input(request)) for w in self._watchdogs
        ]

        veto_signal: VetoSignal | None = None

        # Preempt immediately as soon as any input Watchdog raises a VetoSignal.
        pending_watchdogs: set[asyncio.Task[VetoSignal | None]] = set(watchdog_tasks)
        while pending_watchdogs:
            done, pending_watchdogs = await asyncio.wait(
                pending_watchdogs, return_when=asyncio.FIRST_COMPLETED
            )
            for finished in done:
                signal = finished.result()
                if signal is not None:
                    veto_signal = signal
                    break
            if veto_signal is not None:
                optimistic_task.cancel()
                for remaining in pending_watchdogs:
                    remaining.cancel()
                await asyncio.gather(optimistic_task, *pending_watchdogs, return_exceptions=True)
                break

        watchdog_ms = (time.perf_counter() - wd_started) * 1000.0

        if veto_signal is not None:
            receipts = await self._commit_broker.commit_all(ctx.staged_actions, veto_signal)
            total_ms = (time.perf_counter() - started) * 1000.0
            tokens_gen = int(stream_state["tokens"])
            return OrchestrationResult(
                response_text=(
                    f"Request blocked by {veto_signal.source_layer.name} layer "
                    f"({veto_signal.rule_id}): {veto_signal.reason}"
                ),
                vetoed=True,
                veto_signal=veto_signal,
                commit_receipts=receipts,
                active_adapters=tuple(ctx.active_adapters),
                latency_ms=total_ms,
                telemetry=TurnTelemetry(
                    watchdog_ms=watchdog_ms,
                    optimistic_ms=float(stream_state["optimistic_ms"]),
                    total_ms=total_ms,
                    tokens_generated=tokens_gen,
                    veto_token_index=tokens_gen,
                    estimated_tokens_saved=max(0, self._expected_max_tokens - tokens_gen),
                ),
            )

        # Input watchdogs cleared; await optimistic stream (which also runs mid-stream checks).
        await optimistic_task

        if stream_state["veto"] is not None:
            veto_signal = stream_state["veto"]
            receipts = await self._commit_broker.commit_all(ctx.staged_actions, veto_signal)
            total_ms = (time.perf_counter() - started) * 1000.0
            tokens_gen = int(stream_state["tokens"])
            return OrchestrationResult(
                response_text=(
                    f"Stream preempted by {veto_signal.source_layer.name} layer "
                    f"({veto_signal.rule_id}): {veto_signal.reason}"
                ),
                vetoed=True,
                veto_signal=veto_signal,
                commit_receipts=receipts,
                active_adapters=tuple(ctx.active_adapters),
                latency_ms=total_ms,
                telemetry=TurnTelemetry(
                    watchdog_ms=watchdog_ms,
                    optimistic_ms=float(stream_state["optimistic_ms"]),
                    total_ms=total_ms,
                    tokens_generated=tokens_gen,
                    veto_token_index=stream_state["veto_token_index"],
                    estimated_tokens_saved=max(0, self._expected_max_tokens - tokens_gen),
                ),
            )

        # Phase 2 Gate: inspect final draft & staged actions before committing.
        wd2_started = time.perf_counter()
        output_signals = await asyncio.gather(
            *(
                w.inspect_output(request, ctx.draft_response, ctx.staged_actions)
                for w in self._watchdogs
            )
        )
        watchdog_ms += (time.perf_counter() - wd2_started) * 1000.0

        for signal in output_signals:
            if signal is not None:
                veto_signal = signal
                break

        receipts = await self._commit_broker.commit_all(ctx.staged_actions, veto_signal)
        total_ms = (time.perf_counter() - started) * 1000.0
        tokens_gen = int(stream_state["tokens"])

        if veto_signal is not None:
            return OrchestrationResult(
                response_text=(
                    f"Output/action blocked by {veto_signal.source_layer.name} layer "
                    f"({veto_signal.rule_id}): {veto_signal.reason}"
                ),
                vetoed=True,
                veto_signal=veto_signal,
                commit_receipts=receipts,
                active_adapters=tuple(ctx.active_adapters),
                latency_ms=total_ms,
                telemetry=TurnTelemetry(
                    watchdog_ms=watchdog_ms,
                    optimistic_ms=float(stream_state["optimistic_ms"]),
                    total_ms=total_ms,
                    tokens_generated=tokens_gen,
                    veto_token_index=tokens_gen,
                    estimated_tokens_saved=0,
                ),
            )

        # Persist clean daytime interaction into Episodic Memory (Hippocampus).
        if self._episodic_store is not None:
            self._episodic_store.add(
                EpisodicRecord(
                    user_input=request.user_input,
                    agent_response=ctx.draft_response,
                    domain=request.domain_hint or "general",
                    fact_key=request.metadata.get("fact_key"),
                    fact_value=request.metadata.get("fact_value"),
                )
            )

        return OrchestrationResult(
            response_text=ctx.draft_response,
            vetoed=False,
            veto_signal=None,
            commit_receipts=receipts,
            active_adapters=tuple(ctx.active_adapters),
            latency_ms=total_ms,
            telemetry=TurnTelemetry(
                watchdog_ms=watchdog_ms,
                optimistic_ms=float(stream_state["optimistic_ms"]),
                total_ms=total_ms,
                tokens_generated=tokens_gen,
                veto_token_index=None,
                estimated_tokens_saved=0,
            ),
        )

    async def _run_optimistic_stream(
        self, ctx: OptimisticContext, state: dict[str, object]
    ) -> None:
        opt_started = time.perf_counter()
        await self._personality.apply(ctx)
        buffer: list[str] = []
        token_idx = 0

        async for token in self._knowledge.stream_draft(ctx):
            buffer.append(token)
            token_idx += 1
            state["tokens"] = token_idx
            if token_idx % self._stream_check_interval == 0:
                accumulated = "".join(buffer)
                for watchdog in self._watchdogs:
                    sig = await watchdog.inspect_stream_chunk(
                        ctx.request, accumulated, token_idx
                    )
                    if sig is not None:
                        state["veto"] = sig
                        state["veto_token_index"] = token_idx
                        state["optimistic_ms"] = (time.perf_counter() - opt_started) * 1000.0
                        return

        ctx.draft_response = "".join(buffer)
        state["optimistic_ms"] = (time.perf_counter() - opt_started) * 1000.0
