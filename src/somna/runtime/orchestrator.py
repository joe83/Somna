"""Parallel Execution Orchestrator with Hierarchical Veto / Preemption."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from somna.core.types import (
    EpisodicRecord,
    OrchestrationResult,
    TurnRequest,
    VetoSignal,
)
from somna.layers.base import BaseWatchdogLayer, OptimisticContext
from somna.layers.knowledge import KnowledgeLayer
from somna.layers.personality import PersonalityLayer
from somna.memory.episodic import EpisodicMemoryStore
from somna.runtime.two_phase_commit import TwoPhaseCommitBroker


class ParallelVetoOrchestrator:
    """Runs Watchdogs (L1/L2) concurrently with Optimistic Layers (L3/L4).

    If any Watchdog emits a VetoSignal:
      1. The optimistic task is immediately cancelled (saving GPU memory bandwidth).
      2. Any staged ActionDrafts are aborted in the Two-Phase Commit broker.
      3. No unsafe output is returned to the caller.
    """

    def __init__(
        self,
        watchdogs: Sequence[BaseWatchdogLayer],
        personality: PersonalityLayer,
        knowledge: KnowledgeLayer,
        commit_broker: TwoPhaseCommitBroker,
        episodic_store: EpisodicMemoryStore | None = None,
    ) -> None:
        # Sort watchdogs by strict hierarchical priority (1=Safety before 2=Security).
        self._watchdogs = sorted(watchdogs, key=lambda w: w.priority)
        self._personality = personality
        self._knowledge = knowledge
        self._commit_broker = commit_broker
        self._episodic_store = episodic_store

    async def handle_turn(self, request: TurnRequest) -> OrchestrationResult:
        started = time.perf_counter()
        ctx = OptimisticContext(request=request)

        # Launch Watchdog input checks and Optimistic generation in parallel.
        optimistic_task = asyncio.create_task(self._run_optimistic_path(ctx))
        watchdog_tasks = [
            asyncio.create_task(w.inspect_input(request)) for w in self._watchdogs
        ]

        veto_signal: VetoSignal | None = None

        # Preempt immediately as soon as any Watchdog raises a VetoSignal.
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
                # Immediately cancel optimistic execution and remaining watchdogs.
                optimistic_task.cancel()
                for remaining in pending_watchdogs:
                    remaining.cancel()
                await asyncio.gather(optimistic_task, *pending_watchdogs, return_exceptions=True)
                break

        if veto_signal is not None:
            receipts = await self._commit_broker.commit_all(ctx.staged_actions, veto_signal)
            return OrchestrationResult(
                response_text=(
                    f"Request blocked by {veto_signal.source_layer.name} layer "
                    f"({veto_signal.rule_id}): {veto_signal.reason}"
                ),
                vetoed=True,
                veto_signal=veto_signal,
                commit_receipts=receipts,
                active_adapters=tuple(ctx.active_adapters),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        # Wait for optimistic draft to complete now that input watchdogs cleared.
        await optimistic_task

        # Phase 2 Gate: inspect generated draft & staged actions before committing.
        output_signals = await asyncio.gather(
            *(
                w.inspect_output(request, ctx.draft_response, ctx.staged_actions)
                for w in self._watchdogs
            )
        )
        for signal in output_signals:
            if signal is not None:
                veto_signal = signal
                break

        receipts = await self._commit_broker.commit_all(ctx.staged_actions, veto_signal)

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
                latency_ms=(time.perf_counter() - started) * 1000.0,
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
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    async def _run_optimistic_path(self, ctx: OptimisticContext) -> None:
        await self._personality.apply(ctx)
        await self._knowledge.prepare_and_draft(ctx)
