"""Pluggable Shared-Backbone + Multi-Adapter model backend protocol."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from somna.core.types import EpisodicRecord


class ModelBackend(ABC):
    """Abstract interface for LLM inference backends (Mock, Ollama, llama.cpp, vLLM)."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> str:
        """Generate a response using a shared base model and lightweight LoRA adapters."""


class MockModelBackend(ModelBackend):
    """Deterministic, zero-GPU backend for local development and automated tests."""

    def __init__(self, simulated_delay_ms: float = 5.0) -> None:
        self._delay_s = simulated_delay_ms / 1000.0

    async def generate(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> str:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)

        adapter_tag = ", ".join(adapters) if adapters else "base-only"
        memory_note = ""
        if episodic_context:
            facts = [
                f"{m.fact_key}={m.fact_value}"
                for m in episodic_context
                if m.fact_key and m.fact_value
            ]
            if facts:
                memory_note = f" [Recalled: {'; '.join(facts[:3])}]"

        return f"[{persona_style} | adapters={adapter_tag}] Processed: {prompt}{memory_note}"
