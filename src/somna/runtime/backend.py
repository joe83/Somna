"""Pluggable Shared-Backbone + Multi-Adapter model backend protocol (sync & streaming)."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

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
        """Generate a complete response using a shared base model and lightweight LoRA adapters."""

    async def generate_stream(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> AsyncIterator[str]:
        """Stream tokens incrementally so Watchdogs can preempt mid-generation."""
        full_text = await self.generate(prompt, adapters, episodic_context, persona_style)
        for token in full_text.split(" "):
            yield token + " "


class MockModelBackend(ModelBackend):
    """Deterministic, zero-GPU backend for local development and automated tests."""

    def __init__(
        self,
        simulated_delay_ms: float = 5.0,
        per_token_delay_ms: float = 0.0,
        scripted_response: str | None = None,
    ) -> None:
        self._delay_s = simulated_delay_ms / 1000.0
        self._per_token_delay_s = per_token_delay_ms / 1000.0
        self._scripted_response = scripted_response

    def _compose_text(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> str:
        if self._scripted_response is not None:
            return self._scripted_response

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

    async def generate(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> str:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return self._compose_text(prompt, adapters, episodic_context, persona_style)

    async def generate_stream(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> AsyncIterator[str]:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        text = self._compose_text(prompt, adapters, episodic_context, persona_style)
        words = text.split(" ")
        for idx, word in enumerate(words):
            if self._per_token_delay_s > 0:
                await asyncio.sleep(self._per_token_delay_s)
            yield word if idx == len(words) - 1 else word + " "
