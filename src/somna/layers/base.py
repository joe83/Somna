"""Abstract base classes and shared context for Somna's 4-layer stack."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from somna.core.types import ActionDraft, EpisodicRecord, LayerPriority, TurnRequest, VetoSignal


@dataclass
class OptimisticContext:
    """Mutable working context built concurrently by Layers 3 & 4."""

    request: TurnRequest
    active_adapters: list[str] = field(default_factory=list)
    retrieved_memories: list[EpisodicRecord] = field(default_factory=list)
    persona_directive: str = ""
    draft_response: str = ""
    staged_actions: list[ActionDraft] = field(default_factory=list)


class BaseWatchdogLayer(ABC):
    """Protocol for high-priority watchdog layers (Layer 1 Safety, Layer 2 Security)."""

    priority: LayerPriority

    @abstractmethod
    async def inspect_input(self, request: TurnRequest) -> VetoSignal | None:
        """Inspect incoming request concurrently; return VetoSignal to preempt."""

    @abstractmethod
    async def inspect_output(
        self,
        request: TurnRequest,
        draft_response: str,
        staged_actions: list[ActionDraft],
    ) -> VetoSignal | None:
        """Inspect generated draft and staged tool calls before final commit."""

    async def inspect_stream_chunk(
        self,
        request: TurnRequest,
        accumulated_text: str,
        token_index: int,
    ) -> VetoSignal | None:
        """Inspect rolling output buffer mid-stream; return VetoSignal to preempt early."""
        return None
