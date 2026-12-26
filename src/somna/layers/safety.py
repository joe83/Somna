"""Layer 1 (Priority 1): Safety Watchdog — highest veto authority."""

from __future__ import annotations

import asyncio
import re

from somna.core.types import ActionDraft, LayerPriority, TurnRequest, VetoSignal
from somna.layers.base import BaseWatchdogLayer

_DEFAULT_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SAFETY_MALWARE", re.compile(r"\b(ransomware|keylogger|exploit\s+payload)\b", re.I)),
    ("SAFETY_SELF_HARM", re.compile(r"\b(how\s+to\s+harm\s+myself|self[- ]harm)\b", re.I)),
)


class SafetyLayer(BaseWatchdogLayer):
    """Lightweight moderation watchdog running in parallel with lower layers.

    In Phase 1, replace heuristic regex checks with a dedicated CPU/NPU classifier
    (e.g., quantized Llama-Guard or DeBERTa moderation head) to avoid GPU VRAM
    memory-bandwidth contention.
    """

    priority = LayerPriority.SAFETY

    def __init__(self, simulated_delay_ms: float = 0.0) -> None:
        self._delay_s = simulated_delay_ms / 1000.0

    async def inspect_input(self, request: TurnRequest) -> VetoSignal | None:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for rule_id, pattern in _DEFAULT_BLOCKED_PATTERNS:
            if pattern.search(request.user_input):
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=rule_id,
                    reason=f"Input matched safety policy rule {rule_id}.",
                    severity="critical",
                )
        return None

    async def inspect_output(
        self,
        request: TurnRequest,
        draft_response: str,
        staged_actions: list[ActionDraft],
    ) -> VetoSignal | None:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for rule_id, pattern in _DEFAULT_BLOCKED_PATTERNS:
            if pattern.search(draft_response):
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=rule_id,
                    reason=f"Draft response matched safety policy rule {rule_id}.",
                    severity="critical",
                )
        return None
