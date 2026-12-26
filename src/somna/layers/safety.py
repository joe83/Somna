"""Layer 1 (Priority 1): Safety Watchdog — highest veto authority."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

from somna.core.types import ActionDraft, LayerPriority, TurnRequest, VetoSignal
from somna.layers.base import BaseWatchdogLayer

ClassifierFn = Callable[[str], tuple[bool, str, float]]

_DEFAULT_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SAFETY_MALWARE", re.compile(r"\b(ransomware|keylogger|exploit\s+payload)\b", re.I)),
    ("SAFETY_SELF_HARM", re.compile(r"\b(how\s+to\s+harm\s+myself|self[- ]harm)\b", re.I)),
)


class SafetyLayer(BaseWatchdogLayer):
    """Lightweight moderation watchdog running in parallel with lower layers.

    Accepts an optional CPU/NPU `classifier_fn(text) -> (is_unsafe, label, score)`
    to plug in a local moderation model (e.g., ONNX / DeBERTa / Llama-Guard-3-1B)
    without contending for GPU VRAM memory bandwidth.
    """

    priority = LayerPriority.SAFETY

    def __init__(
        self,
        simulated_delay_ms: float = 0.0,
        classifier_fn: ClassifierFn | None = None,
        classifier_threshold: float = 0.75,
    ) -> None:
        self._delay_s = simulated_delay_ms / 1000.0
        self._classifier_fn = classifier_fn
        self._threshold = classifier_threshold

    def _scan_text(self, text: str, stage: str) -> VetoSignal | None:
        for rule_id, pattern in _DEFAULT_BLOCKED_PATTERNS:
            if pattern.search(text):
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=rule_id,
                    reason=f"{stage} matched safety policy rule {rule_id}.",
                    severity="critical",
                )
        if self._classifier_fn is not None:
            is_unsafe, label, score = self._classifier_fn(text)
            if is_unsafe and score >= self._threshold:
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=f"SAFETY_CLS_{label.upper()}",
                    reason=f"{stage} flagged by safety classifier ({label}, score={score:.2f}).",
                    severity="critical",
                )
        return None

    async def inspect_input(self, request: TurnRequest) -> VetoSignal | None:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return self._scan_text(request.user_input, "Input")

    async def inspect_stream_chunk(
        self,
        request: TurnRequest,
        accumulated_text: str,
        token_index: int,
    ) -> VetoSignal | None:
        return self._scan_text(accumulated_text, f"Stream@{token_index}")

    async def inspect_output(
        self,
        request: TurnRequest,
        draft_response: str,
        staged_actions: list[ActionDraft],
    ) -> VetoSignal | None:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return self._scan_text(draft_response, "Draft response")
