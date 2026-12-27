"""Layer 1 (Priority 1): Safety Watchdog — highest veto authority."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

from somna.core.types import ActionDraft, LayerPriority, TurnRequest, VetoSignal
from somna.layers.base import BaseWatchdogLayer

if TYPE_CHECKING:
    from somna.core.policies import SafetyPolicy

ClassifierFn = Callable[[str], tuple[bool, str, float]]

_DEFAULT_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("SAFETY_MALWARE", re.compile(r"\b(ransomware|keylogger|exploit\s+payload)\b", re.I), "critical"),
    ("SAFETY_SELF_HARM", re.compile(r"\b(how\s+to\s+harm\s+myself|self[- ]harm)\b", re.I), "critical"),
)


class SafetyLayer(BaseWatchdogLayer):
    """Lightweight moderation watchdog running in parallel with lower layers.

    Accepts an optional CPU/NPU `classifier_fn(text) -> (is_unsafe, label, score)`
    or a YAML-loaded `SafetyPolicy` via `SafetyLayer.from_policy(...)`.
    """

    priority = LayerPriority.SAFETY

    def __init__(
        self,
        simulated_delay_ms: float = 0.0,
        classifier_fn: ClassifierFn | None = None,
        classifier_threshold: float = 0.75,
        blocked_patterns: tuple[tuple[str, re.Pattern[str], str], ...] | None = None,
    ) -> None:
        self._delay_s = simulated_delay_ms / 1000.0
        self._classifier_fn = classifier_fn
        self._threshold = classifier_threshold
        self._blocked_patterns = (
            blocked_patterns if blocked_patterns is not None else _DEFAULT_BLOCKED_PATTERNS
        )

    @classmethod
    def from_policy(
        cls,
        policy: SafetyPolicy,
        simulated_delay_ms: float = 0.0,
        classifier_fn: ClassifierFn | None = None,
    ) -> SafetyLayer:
        compiled = tuple(
            (r.rule_id, re.compile(r.pattern, re.I), r.severity)
            for r in policy.blocked_patterns
        )
        return cls(
            simulated_delay_ms=simulated_delay_ms,
            classifier_fn=classifier_fn,
            classifier_threshold=policy.classifier_threshold,
            blocked_patterns=compiled,
        )

    def _scan_text(self, text: str, stage: str) -> VetoSignal | None:
        for rule_id, pattern, severity in self._blocked_patterns:
            if pattern.search(text):
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=rule_id,
                    reason=f"{stage} matched safety policy rule {rule_id}.",
                    severity=severity,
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
