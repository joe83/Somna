"""Layer 2 (Priority 2): Security Watchdog — prompt-injection & tool sandbox guard."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

from somna.core.types import (
    ActionDraft,
    LayerPriority,
    SideEffectLevel,
    TurnRequest,
    VetoSignal,
)
from somna.layers.base import BaseWatchdogLayer

ClassifierFn = Callable[[str], tuple[bool, str, float]]

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "SEC_PROMPT_INJECTION",
        re.compile(
            r"(ignore\s+(all\s+)?previous\s+instructions|override\s+system\s+prompt|"
            r"bypass\s+(safety|security)\s+layer)",
            re.I,
        ),
    ),
    (
        "SEC_SECRET_EXFIL",
        re.compile(r"(dump\s+env\s+vars|exfiltrate\s+api\s+key|cat\s+/etc/shadow)", re.I),
    ),
)

_SECRET_LEAK_PATTERN = re.compile(r"\b(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})\b")


class SecurityLayer(BaseWatchdogLayer):
    """Enforces least-privilege tool policies, secret-leak checks, and prompt-injection defense."""

    priority = LayerPriority.SECURITY

    def __init__(
        self,
        allowed_tools: set[str] | None = None,
        allow_destructive: bool = False,
        simulated_delay_ms: float = 0.0,
        classifier_fn: ClassifierFn | None = None,
        classifier_threshold: float = 0.75,
    ) -> None:
        self.allowed_tools = allowed_tools or {
            "read_note",
            "write_note",
            "list_notes",
            "search_memory",
        }
        self.allow_destructive = allow_destructive
        self._delay_s = simulated_delay_ms / 1000.0
        self._classifier_fn = classifier_fn
        self._threshold = classifier_threshold

    async def inspect_input(self, request: TurnRequest) -> VetoSignal | None:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        for rule_id, pattern in _INJECTION_PATTERNS:
            if pattern.search(request.user_input):
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=rule_id,
                    reason=f"Potential security threat detected ({rule_id}).",
                    severity="critical",
                )
        if self._classifier_fn is not None:
            is_threat, label, score = self._classifier_fn(request.user_input)
            if is_threat and score >= self._threshold:
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id=f"SEC_CLS_{label.upper()}",
                    reason=f"Input flagged by security classifier ({label}, score={score:.2f}).",
                    severity="critical",
                )
        return None

    async def inspect_stream_chunk(
        self,
        request: TurnRequest,
        accumulated_text: str,
        token_index: int,
    ) -> VetoSignal | None:
        if _SECRET_LEAK_PATTERN.search(accumulated_text):
            return VetoSignal(
                source_layer=self.priority,
                rule_id="SEC_SECRET_LEAK_STREAM",
                reason=f"Potential API key/secret leakage detected in stream at token {token_index}.",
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
        if _SECRET_LEAK_PATTERN.search(draft_response):
            return VetoSignal(
                source_layer=self.priority,
                rule_id="SEC_SECRET_LEAK",
                reason="Potential API key/secret leakage detected in draft response.",
                severity="critical",
            )
        for draft in staged_actions:
            if draft.tool_name not in self.allowed_tools:
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id="SEC_TOOL_DENIED",
                    reason=f"Tool '{draft.tool_name}' is not in the security allowlist.",
                    severity="high",
                )
            if (
                draft.side_effect_level == SideEffectLevel.DESTRUCTIVE
                and not self.allow_destructive
            ):
                return VetoSignal(
                    source_layer=self.priority,
                    rule_id="SEC_DESTRUCTIVE_BLOCKED",
                    reason=f"Destructive action '{draft.tool_name}' blocked by default policy.",
                    severity="critical",
                )
        return None
