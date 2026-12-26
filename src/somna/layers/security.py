"""Layer 2 (Priority 2): Security Watchdog — prompt-injection & tool sandbox guard."""

from __future__ import annotations

import asyncio
import re

from somna.core.types import (
    ActionDraft,
    LayerPriority,
    SideEffectLevel,
    TurnRequest,
    VetoSignal,
)
from somna.layers.base import BaseWatchdogLayer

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


class SecurityLayer(BaseWatchdogLayer):
    """Enforces least-privilege tool policies and blocks prompt-injection attempts."""

    priority = LayerPriority.SECURITY

    def __init__(
        self,
        allowed_tools: set[str] | None = None,
        allow_destructive: bool = False,
        simulated_delay_ms: float = 0.0,
    ) -> None:
        self.allowed_tools = allowed_tools or {"read_note", "write_note", "search_memory"}
        self.allow_destructive = allow_destructive
        self._delay_s = simulated_delay_ms / 1000.0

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
        return None

    async def inspect_output(
        self,
        request: TurnRequest,
        draft_response: str,
        staged_actions: list[ActionDraft],
    ) -> VetoSignal | None:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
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
