"""Two-Phase Commit (2PC) Broker preventing unvetted real-world side effects."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from somna.core.exceptions import TwoPhaseCommitError
from somna.core.types import ActionDraft, CommitReceipt, SideEffectLevel, VetoSignal

ToolHandler = Callable[[dict[str, Any]], Any]


class TwoPhaseCommitBroker:
    """Separates Phase-1 action staging from Phase-2 final execution.

    Lower layers may prepare ActionDrafts optimistically in parallel, but no tool
    handler is ever invoked until both Layer 1 (Safety) and Layer 2 (Security)
    have cleared the turn with zero VetoSignals. Destructive tools additionally
    require an explicit confirmation token as defense-in-depth.
    """

    def __init__(self, confirmation_validator: Callable[[str], bool] | None = None) -> None:
        self._tools: dict[str, ToolHandler] = {}
        self._confirmation_validator = confirmation_validator

    def register_tool(self, name: str, handler: ToolHandler) -> None:
        """Register a sandboxed tool handler."""
        self._tools[name] = handler

    async def commit_all(
        self,
        drafts: list[ActionDraft],
        veto_signal: VetoSignal | None,
    ) -> tuple[CommitReceipt, ...]:
        """Commit staged drafts only if veto_signal is None; otherwise abort all."""
        if not drafts:
            return ()

        if veto_signal is not None:
            return tuple(
                CommitReceipt(
                    draft_id=d.draft_id,
                    tool_name=d.tool_name,
                    committed=False,
                    abort_reason=(
                        f"Aborted by {veto_signal.source_layer.name} "
                        f"[{veto_signal.rule_id}]: {veto_signal.reason}"
                    ),
                )
                for d in drafts
            )

        receipts: list[CommitReceipt] = []
        for draft in drafts:
            if draft.side_effect_level == SideEffectLevel.DESTRUCTIVE:
                token = draft.confirmation_token
                valid = bool(token) and (
                    self._confirmation_validator(token)
                    if self._confirmation_validator is not None
                    else True
                )
                if not valid:
                    receipts.append(
                        CommitReceipt(
                            draft_id=draft.draft_id,
                            tool_name=draft.tool_name,
                            committed=False,
                            abort_reason=(
                                "Destructive action requires explicit user confirmation_token."
                            ),
                        )
                    )
                    continue

            handler = self._tools.get(draft.tool_name)
            if handler is None:
                raise TwoPhaseCommitError(f"Unregistered tool: '{draft.tool_name}'")
            result = handler(draft.arguments)
            if inspect.isawaitable(result):
                result = await result
            receipts.append(
                CommitReceipt(
                    draft_id=draft.draft_id,
                    tool_name=draft.tool_name,
                    committed=True,
                    result=result,
                )
            )
        return tuple(receipts)
