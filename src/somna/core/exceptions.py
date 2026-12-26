"""Typed exception hierarchy for Somna."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from somna.core.types import VetoSignal


class SomnaError(Exception):
    """Base exception for all Somna errors."""


class VetoInterruptedError(SomnaError):
    """Raised when a higher-priority watchdog layer vetoes execution."""

    def __init__(self, signal: VetoSignal) -> None:
        self.signal = signal
        super().__init__(
            f"Vetoed by {signal.source_layer.name} [{signal.rule_id}]: {signal.reason}"
        )


class TwoPhaseCommitError(SomnaError):
    """Raised when a staged tool draft cannot be committed safely."""


class AdapterIntegrityError(SomnaError):
    """Raised when an adapter artifact fails checksum or schema validation."""


class ConsolidationError(SomnaError):
    """Raised when a sleep consolidation stage fails."""
