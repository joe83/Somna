"""Core domain models, configuration, and exceptions for Somna."""

from somna.core.config import SomnaConfig
from somna.core.exceptions import (
    AdapterIntegrityError,
    ConsolidationError,
    SomnaError,
    TwoPhaseCommitError,
    VetoInterruptedError,
)
from somna.core.types import (
    ActionDraft,
    AdapterMetadata,
    AdapterStatus,
    CommitReceipt,
    ConsolidationReport,
    EpisodicRecord,
    LayerPriority,
    MemoryStatus,
    OrchestrationResult,
    SideEffectLevel,
    TrainingSample,
    TurnRequest,
    TurnTelemetry,
    VetoSignal,
)

__all__ = [
    "ActionDraft",
    "AdapterIntegrityError",
    "AdapterMetadata",
    "AdapterStatus",
    "CommitReceipt",
    "ConsolidationError",
    "ConsolidationReport",
    "EpisodicRecord",
    "LayerPriority",
    "MemoryStatus",
    "OrchestrationResult",
    "SideEffectLevel",
    "SomnaConfig",
    "SomnaError",
    "TrainingSample",
    "TurnRequest",
    "TurnTelemetry",
    "TwoPhaseCommitError",
    "VetoInterruptedError",
    "VetoSignal",
]
