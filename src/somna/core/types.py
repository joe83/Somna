"""Immutable core domain types shared across all Somna modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum, StrEnum
from typing import Any
from uuid import uuid4


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class LayerPriority(IntEnum):
    """Strict hierarchical priority: lower integer = higher authority."""

    SAFETY = 1
    SECURITY = 2
    PERSONALITY = 3
    KNOWLEDGE = 4


class SideEffectLevel(StrEnum):
    """Blast-radius classification for staged tool calls."""

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    DESTRUCTIVE = "destructive"


class MemoryStatus(StrEnum):
    """Lifecycle state of an episodic memory record."""

    ACTIVE = "active"
    NOISE = "noise"
    DEPRECATED = "deprecated"
    CONSOLIDATED = "consolidated"


class AdapterStatus(StrEnum):
    """Lifecycle state of a versioned LoRA adapter."""

    CANDIDATE = "candidate"
    ACTIVE = "active"
    ARCHIVED = "archived"
    QUARANTINED = "quarantined"


@dataclass(frozen=True)
class TurnRequest:
    """Incoming user request entering the Parallel Veto Orchestrator."""

    user_input: str
    session_id: str = field(default_factory=lambda: uuid4().hex[:12])
    domain_hint: str = "general"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class VetoSignal:
    """Interrupt emitted by Layer 1 (Safety) or Layer 2 (Security)."""

    source_layer: LayerPriority
    reason: str
    rule_id: str
    severity: str = "high"
    timestamp: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class ActionDraft:
    """Phase-1 staged tool call prepared optimistically before Watchdog clearance."""

    tool_name: str
    arguments: dict[str, Any]
    side_effect_level: SideEffectLevel
    summary: str
    draft_id: str = field(default_factory=lambda: uuid4().hex[:12])
    confirmation_token: str | None = None


@dataclass(frozen=True)
class TurnTelemetry:
    """Latency and memory-wall bandwidth-savings telemetry for one turn."""

    watchdog_ms: float = 0.0
    optimistic_ms: float = 0.0
    total_ms: float = 0.0
    tokens_generated: int = 0
    veto_token_index: int | None = None
    estimated_tokens_saved: int = 0


@dataclass(frozen=True)
class CommitReceipt:
    """Outcome of Phase-2 Two-Phase Commit evaluation."""

    draft_id: str
    tool_name: str
    committed: bool
    result: Any = None
    abort_reason: str | None = None
    timestamp: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class OrchestrationResult:
    """Final output returned to the user after parallel execution and gating."""

    response_text: str
    vetoed: bool = False
    veto_signal: VetoSignal | None = None
    commit_receipts: tuple[CommitReceipt, ...] = ()
    active_adapters: tuple[str, ...] = ()
    latency_ms: float = 0.0
    telemetry: TurnTelemetry | None = None


@dataclass(frozen=True)
class EpisodicRecord:
    """Short-term daytime interaction record stored in SQLite."""

    user_input: str
    agent_response: str
    domain: str = "general"
    fact_key: str | None = None
    fact_value: str | None = None
    confidence: float = 1.0
    status: MemoryStatus = MemoryStatus.ACTIVE
    record_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class TrainingSample:
    """Structured Instruction/Input/Output sample for sleep consolidation."""

    instruction: str
    input_text: str
    output_text: str
    domain: str
    source: str  # "new" | "replay"
    record_id: str


@dataclass(frozen=True)
class AdapterMetadata:
    """Versioned LoRA adapter entry tracked by the Adapter Registry."""

    domain: str
    version: str
    file_name: str
    sha256: str
    base_model: str
    rank: int
    eval_score: float
    status: AdapterStatus = AdapterStatus.CANDIDATE
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True)
class ConsolidationReport:
    """End-to-end summary of one Sleep Consolidation cycle."""

    domain: str
    bundle_id: str
    new_samples: int
    replay_samples: int
    candidate_version: str | None
    eval_score: float
    promoted: bool
    reason: str
    timestamp: datetime = field(default_factory=utc_now)
