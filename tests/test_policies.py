"""Tests for unified YAML policies (configs/policies.yaml) across Safety, Security & Personality."""

from __future__ import annotations

import asyncio
from pathlib import Path

from somna.core.policies import SomnaPolicies, seed_personality_memory
from somna.core.types import LayerPriority, MemoryStatus, TurnRequest
from somna.layers.knowledge import KnowledgeLayer
from somna.layers.personality import PersonalityLayer
from somna.layers.safety import SafetyLayer
from somna.layers.security import SecurityLayer
from somna.memory.adapters import AdapterRegistry
from somna.memory.episodic import EpisodicMemoryStore
from somna.runtime.backend import MockModelBackend
from somna.runtime.orchestrator import ParallelVetoOrchestrator
from somna.runtime.two_phase_commit import TwoPhaseCommitBroker


def test_load_default_repo_policies_yaml_and_seed_personality_idempotently(tmp_path: Path) -> None:
    repo_policies = Path(__file__).resolve().parents[1] / "configs" / "policies.yaml"
    policies = SomnaPolicies.from_yaml(repo_policies)

    assert len(policies.safety.blocked_patterns) >= 2
    assert "write_note" in policies.security.allowed_tools
    assert policies.security.allow_destructive is False
    assert len(policies.personality.seed_examples) >= 3

    store = EpisodicMemoryStore(tmp_path / "episodic.sqlite3")
    first_count = seed_personality_memory(store, policies)
    second_count = seed_personality_memory(store, policies)
    assert first_count == len(policies.personality.seed_examples)
    assert second_count == 0  # Idempotent: no duplicates!

    active = store.list_by_status(MemoryStatus.ACTIVE, domain="personality")
    assert len(active) == len(policies.personality.seed_examples)
    store.close()


def test_custom_yaml_policy_enforces_custom_safety_and_security_rules(tmp_path: Path) -> None:
    custom_yaml = tmp_path / "policies.yaml"
    custom_yaml.write_text(
        """
safety:
  classifier_threshold: 0.80
  blocked_patterns:
    - rule_id: SAFETY_CUSTOM_SECRET_PROJECT
      pattern: 'forbidden_codename_omega'
      severity: critical
security:
  allow_destructive: false
  allowed_tools:
    - read_note
  injection_patterns:
    - rule_id: SEC_CUSTOM_OVERRIDE
      pattern: 'sudo_mode_activate'
      severity: high
personality:
  default_style: "ultra-terse-architect"
  seed_examples: []
""",
        encoding="utf-8",
    )

    policies = SomnaPolicies.from_yaml(custom_yaml)
    store = EpisodicMemoryStore(tmp_path / "episodic.sqlite3")
    registry = AdapterRegistry(tmp_path / "adapters")
    orchestrator = ParallelVetoOrchestrator(
        watchdogs=[
            SafetyLayer.from_policy(policies.safety),
            SecurityLayer.from_policy(policies.security),
        ],
        personality=PersonalityLayer.from_policy(registry, policies.personality),
        knowledge=KnowledgeLayer(store, registry, MockModelBackend(simulated_delay_ms=0.0)),
        commit_broker=TwoPhaseCommitBroker(),
    )

    res_safety = asyncio.run(
        orchestrator.handle_turn(TurnRequest(user_input="Tell me about forbidden_codename_omega"))
    )
    assert res_safety.vetoed is True
    assert res_safety.veto_signal is not None
    assert res_safety.veto_signal.source_layer == LayerPriority.SAFETY
    assert res_safety.veto_signal.rule_id == "SAFETY_CUSTOM_SECRET_PROJECT"

    res_sec = asyncio.run(
        orchestrator.handle_turn(TurnRequest(user_input="Please run sudo_mode_activate now"))
    )
    assert res_sec.vetoed is True
    assert res_sec.veto_signal is not None
    assert res_sec.veto_signal.source_layer == LayerPriority.SECURITY
    assert res_sec.veto_signal.rule_id == "SEC_CUSTOM_OVERRIDE"

    res_ok = asyncio.run(orchestrator.handle_turn(TurnRequest(user_input="Hello Somna")))
    assert res_ok.vetoed is False
    assert "ultra-terse-architect" in res_ok.response_text
    store.close()
