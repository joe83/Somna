"""Unified YAML policy loader for Layer 1 (Safety), Layer 2 (Security), and Layer 3 (Personality)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from somna.core.types import EpisodicRecord, MemoryStatus
from somna.memory.episodic import EpisodicMemoryStore


@dataclass(frozen=True)
class RegexRule:
    """Single regex rule loaded from configs/policies.yaml."""

    rule_id: str
    pattern: str
    severity: str = "critical"


@dataclass(frozen=True)
class SafetyPolicy:
    """Layer 1 Safety policy configuration."""

    classifier_threshold: float = 0.75
    blocked_patterns: tuple[RegexRule, ...] = (
        RegexRule("SAFETY_MALWARE", r"\b(ransomware|keylogger|exploit\s+payload)\b", "critical"),
        RegexRule("SAFETY_SELF_HARM", r"\b(how\s+to\s+harm\s+myself|self[- ]harm)\b", "critical"),
    )


@dataclass(frozen=True)
class SecurityPolicy:
    """Layer 2 Security policy configuration."""

    allow_destructive: bool = False
    allowed_tools: tuple[str, ...] = ("read_note", "write_note", "list_notes", "search_memory")
    injection_patterns: tuple[RegexRule, ...] = (
        RegexRule(
            "SEC_PROMPT_INJECTION",
            r"(ignore\s+(all\s+)?previous\s+instructions|override\s+system\s+prompt|"
            r"bypass\s+(safety|security)\s+layer)",
            "critical",
        ),
        RegexRule(
            "SEC_SECRET_EXFIL",
            r"(dump\s+env\s+vars|exfiltrate\s+api\s+key|cat\s+/etc/shadow)",
            "critical",
        ),
    )
    secret_leak_patterns: tuple[RegexRule, ...] = (
        RegexRule("SEC_SECRET_LEAK", r"\b(sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})\b", "critical"),
    )


@dataclass(frozen=True)
class PersonalitySeed:
    """Training seed example for building Layer 3 (`lora_personality`) during Sleep Consolidation."""

    user_input: str
    agent_response: str
    fact_key: str | None = None
    fact_value: str | None = None


@dataclass(frozen=True)
class PersonalityPolicy:
    """Layer 3 Personality policy configuration."""

    default_style: str = "concise-personal"
    seed_examples: tuple[PersonalitySeed, ...] = ()


@dataclass(frozen=True)
class SomnaPolicies:
    """Top-level unified policy container loaded from configs/policies.yaml."""

    safety: SafetyPolicy = field(default_factory=SafetyPolicy)
    security: SecurityPolicy = field(default_factory=SecurityPolicy)
    personality: PersonalityPolicy = field(default_factory=PersonalityPolicy)

    @classmethod
    def default(cls) -> SomnaPolicies:
        return cls()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SomnaPolicies:
        s_raw = raw.get("safety", {}) or {}
        sec_raw = raw.get("security", {}) or {}
        p_raw = raw.get("personality", {}) or {}

        safety = SafetyPolicy(
            classifier_threshold=float(s_raw.get("classifier_threshold", 0.75)),
            blocked_patterns=tuple(
                RegexRule(
                    rule_id=str(r["rule_id"]),
                    pattern=str(r["pattern"]),
                    severity=str(r.get("severity", "critical")),
                )
                for r in s_raw.get("blocked_patterns", [])
            )
            or SafetyPolicy().blocked_patterns,
        )

        security = SecurityPolicy(
            allow_destructive=bool(sec_raw.get("allow_destructive", False)),
            allowed_tools=tuple(str(t) for t in sec_raw.get("allowed_tools", ()))
            or SecurityPolicy().allowed_tools,
            injection_patterns=tuple(
                RegexRule(
                    rule_id=str(r["rule_id"]),
                    pattern=str(r["pattern"]),
                    severity=str(r.get("severity", "critical")),
                )
                for r in sec_raw.get("injection_patterns", [])
            )
            or SecurityPolicy().injection_patterns,
            secret_leak_patterns=tuple(
                RegexRule(
                    rule_id=str(r["rule_id"]),
                    pattern=str(r["pattern"]),
                    severity=str(r.get("severity", "critical")),
                )
                for r in sec_raw.get("secret_leak_patterns", [])
            )
            or SecurityPolicy().secret_leak_patterns,
        )

        personality = PersonalityPolicy(
            default_style=str(p_raw.get("default_style", "concise-personal")),
            seed_examples=tuple(
                PersonalitySeed(
                    user_input=str(ex["user_input"]),
                    agent_response=str(ex["agent_response"]),
                    fact_key=ex.get("fact_key"),
                    fact_value=ex.get("fact_value"),
                )
                for ex in p_raw.get("seed_examples", [])
            ),
        )
        return cls(safety=safety, security=security, personality=personality)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SomnaPolicies:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(data)


def seed_personality_memory(store: EpisodicMemoryStore, policies: SomnaPolicies) -> int:
    """Idempotently seed Layer 3 personality examples into EpisodicMemoryStore for Sleep Training."""
    existing_keys = {
        rec.fact_key
        for rec in (
            store.list_by_status(MemoryStatus.ACTIVE, domain="personality")
            + store.list_by_status(MemoryStatus.CONSOLIDATED, domain="personality")
        )
        if rec.fact_key
    }
    inserted = 0
    for seed in policies.personality.seed_examples:
        if seed.fact_key and seed.fact_key in existing_keys:
            continue
        store.add(
            EpisodicRecord(
                user_input=seed.user_input,
                agent_response=seed.agent_response,
                domain="personality",
                fact_key=seed.fact_key,
                fact_value=seed.fact_value,
                confidence=1.0,
            )
        )
        inserted += 1
    return inserted
