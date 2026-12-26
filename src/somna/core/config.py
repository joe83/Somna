"""Configuration loader for Somna (Dev-First by default)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SleepConfig:
    """Hyperparameters and policy for the Sleep Consolidation pipeline."""

    replay_ratio: float = 0.70
    learning_rate: float = 2e-5
    epochs: int = 1
    lora_rank: int = 16
    anchor_lambda: float = 0.01
    min_eval_score: float = 0.80
    bundle_export_dir: str = "data/sleep_bundles"


@dataclass
class RemoteDevConfig:
    """Hybrid Dev Server + Colab GPU worker topology configuration."""

    dev_server_host: str = "100.92.14.48"
    dev_server_port: int = 8420
    colab_worker_mode: str = "bundle_export"


@dataclass
class InferenceConfig:
    """Shared-backbone inference server configuration (mock | openai_compatible)."""

    provider: str = "mock"
    base_url: str = "http://100.92.14.48:8000/v1"
    embedding_base_url: str = "http://100.92.14.48:11434/v1"
    embedding_model: str = "nomic-embed-text"
    api_key: str = "local-dev"
    temperature: float = 0.3
    max_tokens: int = 512


@dataclass
class SomnaConfig:
    """Top-level Somna runtime configuration."""

    environment: str = "dev"
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    episodic_db_path: str = "data/episodic.sqlite3"
    adapter_registry_dir: str = "data/adapters"
    allow_destructive_tools: bool = False
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    sleep: SleepConfig = field(default_factory=SleepConfig)
    remote: RemoteDevConfig = field(default_factory=RemoteDevConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SomnaConfig:
        sleep_raw = raw.get("sleep", {})
        remote_raw = raw.get("remote", {})
        inf_raw = raw.get("inference", {})
        return cls(
            environment=raw.get("environment", "dev"),
            base_model=raw.get("base_model", "Qwen/Qwen2.5-7B-Instruct"),
            episodic_db_path=raw.get("episodic_db_path", "data/episodic.sqlite3"),
            adapter_registry_dir=raw.get("adapter_registry_dir", "data/adapters"),
            allow_destructive_tools=bool(raw.get("allow_destructive_tools", False)),
            inference=(
                InferenceConfig(**inf_raw)
                if isinstance(inf_raw, dict)
                else InferenceConfig()
            ),
            sleep=SleepConfig(**sleep_raw) if isinstance(sleep_raw, dict) else SleepConfig(),
            remote=(
                RemoteDevConfig(**remote_raw)
                if isinstance(remote_raw, dict)
                else RemoteDevConfig()
            ),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> SomnaConfig:
        """Load configuration from a YAML file (requires PyYAML)."""
        import yaml  # type: ignore[import-untyped]

        content = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(content) or {}
        return cls.from_dict(data)
