"""Unit tests for NativePyTorchBackend (in-process, non-context LoRA prompt assembly & resolution)."""

from __future__ import annotations

from pathlib import Path

import pytest

from somna.core.types import EpisodicRecord
from somna.memory.adapters import AdapterRegistry
from somna.runtime.native_pytorch_backend import NativePyTorchBackend


def test_native_pytorch_backend_omits_personality_prompt_when_personality_lora_mounted() -> None:
    backend = NativePyTorchBackend(model_id="Qwen/Qwen2.5-7B-Instruct", lazy_load=True)

    # With personality LoRA active -> ZERO system-prompt tokens for personality!
    msgs_with_lora = backend.build_messages(
        prompt="Explain Somna.",
        adapters=["personality:v1", "domain_tech:v2"],
        episodic_context=[],
        persona_style="concise-personal",
    )
    assert len(msgs_with_lora) == 1
    assert msgs_with_lora[0]["role"] == "user"

    # Without personality LoRA -> falls back to minimal style directive.
    msgs_no_lora = backend.build_messages(
        prompt="Explain Somna.",
        adapters=["domain_tech:v2"],
        episodic_context=[
            EpisodicRecord(
                user_input="Dev server is Ryzen CPU",
                agent_response="Noted",
                fact_key="infra:dev",
                fact_value="ryzen-cpu",
            )
        ],
        persona_style="concise-personal",
    )
    assert len(msgs_no_lora) == 2
    assert msgs_no_lora[0]["role"] == "system"
    assert "concise-personal" in msgs_no_lora[0]["content"]
    assert "infra:dev=ryzen-cpu" in msgs_no_lora[0]["content"]


def test_native_pytorch_backend_resolves_peft_directory_from_registry(tmp_path: Path) -> None:
    registry = AdapterRegistry(tmp_path / "adapters")
    peft_dir = tmp_path / "adapters" / "domain_tech" / "peft_v1"
    peft_dir.mkdir(parents=True, exist_ok=True)
    weights = peft_dir / "adapter_model.safetensors"
    weights.write_bytes(b"real-peft-weights")

    meta = registry.register_candidate("domain_tech", weights, "Qwen/Qwen2.5-7B-Instruct", 16, 0.98)
    registry.promote("domain_tech", meta.version)

    backend = NativePyTorchBackend(registry=registry, lazy_load=True)
    resolved = backend._resolve_adapter_dir("domain_tech:v1")
    assert resolved == peft_dir
    assert backend._resolve_adapter_dir("domain_tech:v99") is None


def test_native_pytorch_backend_gives_clear_error_without_gpu_deps() -> None:
    backend = NativePyTorchBackend(lazy_load=True)
    # On CPU-only local dev without torch/transformers installed, raises clear RuntimeError.
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="NativePyTorchBackend requires GPU dependencies"):
            backend.load_base_model()
