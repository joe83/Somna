"""In-process Shared-Backbone + Multi-LoRA PyTorch/PEFT backend (ZERO HTTP API).

This backend realizes Somna's pure non-context parametric architecture:
  - Loads a single quantized/FP16 open-weight base model once into GPU VRAM.
  - Dynamically mounts versioned `.safetensors` LoRA adapters (Layer 3 Personality
    and Layer 4 Modular Knowledge) directly into VRAM weights via PEFT.
  - Sends ZERO personality system-prompt tokens when a personality LoRA is active.
  - Streams tokens via `TextIteratorStreamer` and supports true GPU early-stopping
    (`StoppingCriteria`) when Layer 1/2 Watchdogs preempt mid-generation.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from somna.core.types import EpisodicRecord
from somna.memory.adapters import AdapterRegistry
from somna.runtime.backend import ModelBackend


class NativePyTorchBackend(ModelBackend):
    """In-process HuggingFace Transformers + PEFT Multi-LoRA backend for GPU nodes / Colab."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        registry: AdapterRegistry | None = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.3,
        lazy_load: bool = True,
    ) -> None:
        self.model_id = model_id
        self._registry = registry
        self._load_in_4bit = load_in_4bit
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._tokenizer: Any = None
        self._model: Any = None
        self._loaded_adapters: set[str] = set()
        self._active_combo: str | None = None
        if not lazy_load:
            self.load_base_model()

    def load_base_model(self) -> None:
        """Load the shared base model once into GPU VRAM."""
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "NativePyTorchBackend requires GPU dependencies. "
                "Install with: pip install -e '.[gpu]' bitsandbytes"
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs: dict[str, Any] = {
            "device_map": "auto",
            "low_cpu_mem_usage": True,
        }
        if self._load_in_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=(
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                ),
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def build_messages(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> list[dict[str, str]]:
        """Assemble chat messages with ZERO personality prompt tokens when personality LoRA is active."""
        has_personality_lora = any(a.startswith("personality:") for a in adapters)
        messages: list[dict[str, str]] = []

        system_parts: list[str] = []
        # Only fall back to a brief style hint if no parametric personality LoRA is mounted.
        if not has_personality_lora and persona_style:
            system_parts.append(f"Style: {persona_style}.")

        if episodic_context:
            facts = [
                (
                    f"{m.fact_key}={m.fact_value}"
                    if m.fact_key and m.fact_value
                    else m.user_input[:80]
                )
                for m in episodic_context[:5]
            ]
            system_parts.append("Daytime episodic memory: " + "; ".join(facts))

        if system_parts:
            messages.append({"role": "system", "content": " ".join(system_parts)})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _resolve_adapter_dir(self, adapter_spec: str) -> Path | None:
        """Resolve '<domain>:<version>' to a PEFT adapter directory on disk."""
        if self._registry is None or ":" not in adapter_spec:
            return None
        domain, version = adapter_spec.split(":", 1)
        for meta in self._registry.list_versions(domain):
            if meta.version == version:
                candidate_dir = Path(self._registry._root) / domain / f"peft_{version}"
                if candidate_dir.is_dir():
                    return candidate_dir
        return None

    def mount_adapters(self, adapters: list[str]) -> list[str]:
        """Dynamically mount/compose one or more LoRA adapters on the shared backbone in VRAM."""
        if self._model is None or not adapters:
            return []

        from peft import PeftModel

        mounted: list[str] = []
        for spec in adapters:
            adapter_dir = self._resolve_adapter_dir(spec)
            if adapter_dir is None:
                continue
            safe_name = spec.replace(":", "_")
            if safe_name not in self._loaded_adapters:
                if not isinstance(self._model, PeftModel):
                    self._model = PeftModel.from_pretrained(
                        self._model, str(adapter_dir), adapter_name=safe_name
                    )
                else:
                    self._model.load_adapter(str(adapter_dir), adapter_name=safe_name)
                self._loaded_adapters.add(safe_name)
            mounted.append(safe_name)

        if not mounted:
            if hasattr(self._model, "disable_adapter"):
                self._model.disable_adapter()
            return []

        if len(mounted) == 1:
            self._model.set_adapter(mounted[0])
        else:
            combo_name = "__".join(sorted(mounted))
            if combo_name != self._active_combo:
                weights = [1.0 / len(mounted)] * len(mounted)
                self._model.add_weighted_adapter(
                    adapters=mounted,
                    weights=weights,
                    adapter_name=combo_name,
                    combination_type="linear",
                )
                self._active_combo = combo_name
            self._model.set_adapter(combo_name)
        return mounted

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self._tokenizer, "apply_chat_template"):
            return str(
                self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    async def generate(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> str:
        chunks: list[str] = []
        async for token in self.generate_stream(
            prompt, adapters, episodic_context, persona_style
        ):
            chunks.append(token)
        return "".join(chunks)

    async def generate_stream(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> AsyncIterator[str]:
        """Stream tokens directly from GPU VRAM with real StoppingCriteria early-veto cancellation."""
        self.load_base_model()
        self.mount_adapters(adapters)

        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        messages = self.build_messages(prompt, adapters, episodic_context, persona_style)
        formatted = self._format_prompt(messages)
        inputs = self._tokenizer(formatted, return_tensors="pt").to(self._model.device)

        stop_event = threading.Event()

        class _VetoStopCriteria(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return stop_event.is_set()

        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": self._max_new_tokens,
            "do_sample": self._temperature > 0.0,
            "temperature": max(self._temperature, 1e-5),
            "stopping_criteria": StoppingCriteriaList([_VetoStopCriteria()]),
        }

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        def _generate_worker() -> None:
            try:
                with torch.no_grad():
                    self._model.generate(**gen_kwargs)
            except Exception as exc:  # pragma: no cover
                if not stop_event.is_set() and not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, exc)

        def _stream_pump() -> None:
            try:
                for text in streamer:
                    if stop_event.is_set():
                        break
                    if text and not loop.is_closed():
                        loop.call_soon_threadsafe(queue.put_nowait, text)
            finally:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        gen_thread = threading.Thread(target=_generate_worker, daemon=True)
        pump_thread = threading.Thread(target=_stream_pump, daemon=True)
        gen_thread.start()
        pump_thread.start()

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            # Immediately halts GPU generation via _VetoStopCriteria -> saves VRAM bandwidth!
            stop_event.set()
