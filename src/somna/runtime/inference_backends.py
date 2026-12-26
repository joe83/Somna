"""Shared-Backbone Multi-Adapter inference backends (vLLM, Ollama, llama.cpp OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.request
from collections.abc import AsyncIterator
from typing import Any

from somna.core.types import EpisodicRecord
from somna.runtime.backend import ModelBackend


class OpenAICompatibleBackend(ModelBackend):
    """Inference backend for vLLM (Multi-LoRA), llama.cpp server, or Ollama `/v1/chat/completions`.

    Memory-Wall Design:
      - Keeps system prompts ultra-compact because Layer 3 (Personality) and Layer 4
        (Knowledge) live in lightweight LoRA adapters on the shared base model.
      - Passes mounted adapters via `extra_body.lora_modules` (vLLM Multi-LoRA style)
        and `X-Somna-Adapters` header.
      - Streams Server-Sent Events (SSE) incrementally into an asyncio.Queue so
        ParallelVetoOrchestrator can cancel the HTTP stream mid-generation.
    """

    def __init__(
        self,
        base_url: str = "http://100.92.14.48:8000/v1",
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        api_key: str = "local-dev",
        timeout_s: float = 30.0,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._temperature = temperature
        self._max_tokens = max_tokens

    def build_payload(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
        stream: bool,
    ) -> dict[str, Any]:
        """Construct a KV-cache-friendly chat-completions payload with Multi-LoRA routing."""
        messages: list[dict[str, str]] = []

        # Keep system context minimal when parametric adapters are active.
        system_parts = [f"Style: {persona_style}."]
        if episodic_context:
            recalled = "; ".join(
                (
                    f"{rec.fact_key}={rec.fact_value}"
                    if rec.fact_key and rec.fact_value
                    else rec.user_input[:80]
                )
                for rec in episodic_context[:5]
            )
            system_parts.append(f"Daytime episodic recall: {recalled}")
        messages.append({"role": "system", "content": " ".join(system_parts)})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": stream,
        }
        if adapters:
            # Standard vLLM / custom Multi-LoRA routing metadata
            payload["extra_body"] = {"lora_modules": list(adapters)}
        return payload

    def _build_request(self, payload: dict[str, Any], adapters: list[str]) -> urllib.request.Request:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        if adapters:
            headers["X-Somna-Adapters"] = ",".join(adapters)
        return urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    async def generate(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> str:
        payload = self.build_payload(
            prompt, adapters, episodic_context, persona_style, stream=False
        )
        req = self._build_request(payload, adapters)

        def _sync_call() -> str:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"])

        return await asyncio.to_thread(_sync_call)

    async def generate_stream(
        self,
        prompt: str,
        adapters: list[str],
        episodic_context: list[EpisodicRecord],
        persona_style: str,
    ) -> AsyncIterator[str]:
        payload = self.build_payload(
            prompt, adapters, episodic_context, persona_style, stream=True
        )
        req = self._build_request(payload, adapters)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()
        stop_event = threading.Event()

        def _reader_thread() -> None:
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                    for raw_line in resp:
                        if stop_event.is_set():
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        body = line[5:].strip()
                        if body == "[DONE]":
                            break
                        chunk = json.loads(body)
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            loop.call_soon_threadsafe(queue.put_nowait, str(content))
            except Exception as exc:  # pragma: no cover - surfaced to caller
                if not stop_event.is_set() and not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=_reader_thread, daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_event.set()
