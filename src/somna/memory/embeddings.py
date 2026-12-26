"""Pluggable embedding providers for semantic episodic retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from abc import ABC, abstractmethod


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingProvider(ABC):
    """Abstract embedding generator for daytime episodic memory."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return a normalized dense float vector for the given text."""


class HashEmbeddingProvider(EmbeddingProvider):
    """Fast, zero-dependency char/word n-gram hashing embedder for offline CPU dev & tests.

    Captures both word-level and subword (character 3-gram) similarity so related terms
    (e.g., 'dockerize' / 'docker', 'database' / 'databases') score high without GPU deps.
    """

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        normalized = text.lower()
        words = re.findall(r"[a-z0-9_]+", normalized)
        features: list[str] = list(words)
        for word in words:
            if len(word) >= 4:
                for i in range(len(word) - 2):
                    features.append(f"3g:{word[i:i + 3]}")

        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """HTTP embedding client for Ollama, vLLM, or OpenAI-compatible `/v1/embeddings`."""

    def __init__(
        self,
        base_url: str = "http://100.92.14.48:11434/v1",
        model: str = "nomic-embed-text",
        api_key: str = "local-dev",
        timeout_s: float = 10.0,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/embeddings"
        self._model = model
        self._api_key = api_key
        self._timeout_s = timeout_s

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self._model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [float(x) for x in data["data"][0]["embedding"]]
