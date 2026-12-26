"""Automatic Domain Intent Router for Layer 4 Modular Knowledge Adapters."""

from __future__ import annotations

import re
from collections.abc import Callable

RouterClassifierFn = Callable[[str], str]

_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "domain_tech": (
        "python",
        "code",
        "api",
        "server",
        "docker",
        "gpu",
        "lora",
        "sql",
        "git",
        "fastapi",
        "linux",
        "deploy",
        "architecture",
        "vllm",
        "colab",
        "debug",
        "bug",
    ),
    "habits": (
        "routine",
        "schedule",
        "morning",
        "night",
        "sleep",
        "habit",
        "editor",
        "workflow",
        "remind",
        "daily",
        "prefer",
        "calendar",
    ),
    "personality": (
        "tone",
        "style",
        "speak",
        "concise",
        "formal",
        "casual",
        "persona",
        "call me",
    ),
}


class DomainRouter:
    """Routes incoming prompts to the most relevant modular LoRA adapter domain."""

    def __init__(self, classifier_fn: RouterClassifierFn | None = None) -> None:
        self._classifier_fn = classifier_fn

    def route(self, user_input: str, domain_hint: str | None = None) -> str:
        """Return target adapter domain; respects explicit non-generic hints."""
        if domain_hint and domain_hint not in {"auto", "general"}:
            return domain_hint

        if self._classifier_fn is not None:
            predicted = self._classifier_fn(user_input)
            if predicted:
                return predicted

        tokens = set(re.findall(r"[a-z0-9_]+", user_input.lower()))
        best_domain = "general"
        best_score = 0
        for domain, keywords in _DOMAIN_KEYWORDS.items():
            score = sum(
                1
                for kw in keywords
                if (kw in tokens if " " not in kw else kw in user_input.lower())
            )
            if score > best_score:
                best_score = score
                best_domain = domain
        return best_domain
