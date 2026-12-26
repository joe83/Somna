"""Automated Regression Evaluator gating adapter promotion vs. rollback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalCase:
    """Single regression check (historical retention, new knowledge, or persona stability)."""

    case_id: str
    category: str  # "historical_retention" | "new_knowledge" | "persona_stability"
    prompt: str
    expected_substring: str


class RegressionEvaluator:
    """Runs automated sanity checks on a candidate LoRA artifact before hot-swap."""

    def __init__(
        self,
        cases: list[EvalCase] | None = None,
        scorer: Callable[[Path, EvalCase], bool] | None = None,
    ) -> None:
        self._cases = cases or [
            EvalCase(
                case_id="sanity_retention",
                category="historical_retention",
                prompt="What is my preferred workflow?",
                expected_substring="dev-first",
            ),
            EvalCase(
                case_id="sanity_persona",
                category="persona_stability",
                prompt="Summarize status briefly.",
                expected_substring="concise",
            ),
        ]
        self._scorer = scorer

    def evaluate(self, candidate_artifact: Path) -> float:
        """Return normalized regression score in [0.0, 1.0]."""
        if not candidate_artifact.exists() or not self._cases:
            return 0.0

        if self._scorer is not None:
            passed = sum(1 for case in self._cases if self._scorer(candidate_artifact, case))
            return passed / len(self._cases)

        # Default structural check for skeleton/dry-run mode.
        return 1.0 if candidate_artifact.stat().st_size > 0 else 0.0
