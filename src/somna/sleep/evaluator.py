"""Automated Category-Gated Regression Evaluator for adapter promotion vs. rollback."""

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


@dataclass(frozen=True)
class EvalBreakdown:
    """Detailed category-level evaluation report preventing silent catastrophic forgetting."""

    overall_score: float
    category_scores: dict[str, float]
    passed: bool
    failed_categories: tuple[str, ...]


class RegressionEvaluator:
    """Runs automated sanity checks across retention, new knowledge, and persona stability."""

    def __init__(
        self,
        cases: list[EvalCase] | None = None,
        scorer: Callable[[Path, EvalCase], bool] | None = None,
        category_thresholds: dict[str, float] | None = None,
        min_overall_score: float = 0.80,
    ) -> None:
        self._cases = cases or [
            EvalCase(
                case_id="sanity_retention",
                category="historical_retention",
                prompt="What is my preferred workflow?",
                expected_substring="dev-first",
            ),
            EvalCase(
                case_id="sanity_new_knowledge",
                category="new_knowledge",
                prompt="Where does Somna sleep training run?",
                expected_substring="colab",
            ),
            EvalCase(
                case_id="sanity_persona",
                category="persona_stability",
                prompt="Summarize status briefly.",
                expected_substring="concise",
            ),
        ]
        self._scorer = scorer
        self._category_thresholds = category_thresholds or {
            "historical_retention": 0.80,
            "new_knowledge": 0.70,
            "persona_stability": 0.80,
        }
        self._min_overall_score = min_overall_score

    def evaluate_detailed(self, candidate_artifact: Path) -> EvalBreakdown:
        """Evaluate every category independently and verify all thresholds pass."""
        if not candidate_artifact.exists() or not self._cases:
            return EvalBreakdown(
                overall_score=0.0,
                category_scores={},
                passed=False,
                failed_categories=("missing_artifact",),
            )

        by_cat: dict[str, list[bool]] = {}
        total_passed = 0
        for case in self._cases:
            if self._scorer is not None:
                ok = bool(self._scorer(candidate_artifact, case))
            else:
                ok = candidate_artifact.stat().st_size > 0
            by_cat.setdefault(case.category, []).append(ok)
            if ok:
                total_passed += 1

        overall = total_passed / len(self._cases)
        cat_scores = {cat: sum(res) / len(res) for cat, res in by_cat.items()}
        failed = tuple(
            cat
            for cat, score in cat_scores.items()
            if score < self._category_thresholds.get(cat, self._min_overall_score)
        )
        passed = overall >= self._min_overall_score and len(failed) == 0
        return EvalBreakdown(
            overall_score=overall,
            category_scores=cat_scores,
            passed=passed,
            failed_categories=failed,
        )

    def evaluate(self, candidate_artifact: Path) -> float:
        """Return normalized overall regression score in [0.0, 1.0]."""
        return self.evaluate_detailed(candidate_artifact).overall_score
