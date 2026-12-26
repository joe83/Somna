"""Colab Candidate Importer: verifies SHA-256 receipt, runs regression gate, and promotes/quarantines."""

from __future__ import annotations

import json
from pathlib import Path

from somna.core.exceptions import AdapterIntegrityError
from somna.core.types import ConsolidationReport
from somna.memory.adapters import AdapterRegistry, compute_sha256
from somna.sleep.evaluator import RegressionEvaluator


class ColabCandidateImporter:
    """Imports a trained `.safetensors` candidate returned by `somna_sleep_worker_colab.ipynb`."""

    def __init__(
        self,
        registry: AdapterRegistry,
        evaluator: RegressionEvaluator | None = None,
    ) -> None:
        self._registry = registry
        self._evaluator = evaluator or RegressionEvaluator()

    def import_from_receipt(
        self,
        receipt_path: str | Path,
        weights_override: str | Path | None = None,
    ) -> ConsolidationReport:
        """Verify receipt checksum, register candidate, run category-gated eval, and hot-swap or quarantine."""
        receipt_file = Path(receipt_path)
        if not receipt_file.exists():
            raise AdapterIntegrityError(f"Colab receipt not found: {receipt_file}")

        receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
        domain = str(receipt["domain"])
        bundle_id = str(receipt["bundle_id"])
        base_model = str(receipt["base_model"])
        rank = int(receipt["lora_rank"])
        expected_sha = str(receipt["sha256"])

        weights_path = (
            Path(weights_override)
            if weights_override is not None
            else Path(str(receipt["weights_file"]))
        )
        if not weights_path.is_absolute() and not weights_path.exists():
            weights_path = receipt_file.parent / weights_path
        if not weights_path.exists():
            raise AdapterIntegrityError(f"Candidate weights not found: {weights_path}")

        actual_sha = compute_sha256(weights_path)
        if actual_sha != expected_sha:
            raise AdapterIntegrityError(
                f"Colab candidate checksum mismatch for bundle '{bundle_id}': "
                f"expected {expected_sha}, got {actual_sha}"
            )

        breakdown = self._evaluator.evaluate_detailed(weights_path)
        candidate = self._registry.register_candidate(
            domain=domain,
            artifact_path=weights_path,
            base_model=base_model,
            rank=rank,
            eval_score=breakdown.overall_score,
        )

        if breakdown.passed:
            self._registry.promote(domain, candidate.version)
            return ConsolidationReport(
                domain=domain,
                bundle_id=bundle_id,
                new_samples=0,
                replay_samples=0,
                candidate_version=candidate.version,
                eval_score=breakdown.overall_score,
                promoted=True,
                reason=(
                    f"Verified & promoted Colab candidate {domain}:{candidate.version} "
                    f"(overall={breakdown.overall_score:.2f}, categories={breakdown.category_scores})."
                ),
            )

        self._registry.quarantine(domain, candidate.version)
        return ConsolidationReport(
            domain=domain,
            bundle_id=bundle_id,
            new_samples=0,
            replay_samples=0,
            candidate_version=candidate.version,
            eval_score=breakdown.overall_score,
            promoted=False,
            reason=(
                f"Quarantined Colab candidate {domain}:{candidate.version} "
                f"(overall={breakdown.overall_score:.2f}, failed={breakdown.failed_categories}); "
                "previous active adapter retained."
            ),
        )
