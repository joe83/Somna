"""End-to-end Sleep Consolidation Pipeline (Staging -> Replay -> Train -> Eval -> Promote/Rollback)."""

from __future__ import annotations

from pathlib import Path

from somna.core.config import SomnaConfig
from somna.core.types import ConsolidationReport, MemoryStatus
from somna.memory.adapters import AdapterRegistry
from somna.memory.episodic import EpisodicMemoryStore
from somna.sleep.evaluator import RegressionEvaluator
from somna.sleep.replay import ExperienceReplaySampler
from somna.sleep.staging import SleepStagingCurator
from somna.sleep.trainer import LocalMockTrainer, SleepTrainer


class SleepConsolidationPipeline:
    """Orchestrates one complete nighttime consolidation cycle for a target domain."""

    def __init__(
        self,
        config: SomnaConfig,
        episodic_store: EpisodicMemoryStore,
        registry: AdapterRegistry,
        trainer: SleepTrainer | None = None,
        evaluator: RegressionEvaluator | None = None,
    ) -> None:
        self._config = config
        self._store = episodic_store
        self._registry = registry
        self._curator = SleepStagingCurator(episodic_store)
        self._replay = ExperienceReplaySampler(
            episodic_store, replay_ratio=config.sleep.replay_ratio
        )
        self._trainer = trainer or LocalMockTrainer()
        self._evaluator = evaluator or RegressionEvaluator()

    def run_cycle(self, domain: str) -> ConsolidationReport:
        """Execute Staging -> Replay -> Train -> Eval -> Atomic Promote or Quarantine."""
        new_samples = self._curator.curate_domain(domain)
        if not new_samples:
            return ConsolidationReport(
                domain=domain,
                bundle_id="none",
                new_samples=0,
                replay_samples=0,
                candidate_version=None,
                eval_score=0.0,
                promoted=False,
                reason="No verified new episodic records to consolidate.",
            )

        batch, replay_count = self._replay.build_batch(domain, new_samples)
        bundle_id, artifact_path = self._trainer.train(
            domain=domain,
            base_model=self._config.base_model,
            samples=batch,
            output_dir=Path(self._config.sleep.bundle_export_dir),
            sleep_config=self._config.sleep,
        )

        # If exporting a directory bundle for async Google Colab training, stop before promotion.
        if artifact_path.is_dir():
            return ConsolidationReport(
                domain=domain,
                bundle_id=bundle_id,
                new_samples=len(new_samples),
                replay_samples=replay_count,
                candidate_version=None,
                eval_score=0.0,
                promoted=False,
                reason=f"Exported Sleep Bundle for Colab GPU worker at {artifact_path}",
            )

        score = self._evaluator.evaluate(artifact_path)
        candidate = self._registry.register_candidate(
            domain=domain,
            artifact_path=artifact_path,
            base_model=self._config.base_model,
            rank=self._config.sleep.lora_rank,
            eval_score=score,
        )

        if score >= self._config.sleep.min_eval_score:
            self._registry.promote(domain, candidate.version)
            for sample in new_samples:
                self._store.update_status(sample.record_id, MemoryStatus.CONSOLIDATED)
            return ConsolidationReport(
                domain=domain,
                bundle_id=bundle_id,
                new_samples=len(new_samples),
                replay_samples=replay_count,
                candidate_version=candidate.version,
                eval_score=score,
                promoted=True,
                reason=f"Promoted {domain}:{candidate.version} (eval_score={score:.2f}).",
            )

        self._registry.quarantine(domain, candidate.version)
        return ConsolidationReport(
            domain=domain,
            bundle_id=bundle_id,
            new_samples=len(new_samples),
            replay_samples=replay_count,
            candidate_version=candidate.version,
            eval_score=score,
            promoted=False,
            reason=(
                f"Quarantined {domain}:{candidate.version} "
                f"(eval_score={score:.2f} < threshold {self._config.sleep.min_eval_score:.2f}); "
                "previous active adapter retained."
            ),
        )
