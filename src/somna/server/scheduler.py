"""Nightly Sleep Scheduler for exporting Colab GPU Sleep Bundles during idle hours."""

from __future__ import annotations

from collections.abc import Sequence

from somna.core.config import SomnaConfig
from somna.core.types import ConsolidationReport
from somna.memory.adapters import AdapterRegistry
from somna.memory.episodic import EpisodicMemoryStore
from somna.server.observability import JsonAuditLogger
from somna.sleep.pipeline import SleepConsolidationPipeline
from somna.sleep.trainer import ColabBundleExporter, LocalMockTrainer


class NightlySleepScheduler:
    """Runs Sleep Staging & Bundle Export across all configured modular domains."""

    def __init__(
        self,
        config: SomnaConfig,
        episodic_store: EpisodicMemoryStore,
        registry: AdapterRegistry,
        audit_logger: JsonAuditLogger | None = None,
        domains: Sequence[str] = ("personality", "domain_tech", "habits"),
    ) -> None:
        self._config = config
        self._store = episodic_store
        self._registry = registry
        self._audit = audit_logger
        self._domains = tuple(domains)

    def run_once(self, export_colab: bool = True) -> list[ConsolidationReport]:
        """Execute one scheduled consolidation/export pass across all domains."""
        trainer = ColabBundleExporter() if export_colab else LocalMockTrainer()
        pipeline = SleepConsolidationPipeline(
            config=self._config,
            episodic_store=self._store,
            registry=self._registry,
            trainer=trainer,
        )
        reports: list[ConsolidationReport] = []
        for domain in self._domains:
            report = pipeline.run_cycle(domain)
            reports.append(report)
            if self._audit is not None:
                self._audit.log(
                    "sleep_cycle",
                    {
                        "domain": report.domain,
                        "bundle_id": report.bundle_id,
                        "new_samples": report.new_samples,
                        "replay_samples": report.replay_samples,
                        "candidate_version": report.candidate_version,
                        "eval_score": report.eval_score,
                        "promoted": report.promoted,
                        "reason": report.reason,
                    },
                )
        return reports
