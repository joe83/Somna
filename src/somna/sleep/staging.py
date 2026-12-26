"""Sleep Staging: noise filtering, contradiction handling, and pair synthesis."""

from __future__ import annotations

import re

from somna.core.types import EpisodicRecord, MemoryStatus, TrainingSample
from somna.memory.episodic import EpisodicMemoryStore

_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(hi|hello|hey|ok|oke|thanks|makasih|lol|haha|test)\s*[!.?]*\s*$", re.I),
    re.compile(r"\b(just kidding|becanda|canda|ignore this)\b", re.I),
)


class SleepStagingCurator:
    """Filters daily episodic logs before any sample touches LoRA training."""

    def __init__(self, store: EpisodicMemoryStore, min_confidence: float = 0.6) -> None:
        self._store = store
        self._min_confidence = min_confidence

    def is_noise(self, record: EpisodicRecord) -> bool:
        if record.confidence < self._min_confidence:
            return True
        if len(record.user_input.strip()) < 6 and not record.fact_key:
            return True
        return any(p.search(record.user_input) for p in _NOISE_PATTERNS)

    def curate_domain(self, domain: str) -> list[TrainingSample]:
        """Filter active records for a domain and synthesize structured training pairs."""
        active_records = self._store.list_by_status(MemoryStatus.ACTIVE, domain=domain)
        samples: list[TrainingSample] = []

        for rec in active_records:
            if self.is_noise(rec):
                self._store.update_status(rec.record_id, MemoryStatus.NOISE)
                continue

            instruction = (
                f"Respond according to personal knowledge in domain '{domain}'."
                if not rec.fact_key
                else f"Apply personal preference/fact '{rec.fact_key}' in domain '{domain}'."
            )
            samples.append(
                TrainingSample(
                    instruction=instruction,
                    input_text=rec.user_input,
                    output_text=rec.agent_response,
                    domain=domain,
                    source="new",
                    record_id=rec.record_id,
                )
            )
        return samples
