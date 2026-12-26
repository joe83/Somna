"""Experience Replay Sampler to mitigate catastrophic forgetting (~70% old : ~30% new)."""

from __future__ import annotations

import random

from somna.core.types import MemoryStatus, TrainingSample
from somna.memory.episodic import EpisodicMemoryStore


class ExperienceReplaySampler:
    """Mixes newly curated daily samples with historical consolidated samples."""

    def __init__(
        self,
        store: EpisodicMemoryStore,
        replay_ratio: float = 0.70,
        seed: int | None = 42,
    ) -> None:
        if not 0.0 <= replay_ratio < 1.0:
            raise ValueError("replay_ratio must be in [0.0, 1.0)")
        self._store = store
        self._replay_ratio = replay_ratio
        self._rng = random.Random(seed)

    def build_batch(
        self,
        domain: str,
        new_samples: list[TrainingSample],
    ) -> tuple[list[TrainingSample], int]:
        """Return (combined_samples, replay_count) respecting target replay_ratio."""
        if not new_samples:
            return [], 0

        historical = self._store.list_by_status(MemoryStatus.CONSOLIDATED, domain=domain)
        if not historical or self._replay_ratio == 0.0:
            return list(new_samples), 0

        # Target: replay_count / (replay_count + len(new_samples)) ≈ replay_ratio
        target_replay = int(
            round((self._replay_ratio / (1.0 - self._replay_ratio)) * len(new_samples))
        )
        sample_size = min(len(historical), max(1, target_replay))
        chosen = self._rng.sample(historical, k=sample_size)

        replay_samples = [
            TrainingSample(
                instruction=f"Retain consolidated knowledge for domain '{domain}'.",
                input_text=rec.user_input,
                output_text=rec.agent_response,
                domain=domain,
                source="replay",
                record_id=rec.record_id,
            )
            for rec in chosen
        ]
        combined = list(new_samples) + replay_samples
        self._rng.shuffle(combined)
        return combined, len(replay_samples)
