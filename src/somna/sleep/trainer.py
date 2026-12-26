"""Pluggable Sleep Trainers: LocalMockTrainer (tests) & ColabBundleExporter (GPU worker)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from uuid import uuid4

from somna.core.config import SleepConfig
from somna.core.types import TrainingSample


class SleepTrainer(ABC):
    """Abstract trainer turning a curated replay batch into a candidate LoRA artifact."""

    @abstractmethod
    def train(
        self,
        domain: str,
        base_model: str,
        samples: list[TrainingSample],
        output_dir: Path,
        sleep_config: SleepConfig,
    ) -> tuple[str, Path]:
        """Return (bundle_id, candidate_artifact_path)."""


class LocalMockTrainer(SleepTrainer):
    """Lightweight deterministic trainer for local CI and dry-run testing without GPU."""

    def train(
        self,
        domain: str,
        base_model: str,
        samples: list[TrainingSample],
        output_dir: Path,
        sleep_config: SleepConfig,
    ) -> tuple[str, Path]:
        bundle_id = f"sleep-{domain}-{uuid4().hex[:8]}"
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact = output_dir / f"{bundle_id}.safetensors"
        payload = {
            "mock_lora": True,
            "bundle_id": bundle_id,
            "domain": domain,
            "base_model": base_model,
            "rank": sleep_config.lora_rank,
            "learning_rate": sleep_config.learning_rate,
            "anchor_lambda": sleep_config.anchor_lambda,
            "sample_count": len(samples),
        }
        artifact.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return bundle_id, artifact


class ColabBundleExporter(SleepTrainer):
    """Exports a self-contained Sleep Bundle for the Google Colab GPU Worker notebook.

    The exported folder contains:
      - bundle_meta.json (hyperparameters, base model, anchor lambda)
      - train_dataset.jsonl (70% replay / 30% new curated samples)
    Upload or sync this bundle to Google Drive / Dev Server (100.92.14.48), then run
    `notebooks/somna_sleep_worker_colab.ipynb` to produce the real `.safetensors` adapter.
    """

    def train(
        self,
        domain: str,
        base_model: str,
        samples: list[TrainingSample],
        output_dir: Path,
        sleep_config: SleepConfig,
    ) -> tuple[str, Path]:
        bundle_id = f"colab-{domain}-{uuid4().hex[:8]}"
        bundle_dir = output_dir / bundle_id
        bundle_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "bundle_id": bundle_id,
            "domain": domain,
            "base_model": base_model,
            "lora_rank": sleep_config.lora_rank,
            "learning_rate": sleep_config.learning_rate,
            "epochs": sleep_config.epochs,
            "anchor_lambda": sleep_config.anchor_lambda,
            "sample_count": len(samples),
        }
        (bundle_dir / "bundle_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

        dataset_path = bundle_dir / "train_dataset.jsonl"
        with dataset_path.open("w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(
                    json.dumps(
                        {
                            "instruction": s.instruction,
                            "input": s.input_text,
                            "output": s.output_text,
                            "domain": s.domain,
                            "source": s.source,
                            "record_id": s.record_id,
                        }
                    )
                    + "\n"
                )
        return bundle_id, bundle_dir
