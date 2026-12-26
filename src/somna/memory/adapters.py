"""Versioned LoRA Adapter Registry with checksum verification, hot-swap, and rollback."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from somna.core.exceptions import AdapterIntegrityError
from somna.core.types import AdapterMetadata, AdapterStatus, utc_now


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of an adapter artifact."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AdapterRegistry:
    """Git-like version control for modular LoRA adapter weights."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def _domain_dir(self, domain: str) -> Path:
        path = self._root / domain
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _manifest_path(self, domain: str) -> Path:
        return self._domain_dir(domain) / "manifest.json"

    def _load_manifest(self, domain: str) -> dict[str, Any]:
        path = self._manifest_path(domain)
        if not path.exists():
            return {"domain": domain, "active_version": None, "versions": []}
        return json.loads(path.read_text(encoding="utf-8"))

    def _save_manifest(self, domain: str, manifest: dict[str, Any]) -> None:
        path = self._manifest_path(domain)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(path)

    def next_version(self, domain: str) -> str:
        manifest = self._load_manifest(domain)
        return f"v{len(manifest['versions']) + 1}"

    def register_candidate(
        self,
        domain: str,
        artifact_path: Path,
        base_model: str,
        rank: int,
        eval_score: float,
    ) -> AdapterMetadata:
        """Copy/verify a candidate adapter into the domain registry without activating it."""
        if not artifact_path.exists():
            raise AdapterIntegrityError(f"Adapter artifact not found: {artifact_path}")

        manifest = self._load_manifest(domain)
        version = f"v{len(manifest['versions']) + 1}"
        target_name = f"lora_{domain}_{version}{artifact_path.suffix or '.safetensors'}"
        target_path = self._domain_dir(domain) / target_name
        if artifact_path.resolve() != target_path.resolve():
            target_path.write_bytes(artifact_path.read_bytes())

        sha256 = compute_sha256(target_path)
        meta = AdapterMetadata(
            domain=domain,
            version=version,
            file_name=target_name,
            sha256=sha256,
            base_model=base_model,
            rank=rank,
            eval_score=eval_score,
            status=AdapterStatus.CANDIDATE,
            created_at=utc_now(),
        )
        manifest["versions"].append(self._meta_to_dict(meta))
        self._save_manifest(domain, manifest)
        return meta

    def promote(self, domain: str, version: str) -> AdapterMetadata:
        """Atomically hot-swap active_version after verifying artifact checksum."""
        manifest = self._load_manifest(domain)
        target_entry: dict[str, Any] | None = None

        for entry in manifest["versions"]:
            if entry["version"] == version:
                target_entry = entry
                break

        if target_entry is None:
            raise AdapterIntegrityError(f"Unknown version '{version}' for domain '{domain}'")

        artifact_path = self._domain_dir(domain) / target_entry["file_name"]
        if not artifact_path.exists():
            raise AdapterIntegrityError(f"Missing artifact file: {artifact_path}")
        actual_sha = compute_sha256(artifact_path)
        if actual_sha != target_entry["sha256"]:
            raise AdapterIntegrityError(
                f"Checksum mismatch for {domain}:{version} "
                f"(expected {target_entry['sha256']}, got {actual_sha})"
            )

        for entry in manifest["versions"]:
            if entry["version"] == version:
                entry["status"] = AdapterStatus.ACTIVE.value
            elif entry["status"] == AdapterStatus.ACTIVE.value:
                entry["status"] = AdapterStatus.ARCHIVED.value

        manifest["active_version"] = version
        self._save_manifest(domain, manifest)
        return self._dict_to_meta(target_entry)

    def quarantine(self, domain: str, version: str) -> None:
        """Mark a failed candidate as quarantined without disturbing active_version."""
        manifest = self._load_manifest(domain)
        for entry in manifest["versions"]:
            if entry["version"] == version:
                entry["status"] = AdapterStatus.QUARANTINED.value
        self._save_manifest(domain, manifest)

    def rollback(self, domain: str) -> AdapterMetadata | None:
        """Roll back active_version to the most recent archived version."""
        manifest = self._load_manifest(domain)
        archived = [
            e for e in manifest["versions"] if e["status"] == AdapterStatus.ARCHIVED.value
        ]
        if not archived:
            return None
        previous = archived[-1]
        return self.promote(domain, previous["version"])

    def get_active(self, domain: str) -> AdapterMetadata | None:
        manifest = self._load_manifest(domain)
        active_ver = manifest.get("active_version")
        if not active_ver:
            return None
        for entry in manifest["versions"]:
            if entry["version"] == active_ver:
                return self._dict_to_meta(entry)
        return None

    def list_domains(self) -> list[str]:
        return sorted(
            p.name for p in self._root.iterdir() if p.is_dir() and (p / "manifest.json").exists()
        )

    def list_versions(self, domain: str) -> list[AdapterMetadata]:
        manifest = self._load_manifest(domain)
        return [self._dict_to_meta(e) for e in manifest["versions"]]

    @staticmethod
    def _meta_to_dict(meta: AdapterMetadata) -> dict[str, Any]:
        return {
            "domain": meta.domain,
            "version": meta.version,
            "file_name": meta.file_name,
            "sha256": meta.sha256,
            "base_model": meta.base_model,
            "rank": meta.rank,
            "eval_score": meta.eval_score,
            "status": meta.status.value,
            "created_at": meta.created_at.isoformat(),
        }

    @staticmethod
    def _dict_to_meta(data: dict[str, Any]) -> AdapterMetadata:
        return AdapterMetadata(
            domain=data["domain"],
            version=data["version"],
            file_name=data["file_name"],
            sha256=data["sha256"],
            base_model=data["base_model"],
            rank=int(data["rank"]),
            eval_score=float(data["eval_score"]),
            status=AdapterStatus(data["status"]),
            created_at=datetime.fromisoformat(data["created_at"]),
        )
