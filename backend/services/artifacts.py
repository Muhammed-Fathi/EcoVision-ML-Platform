"""Read-only artifact registry and runtime integrity verifier for EcoVision.

Verifies required model binaries, metadata JSON files, schema validity (reusing
each project's own inference metadata validator), file sizes, and SHA-256
hashes without downloading, training, modifying, or caching loaded Joblib
models globally.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any

from backend.config import (
    CANONICAL_PROJECTS,
    PROJECT_SPECS,
    ProjectId,
    ProjectSpec,
    REPO_ROOT,
)
from backend.schemas.common import ArtifactUnavailableError, NotFoundError, ProjectReadiness
from src.classification import inference as clf_inference
from src.images import inference as img_inference
from src.regression import inference as reg_inference

_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming reads

_METADATA_VALIDATORS = {
    "regression": reg_inference._validate_metadata,
    "classification": clf_inference._validate_metadata,
    "images": img_inference._validate_metadata,
}


@dataclass(frozen=True)
class ArtifactPaths:
    model_path: Path
    metadata_path: Path
    results_dir: Path
    figures_dir: Path
    manifest_path: Path


@dataclass
class _VerifiedEntry:
    status: ProjectReadiness
    metadata: dict[str, Any] | None
    model_sig: tuple[int, int] | None  # (size_bytes, mtime_ns)
    metadata_sig: tuple[int, int] | None


def validate_project_id(project: str) -> ProjectId:
    """Validate and narrow a raw route parameter to a canonical project ID."""
    if project not in PROJECT_SPECS:
        raise NotFoundError(
            f"Unknown project identifier {project!r}. "
            f"Valid identifiers: {list(CANONICAL_PROJECTS)}.",
            code="UNKNOWN_PROJECT",
        )
    return project  # type: ignore[return-value]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _posix_rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class ArtifactRegistry:
    """Read-only registry tracking integrity and readiness of all 3 model artifacts."""

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        specs: dict[ProjectId, ProjectSpec] | None = None,
        verify_hashes: bool = True,
    ) -> None:
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.specs = specs if specs is not None else PROJECT_SPECS
        self.verify_hashes = verify_hashes
        self._lock = threading.RLock()
        self._entries: dict[ProjectId, _VerifiedEntry] = {}

    def paths_for(self, project: ProjectId) -> ArtifactPaths:
        spec = self.specs[project]
        return ArtifactPaths(
            model_path=(self.repo_root / Path(*spec.model_rel_path.split("/"))).resolve(),
            metadata_path=(self.repo_root / Path(*spec.metadata_rel_path.split("/"))).resolve(),
            results_dir=(self.repo_root / Path(*spec.results_rel_dir.split("/"))).resolve(),
            figures_dir=(self.repo_root / Path(*spec.figures_rel_dir.split("/"))).resolve(),
            manifest_path=(self.repo_root / Path(*spec.manifest_rel_path.split("/"))).resolve(),
        )

    def _verify_one(self, project: ProjectId, *, force_hash: bool = True) -> _VerifiedEntry:
        spec = self.specs[project]
        paths = self.paths_for(project)
        t0 = time.perf_counter()
        errors: list[str] = []

        model_exists = paths.model_path.is_file()
        metadata_exists = paths.metadata_path.is_file()
        metadata_valid = False
        metadata: dict[str, Any] | None = None

        model_sig = _file_sig(paths.model_path) if model_exists else None
        metadata_sig = _file_sig(paths.metadata_path) if metadata_exists else None

        actual_size: int | None = None
        size_match: bool | None = None
        actual_sha: str | None = None
        sha_match: bool | None = None

        # 1. Validate metadata first (safe JSON parse + project contract validator).
        if not metadata_exists:
            errors.append(f"Missing metadata file: {spec.metadata_rel_path}")
        else:
            try:
                raw_text = paths.metadata_path.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Metadata JSON root must be an object/dict.")
                validator = _METADATA_VALIDATORS[project]
                metadata = validator(parsed)
                metadata_valid = True
            except UnicodeDecodeError as exc:
                errors.append(f"Metadata file is not valid UTF-8: {exc}")
            except json.JSONDecodeError as exc:
                errors.append(f"Metadata file is not valid JSON: {exc.msg} (line {exc.lineno})")
            except ValueError as exc:
                errors.append(f"Invalid metadata schema: {exc}")

        # 2. Verify model artifact existence, size, and SHA-256.
        if not model_exists:
            errors.append(f"Missing model artifact: {spec.model_rel_path}")
        else:
            actual_size = model_sig[0] if model_sig is not None else None
            size_match = actual_size == spec.expected_artifact_size_bytes
            if not size_match:
                errors.append(
                    f"Model artifact size mismatch: expected {spec.expected_artifact_size_bytes} bytes, "
                    f"found {actual_size} bytes."
                )

            if force_hash:
                try:
                    actual_sha = _sha256_file(paths.model_path)
                    sha_match = actual_sha.lower() == spec.expected_artifact_sha256.lower()
                    if not sha_match:
                        errors.append(
                            f"Model artifact SHA-256 mismatch: expected {spec.expected_artifact_sha256}, "
                            f"found {actual_sha}."
                        )
                except OSError as exc:
                    sha_match = False
                    errors.append(f"Failed to read model artifact for hashing: {exc}")

            # Cross-check metadata-declared hash/size if present (A1 & A3 declare them).
            if metadata is not None:
                meta_sha = metadata.get("artifact_sha256")
                if isinstance(meta_sha, str) and meta_sha.strip():
                    if meta_sha.lower() != spec.expected_artifact_sha256.lower():
                        errors.append(
                            f"Metadata artifact_sha256 ({meta_sha}) disagrees with approved "
                            f"expected SHA-256 ({spec.expected_artifact_sha256})."
                        )
                    elif actual_sha is not None and actual_sha.lower() != meta_sha.lower():
                        errors.append(
                            f"Actual artifact SHA-256 ({actual_sha}) disagrees with metadata "
                            f"artifact_sha256 ({meta_sha})."
                        )
                meta_size = metadata.get("artifact_size_bytes")
                if isinstance(meta_size, int) and not isinstance(meta_size, bool):
                    if meta_size != spec.expected_artifact_size_bytes:
                        errors.append(
                            f"Metadata artifact_size_bytes ({meta_size}) disagrees with approved "
                            f"expected size ({spec.expected_artifact_size_bytes})."
                        )
                    elif actual_size is not None and actual_size != meta_size:
                        errors.append(
                            f"Actual artifact size ({actual_size}) disagrees with metadata "
                            f"artifact_size_bytes ({meta_size})."
                        )

        # 3. Determine overall status honestly.
        if not model_exists:
            state = "missing_artifact"
        elif not metadata_exists:
            state = "missing_metadata"
        elif not metadata_valid:
            state = "invalid_metadata"
        elif size_match is False or sha_match is False or errors:
            state = "integrity_mismatch"
        elif not force_hash:
            state = "unverified"
        else:
            state = "ready"

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        readiness = ProjectReadiness(
            project=project,
            ready=(state == "ready"),
            status=state,
            model_exists=model_exists,
            metadata_exists=metadata_exists,
            metadata_valid=metadata_valid,
            expected_sha256=spec.expected_artifact_sha256,
            actual_sha256=actual_sha,
            sha256_match=sha_match,
            expected_size_bytes=spec.expected_artifact_size_bytes,
            actual_size_bytes=actual_size,
            size_match=size_match,
            artifact_path=_posix_rel(paths.model_path, self.repo_root),
            metadata_path=_posix_rel(paths.metadata_path, self.repo_root),
            model_name=metadata.get("model_name") if metadata else None,
            model_class=metadata.get("model_class") if metadata else None,
            task_type=metadata.get("task_type") if metadata else None,
            verified_at_utc=_utc_now_iso(),
            verification_duration_ms=duration_ms,
            errors=errors,
        )
        return _VerifiedEntry(
            status=readiness,
            metadata=metadata,
            model_sig=model_sig,
            metadata_sig=metadata_sig,
        )

    def refresh(self, project: ProjectId | None = None, *, force_hash: bool = True) -> None:
        with self._lock:
            targets = (project,) if project is not None else CANONICAL_PROJECTS
            for pid in targets:
                self._entries[pid] = self._verify_one(pid, force_hash=force_hash)

    def _get_entry(self, project: ProjectId, *, allow_hash_on_change: bool = True) -> _VerifiedEntry:
        with self._lock:
            entry = self._entries.get(project)
            paths = self.paths_for(project)
            current_model_sig = _file_sig(paths.model_path)
            current_metadata_sig = _file_sig(paths.metadata_path)
            if (
                entry is None
                or entry.model_sig != current_model_sig
                or entry.metadata_sig != current_metadata_sig
                or (entry.status.status == "unverified" and allow_hash_on_change and self.verify_hashes)
            ):
                entry = self._verify_one(project, force_hash=self.verify_hashes or allow_hash_on_change)
                self._entries[project] = entry
            return entry

    def initialize(self) -> None:
        """Verify all registered artifacts at application startup."""
        self.refresh(force_hash=self.verify_hashes)

    def get_status(self, project: ProjectId) -> ProjectReadiness:
        return self._get_entry(project).status

    def get_all_statuses(self) -> dict[ProjectId, ProjectReadiness]:
        return {pid: self.get_status(pid) for pid in CANONICAL_PROJECTS}

    def is_all_ready(self) -> bool:
        return all(status.ready for status in self.get_all_statuses().values())

    def get_metadata(self, project: ProjectId) -> dict[str, Any]:
        entry = self._get_entry(project)
        if entry.metadata is None:
            raise ArtifactUnavailableError(
                f"Metadata for project {project!r} is unavailable or invalid.",
                code="INVALID_METADATA" if entry.status.metadata_exists else "ARTIFACT_UNAVAILABLE",
                details={"project": project, "status": entry.status.status, "errors": entry.status.errors},
            )
        return entry.metadata

    def require_ready(self, project: ProjectId) -> tuple[ArtifactPaths, dict[str, Any], ProjectReadiness]:
        entry = self._get_entry(project, allow_hash_on_change=True)
        if not entry.status.ready or entry.metadata is None:
            code = (
                "INVALID_METADATA"
                if entry.status.status == "invalid_metadata"
                else "ARTIFACT_INTEGRITY_ERROR"
                if entry.status.status == "integrity_mismatch"
                else "ARTIFACT_UNAVAILABLE"
            )
            raise ArtifactUnavailableError(
                f"Model artifact for project {project!r} is not ready ({entry.status.status}).",
                code=code,
                details={
                    "project": project,
                    "status": entry.status.status,
                    "errors": entry.status.errors,
                },
            )
        return self.paths_for(project), entry.metadata, entry.status
