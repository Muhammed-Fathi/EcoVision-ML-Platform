"""Read-only reporting service backed strictly by committed artifacts and results.

Features:
- Cross-checks metadata metrics against committed model_comparison.csv files.
- Separates reference baselines (A1 persistence, A2 majority) from required model
  families (6 regression + 6 classification + 3 images = 15 total).
- Strips the 8.8 MB per-file inventory array from PlantVillage manifest.json and
  caches the lightweight manifest summary keyed by (mtime_ns, size_bytes).
- Exposes strictly allowlisted PNG figure assets and rejects path traversal.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import threading
from typing import Any

from backend.config import (
    CANONICAL_PROJECTS,
    DEFAULT_MAX_IMAGE_PIXELS,
    DEFAULT_MAX_IMAGE_UPLOAD_BYTES,
    ALLOWED_IMAGE_FORMATS,
    PROJECT_SPECS,
    ProjectId,
    SCIENTIFIC_LIMITATIONS,
    Settings,
)
from backend.schemas.common import (
    DatasetDetailResponse,
    DatasetQualityResponse,
    DatasetSplitsResponse,
    DatasetSummary,
    DatasetsListResponse,
    FigureAsset,
    ModelComparisonResponse,
    ModelDetailResponse,
    ModelMetricsResponse,
    ModelSchemaResponse,
    ModelSummary,
    ModelsListResponse,
    NotFoundError,
    PathSecurityError,
)
from backend.services.artifacts import ArtifactRegistry
from backend.services.uncertainty import (
    build_policy_schema,
    validate_uncertainty_policy_binding,
)
from src.regression import features as reg_features

_A2_BASELINE_KEY = "majority_baseline"


def _parse_scalar(value: str | None) -> Any:
    if value is None:
        return None
    text = value.strip()
    if text == "":
        return None
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    # Attempt JSON object/list parsing for best_params column.
    if (text.startswith("{") and text.endswith("}")) or (
        text.startswith("[") and text.endswith("]")
    ):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    try:
        if any(ch in text for ch in (".", "e", "E")):
            num = float(text)
            return num if math.isfinite(num) else text
        return int(text)
    except ValueError:
        return text


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise NotFoundError(
            f"Published comparison file is missing: {path.name}.",
            code="RESULTS_UNAVAILABLE",
        )
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{k: _parse_scalar(v) for k, v in row.items()} for row in reader]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise NotFoundError(
            f"Published JSON result file is missing: {path.name}.",
            code="RESULTS_UNAVAILABLE",
        )
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise NotFoundError(
            f"Published JSON file is malformed: {path.name}.",
            code="RESULTS_INVALID",
        ) from exc
    if not isinstance(data, dict):
        raise NotFoundError(
            f"Published JSON file has unexpected root type: {path.name}.",
            code="RESULTS_INVALID",
        )
    return data


def _float_close(a: Any, b: Any, *, tol: float = 1e-9) -> bool:
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= tol


def _validate_asset_name(asset_name: str) -> str:
    if not asset_name or not asset_name.strip():
        raise PathSecurityError("Asset name must not be empty.")
    if "\x00" in asset_name:
        raise PathSecurityError("Asset name contains invalid null byte.")
    # Reject any directory separators, traversal tokens, or drive prefixes.
    if (
        "/" in asset_name
        or "\\" in asset_name
        or ".." in asset_name
        or ":" in asset_name
        or asset_name.startswith(".")
    ):
        raise PathSecurityError("Path traversal and directory separators are not allowed.")
    return asset_name


class ResultsService:
    """Service providing read-only access to published models, metrics, datasets, and figures."""

    def __init__(self, registry: ArtifactRegistry, settings: Settings | None = None) -> None:
        self.registry = registry
        self.settings = settings or Settings.from_env(repo_root=registry.repo_root)
        self._lock = threading.RLock()
        self._manifest_cache: dict[ProjectId, tuple[tuple[int, int], dict[str, Any]]] = {}

    def _get_manifest_summary(self, project: ProjectId) -> dict[str, Any]:
        paths = self.registry.paths_for(project)
        path = paths.manifest_path
        if not path.is_file():
            return {}
        st = path.stat()
        sig = (int(st.st_size), int(st.st_mtime_ns))
        with self._lock:
            cached = self._manifest_cache.get(project)
            if cached is not None and cached[0] == sig:
                return cached[1]
            raw = _read_json(path)
            # Strip huge per-file image inventory (8.8 MB for PlantVillage) from API responses.
            summary = {k: v for k, v in raw.items() if k != "inventory"}
            if "inventory" in raw and isinstance(raw["inventory"], dict):
                summary["inventory_omitted_count"] = raw["inventory"].get("row_count")
                summary["inventory_note"] = (
                    "Per-file inventory rows omitted from API response for payload bounds; "
                    "retained in committed data/plant_disease/manifest.json."
                )
            self._manifest_cache[project] = (sig, summary)
            return summary

    def _build_figure_allowlist(self, project: ProjectId) -> dict[str, Path]:
        figures_dir = self.registry.paths_for(project).figures_dir.resolve()
        if not figures_dir.is_dir():
            return {}
        allowlist: dict[str, Path] = {}
        for child in sorted(figures_dir.iterdir()):
            if child.suffix.lower() != ".png" or not child.is_file():
                continue
            resolved = child.resolve()
            try:
                resolved.relative_to(figures_dir)
            except ValueError:
                continue
            allowlist[child.name] = resolved
        return allowlist

    def list_figures(self, project: ProjectId) -> list[FigureAsset]:
        allowlist = self._build_figure_allowlist(project)
        assets: list[FigureAsset] = []
        for filename, resolved in allowlist.items():
            assets.append(
                FigureAsset(
                    asset_id=resolved.stem,
                    filename=filename,
                    url=f"/api/v1/datasets/{project}/figures/{filename}",
                    size_bytes=int(resolved.stat().st_size),
                    media_type="image/png",
                )
            )
        return assets

    def resolve_figure_path(self, project: ProjectId, asset_name: str) -> Path:
        clean_name = _validate_asset_name(asset_name)
        allowlist = self._build_figure_allowlist(project)
        resolved = allowlist.get(clean_name)
        if resolved is None:
            raise NotFoundError(
                f"Figure asset {clean_name!r} is not in the allowlist for project {project!r}.",
                code="ASSET_NOT_FOUND",
            )
        figures_dir = self.registry.paths_for(project).figures_dir.resolve()
        try:
            resolved.relative_to(figures_dir)
        except ValueError as exc:
            raise PathSecurityError("Resolved asset path escapes the allowed figures directory.") from exc
        if not resolved.is_file():
            raise NotFoundError(f"Figure asset {clean_name!r} not found.", code="ASSET_NOT_FOUND")
        return resolved

    def _split_comparison_rows(
        self, project: ProjectId
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        paths = self.registry.paths_for(project)
        all_rows = _read_csv_rows(paths.results_dir / "model_comparison.csv")
        trained: list[dict[str, Any]] = []
        baselines: list[dict[str, Any]] = []

        if project == "classification":
            for row in all_rows:
                if str(row.get("model_key", "")).lower() == _A2_BASELINE_KEY:
                    entry = dict(row)
                    entry["is_reference_baseline"] = True
                    baselines.append(entry)
                else:
                    trained.append(row)
        else:
            trained = all_rows
            if project == "regression":
                pers_path = paths.results_dir / "persistence_comparison.csv"
                if pers_path.is_file():
                    pers_rows = _read_csv_rows(pers_path)
                    for row in pers_rows:
                        if row.get("is_persistence") is True:
                            entry = dict(row)
                            entry["is_reference_baseline"] = True
                            entry["population"] = "matched_test"
                            baselines.append(entry)
        return trained, baselines

    def list_models(self) -> ModelsListResponse:
        summaries: list[ModelSummary] = []
        total_required = 0
        total_evaluated = 0
        for pid in CANONICAL_PROJECTS:
            spec = PROJECT_SPECS[pid]
            readiness = self.registry.get_status(pid)
            metadata = self.registry.get_metadata(pid) if readiness.metadata_valid else {}
            trained, _baselines = self._split_comparison_rows(pid)
            total_required += spec.required_model_families
            total_evaluated += len(trained)

            metrics = metadata.get("metrics", {}) if isinstance(metadata, dict) else {}
            val_metrics = metrics.get("validation", {}) if isinstance(metrics, dict) else {}
            test_key = "held_out_test" if pid == "images" else "test"
            test_metrics = metrics.get(test_key, {}) if isinstance(metrics, dict) else {}

            summaries.append(
                ModelSummary(
                    project=pid,
                    phase=spec.phase,
                    title=spec.title,
                    task_type=metadata.get("task_type") if metadata else None,
                    model_name=metadata.get("model_name") if metadata else None,
                    model_class=metadata.get("model_class") if metadata else None,
                    ready=readiness.ready,
                    artifact_status=readiness.status,
                    required_model_families=spec.required_model_families,
                    evaluated_model_families=len(trained),
                    selection_metric=spec.selection_metric,
                    artifact_path=spec.model_rel_path,
                    artifact_sha256_expected=spec.expected_artifact_sha256,
                    artifact_size_bytes_expected=spec.expected_artifact_size_bytes,
                    headline_validation_metrics=val_metrics,
                    headline_test_metrics=test_metrics,
                )
            )
        return ModelsListResponse(
            total_projects=len(summaries),
            total_required_model_families=total_required,
            total_evaluated_model_families=total_evaluated,
            models=summaries,
        )

    def get_model_detail(self, project: ProjectId) -> ModelDetailResponse:
        spec = PROJECT_SPECS[project]
        readiness = self.registry.get_status(project)
        metadata = self.registry.get_metadata(project)
        metrics = metadata.get("metrics", {})
        test_key = "held_out_test" if project == "images" else "test"

        feature_names = metadata.get("feature_names")
        class_names = metadata.get("class_names")
        feature_count = len(feature_names) if isinstance(feature_names, list) else (
            metadata.get("input_schema", {}).get("feature_dimension")
        )
        class_count = len(class_names) if isinstance(class_names, list) else None

        return ModelDetailResponse(
            project=project,
            phase=spec.phase,
            title=spec.title,
            task_type=str(metadata["task_type"]),
            model_name=str(metadata["model_name"]),
            model_library=metadata.get("model_library"),
            model_class=metadata.get("model_class"),
            target=str(metadata["target"]),
            random_state=metadata.get("random_state"),
            training_notebook=metadata.get("training_notebook"),
            trained_at=metadata.get("trained_at"),
            training_source_revision=metadata.get("training_source_revision"),
            artifact_publication_revision=metadata.get("artifact_publication_revision"),
            dataset_manifest=metadata.get("dataset_manifest"),
            feature_count=feature_count,
            class_count=class_count,
            selected_hyperparameters=metadata.get("selected_hyperparameters"),
            selection_metric=spec.selection_metric,
            has_predict_proba=metadata.get("has_predict_proba"),
            confidence_policy=metadata.get("confidence_policy"),
            artifact=readiness,
            validation_metrics=metrics.get("validation", {}),
            test_metrics=metrics.get(test_key, {}),
            notes=metadata.get("notes"),
            limitations=list(SCIENTIFIC_LIMITATIONS[project]),
            figures=self.list_figures(project),
        )

    def get_model_schema(self, project: ProjectId) -> ModelSchemaResponse:
        metadata = self.registry.get_metadata(project)
        extra: dict[str, Any] = {}

        if project == "regression":
            extra = {
                "engineered_feature_names": metadata.get("feature_names", []),
                "stations": list(reg_features.STATIONS),
                "wind_directions": list(reg_features.WIND_DIRECTIONS) + [None],
                "history_hours": reg_features.HISTORY_HOURS,
                "timezone": reg_features.BEIJING_TZ_NAME,
                "horizon_hours": 1,
                "target_definition": metadata.get("target_definition"),
                "ui_guidance": (
                    "Supply a verified 168-hour historical example from "
                    "GET /api/v1/datasets/regression/examples or valid consecutive hourly "
                    "measurements. Do not build a single-row form that omits history."
                ),
            }
        elif project == "classification":
            extra = {
                "feature_names": metadata.get("feature_names", []),
                "class_names": metadata.get("class_names", []),
                "class_label_map": metadata.get("class_label_map", {}),
                "range_guidance_note": (
                    "continuous_feature_ranges are observed training-dataset min/max values. "
                    "The existing src.classification.features.encode_user_record contract "
                    "enforces these bounds during encoding."
                ),
            }
        elif project == "images":
            paths = self.registry.paths_for("images")
            readiness = self.registry.get_status("images")
            binding = validate_uncertainty_policy_binding(
                settings=self.settings,
                metadata=metadata,
                model_path=paths.model_path,
                metadata_path=paths.metadata_path,
                actual_model_sha256=readiness.actual_sha256,
                actual_model_size_bytes=readiness.actual_size_bytes,
            )
            policy_schema = build_policy_schema(binding=binding, metadata=metadata)
            extra = {
                "class_names": metadata.get("class_names", []),
                "class_label_map": metadata.get("class_label_map", {}),
                "class_details": metadata.get("class_details", {}),
                "has_predict_proba": metadata.get("has_predict_proba"),
                "confidence_policy": metadata.get("confidence_policy"),
                "api_limits": {
                    "max_upload_bytes": self.settings.max_image_upload_bytes,
                    "max_upload_mib": round(self.settings.max_image_upload_bytes / (1024 * 1024), 2),
                    "max_image_pixels": self.settings.max_image_pixels,
                    "allowed_formats": sorted(ALLOWED_IMAGE_FORMATS),
                    "multipart_field_name": "file",
                },
                "inference_limits": metadata.get("input_schema", {}).get(
                    "limits",
                    {
                        "max_input_bytes": DEFAULT_MAX_IMAGE_UPLOAD_BYTES,
                        "max_image_pixels": DEFAULT_MAX_IMAGE_PIXELS,
                    },
                ),
                "field_limitation": (
                    "Model evaluated on laboratory-style PlantVillage images only; not "
                    "independently validated for real agricultural field conditions."
                ),
                "uncertainty_policy": policy_schema.model_dump(mode="json"),
            }

        return ModelSchemaResponse(
            project=project,
            task_type=str(metadata["task_type"]),
            model_name=str(metadata["model_name"]),
            input_schema=metadata.get("input_schema", {}),
            output_schema=metadata.get("output_schema", {}),
            extra=extra,
        )

    def get_model_metrics(self, project: ProjectId) -> ModelMetricsResponse:
        metadata = self.registry.get_metadata(project)
        trained, baselines = self._split_comparison_rows(project)
        best_rows = [r for r in trained if r.get("is_best") is True]
        best_csv = best_rows[0] if best_rows else None
        metrics = metadata.get("metrics", {})

        validation: dict[str, Any] = dict(metrics.get("validation", {}))
        test_key = "held_out_test" if project == "images" else "test"
        test: dict[str, Any] = dict(metrics.get(test_key, {}))
        additional_populations: dict[str, Any] = {}
        reference_baselines: dict[str, Any] = {}
        checks: dict[str, Any] = {}
        notes: list[str] = []

        if project == "regression":
            additional_populations = {
                "evaluation_populations": metrics.get("evaluation_populations"),
                "matched_test_records": metrics.get("matched_test_records"),
            }
            if best_csv is not None:
                additional_populations["selected_model_test_matched"] = {
                    "population_n": best_csv.get("test_matched_population_n"),
                    "MAE": best_csv.get("test_matched_MAE"),
                    "MSE": best_csv.get("test_matched_MSE"),
                    "RMSE": best_csv.get("test_matched_RMSE"),
                    "R2": best_csv.get("test_matched_R2"),
                }
            reference_baselines = {
                "persistence_test_matched": metrics.get("persistence_test_matched"),
                "note": "Persistence baseline is defined only on matched_test (n=61,238) and is not one of the 6 model families.",
            }
            if best_csv is not None:
                for m_key, c_key in (
                    ("MAE", "validation_MAE"),
                    ("MSE", "validation_MSE"),
                    ("RMSE", "validation_RMSE"),
                    ("R2", "validation_R2"),
                ):
                    checks[f"validation.{m_key}"] = _float_close(validation.get(m_key), best_csv.get(c_key))
                for m_key, c_key in (
                    ("MAE", "test_MAE"),
                    ("MSE", "test_MSE"),
                    ("RMSE", "test_RMSE"),
                    ("R2", "test_R2"),
                ):
                    checks[f"test.{m_key}"] = _float_close(test.get(m_key), best_csv.get(c_key))
            selection_metric = str(metrics.get("selection_metric", "validation RMSE"))
        elif project == "classification":
            if baselines:
                reference_baselines = {
                    "majority_baseline": baselines[0],
                    "note": "Majority baseline is reported separately and is not counted among the 6 trained model families.",
                }
            if best_csv is not None:
                for m_key, c_key in (
                    ("accuracy", "val_accuracy"),
                    ("balanced_accuracy", "val_balanced_accuracy"),
                    ("macro_f1", "val_macro_f1"),
                    ("weighted_f1", "val_weighted_f1"),
                ):
                    checks[f"validation.{m_key}"] = _float_close(validation.get(m_key), best_csv.get(c_key))
                # A2 val_macro_precision / val_macro_recall in CSV are 4-decimal historical exports.
                for m_key, c_key in (
                    ("macro_precision", "val_macro_precision"),
                    ("macro_recall", "val_macro_recall"),
                ):
                    checks[f"validation.{m_key}_4dp_csv_export"] = _float_close(
                        validation.get(m_key), best_csv.get(c_key), tol=1e-4
                    )
                for m_key, c_key in (
                    ("accuracy", "test_accuracy"),
                    ("balanced_accuracy", "test_balanced_accuracy"),
                    ("macro_precision", "test_macro_precision"),
                    ("macro_recall", "test_macro_recall"),
                    ("macro_f1", "test_macro_f1"),
                    ("weighted_f1", "test_weighted_f1"),
                ):
                    checks[f"test.{m_key}"] = _float_close(test.get(m_key), best_csv.get(c_key))
                notes.append(
                    "val_macro_precision and val_macro_recall in results/classification/model_comparison.csv "
                    "are historical 4-decimal exports; checked within 1e-4 against full-precision metadata values."
                )
            selection_metric = str(metrics.get("selection_criterion", "macro_f1 (validation partition)"))
        else:
            additional_populations = {"tuning_cv": metrics.get("tuning_cv")}
            if best_csv is not None:
                for m_key in (
                    "accuracy",
                    "balanced_accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                ):
                    checks[f"validation.{m_key}"] = _float_close(
                        validation.get(m_key), best_csv.get(f"validation_{m_key}")
                    )
                    checks[f"test.{m_key}"] = _float_close(
                        test.get(m_key), best_csv.get(f"test_{m_key}")
                    )
            selection_metric = str(metrics.get("selection_metric", "macro_f1"))

        all_match = bool(checks) and all(checks.values())
        return ModelMetricsResponse(
            project=project,
            model_name=str(metadata["model_name"]),
            selection_metric=selection_metric,
            validation=validation,
            test=test,
            additional_populations=additional_populations,
            reference_baselines=reference_baselines,
            cross_check={
                "matches_comparison_csv": all_match,
                "comparison_file": f"results/{project}/model_comparison.csv",
                "checks": checks,
                "notes": notes,
            },
            limitations=list(SCIENTIFIC_LIMITATIONS[project]),
        )

    def get_model_comparison(self, project: ProjectId) -> ModelComparisonResponse:
        spec = PROJECT_SPECS[project]
        trained, baselines = self._split_comparison_rows(project)
        selected_model: str | None = None
        for row in trained:
            if row.get("is_best") is True:
                selected_model = str(row.get("model_title") or row.get("model_name"))
                break

        notes: list[str] = []
        if project == "regression":
            notes.append(
                "Full test (n=61,711, test_* columns) and matched test (n=61,238, test_matched_* columns) "
                "are distinct evaluation populations and must never be mixed."
            )
            notes.append("Persistence baseline is separated under reference_baselines and not counted among the 6 models.")
        elif project == "classification":
            notes.append(
                "Majority Baseline (reference) is separated under reference_baselines and not counted among the 6 trained models."
            )
            notes.append(
                "val_macro_precision and val_macro_recall in model_comparison.csv are 4-decimal historical exports."
            )
        else:
            notes.append("All 3 evaluated image models use the same R2 group-aware split and 1808-d features.")

        return ModelComparisonResponse(
            project=project,
            phase=spec.phase,
            required_model_families=spec.required_model_families,
            evaluated_model_families=len(trained),
            selected_model=selected_model,
            selection_metric=spec.selection_metric,
            models=trained,
            reference_baselines=baselines,
            source_file=f"results/{project}/model_comparison.csv",
            notes=notes,
        )

    def list_datasets(self) -> DatasetsListResponse:
        summaries: list[DatasetSummary] = []
        for pid in CANONICAL_PROJECTS:
            spec = PROJECT_SPECS[pid]
            paths = self.registry.paths_for(pid)
            quality = _read_json(paths.results_dir / "data_quality.json")
            splits = _read_json(paths.results_dir / "split_summary.json")
            manifest = self._get_manifest_summary(pid)

            license_val = _extract_license(pid, manifest)
            summaries.append(
                DatasetSummary(
                    project=pid,
                    phase=spec.phase,
                    dataset_name=str(quality.get("dataset_name") or manifest.get("dataset_name") or spec.title),
                    source_url=quality.get("source_url") or manifest.get("source_url"),
                    license=license_val,
                    record_count_before=quality.get("record_count_before"),
                    record_count_after=quality.get("record_count_after"),
                    train_count=splits.get("train_count"),
                    validation_count=splits.get("validation_count"),
                    test_count=splits.get("test_count"),
                    split_strategy=splits.get("strategy"),
                )
            )
        return DatasetsListResponse(total_datasets=len(summaries), datasets=summaries)

    def get_dataset_detail(self, project: ProjectId) -> DatasetDetailResponse:
        spec = PROJECT_SPECS[project]
        paths = self.registry.paths_for(project)
        quality = _read_json(paths.results_dir / "data_quality.json")
        splits = _read_json(paths.results_dir / "split_summary.json")
        manifest = self._get_manifest_summary(project)

        attribution: dict[str, Any] = {}
        acquisition: dict[str, Any] = {}
        if project == "regression":
            attribution = manifest.get("attribution", {})
            acquisition = manifest.get("acquisition", {})
        elif project == "classification":
            attribution = {
                "source_url": manifest.get("source_url"),
                "doi": manifest.get("doi"),
                "license": manifest.get("license"),
            }
            acquisition = manifest.get("acquired_via", {})
        else:
            attribution = manifest.get("license_and_attribution", {})
            acquisition = manifest.get("acquisition", {})

        counts: dict[str, Any] = {
            "record_count_before": quality.get("record_count_before"),
            "record_count_after": quality.get("record_count_after"),
            "train_count": splits.get("train_count"),
            "validation_count": splits.get("validation_count"),
            "test_count": splits.get("test_count"),
            "total_count": splits.get("total_count"),
        }
        if isinstance(splits.get("counts"), dict):
            counts["detailed_counts"] = splits["counts"]

        source_url = quality.get("source_url") or manifest.get("source_url")
        if source_url is None and isinstance(manifest.get("source"), dict):
            source_url = manifest["source"].get("official_author_repository")

        return DatasetDetailResponse(
            project=project,
            phase=spec.phase,
            dataset_name=str(quality.get("dataset_name") or manifest.get("dataset_name") or spec.title),
            source_url=source_url,
            license=_extract_license(project, manifest),
            attribution=attribution,
            acquisition=acquisition,
            counts=counts,
            preprocessing_summary=list(quality.get("steps", [])),
            split_strategy=splits.get("strategy"),
            manifest_summary=manifest,
            limitations=list(SCIENTIFIC_LIMITATIONS[project]),
            figures=self.list_figures(project),
        )

    def get_dataset_quality(self, project: ProjectId) -> DatasetQualityResponse:
        paths = self.registry.paths_for(project)
        quality = _read_json(paths.results_dir / "data_quality.json")
        return DatasetQualityResponse(
            project=project,
            source_file=f"results/{project}/data_quality.json",
            dataset_name=quality.get("dataset_name"),
            source_url=quality.get("source_url"),
            record_count_before=quality.get("record_count_before"),
            record_count_after=quality.get("record_count_after"),
            missing_values_before=quality.get("missing_values_before"),
            missing_values_after=quality.get("missing_values_after"),
            duplicate_count_before=quality.get("duplicate_count_before"),
            duplicate_count_after=quality.get("duplicate_count_after"),
            steps=list(quality.get("steps", [])),
            notes=quality.get("notes"),
            details=quality,
        )

    def get_dataset_splits(self, project: ProjectId) -> DatasetSplitsResponse:
        paths = self.registry.paths_for(project)
        splits = _read_json(paths.results_dir / "split_summary.json")

        grouping_audit_summary: dict[str, Any] | None = None
        if project == "images":
            audit_path = paths.results_dir / "grouping_audit.json"
            if audit_path.is_file():
                audit = _read_json(audit_path)
                grouping_audit_summary = {
                    "source_file": "results/images/grouping_audit.json",
                    "source_counts": audit.get("source_counts"),
                    "remaining_unverified_non_singleton_images": audit.get(
                        "remaining_unverified_non_singleton_images"
                    ),
                    "remaining_unverified_singleton_images": audit.get(
                        "remaining_unverified_singleton_images"
                    ),
                    "cross_class_ambiguous_candidates": audit.get(
                        "cross_class_ambiguous_candidates"
                    ),
                    "unresolved_note": audit.get("unresolved_note"),
                    "split_digest": audit.get("split_digest"),
                }

        return DatasetSplitsResponse(
            project=project,
            source_file=f"results/{project}/split_summary.json",
            strategy=splits.get("strategy"),
            random_state=splits.get("random_state"),
            train_count=splits.get("train_count"),
            validation_count=splits.get("validation_count"),
            test_count=splits.get("test_count"),
            total_count=splits.get("total_count"),
            details=splits,
            grouping_audit_summary=grouping_audit_summary,
            limitations=list(SCIENTIFIC_LIMITATIONS[project]),
        )


def _extract_license(project: ProjectId, manifest: dict[str, Any]) -> str | None:
    if project == "regression":
        attr = manifest.get("attribution")
        return attr.get("license") if isinstance(attr, dict) else None
    if project == "classification":
        return manifest.get("license")
    attr = manifest.get("license_and_attribution")
    return attr.get("upstream_dataset_card_license") if isinstance(attr, dict) else None
