"""Central configuration for the EcoVision FastAPI backend.

All repository paths are resolved relative to ``REPO_ROOT`` derived from this
module's location, so the API behaves identically regardless of the caller's
current working directory and works across Linux and Windows path conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Literal

ProjectId = Literal["regression", "classification", "images"]

# backend/config.py -> backend -> repo root
REPO_ROOT: Path = Path(__file__).resolve().parents[1]

API_TITLE = "EcoVision Environmental ML Platform API"
API_VERSION = "1.0.0"
API_PREFIX = "/api/v1"
API_DESCRIPTION = (
    "Production-structured REST API serving real accepted EcoVision ML artifacts "
    "for Beijing Air Pollution Forecasting (A1 regression), Forest Cover Classification "
    "(A2 multiclass classification), and Plant Disease Leaf Classification "
    "(A3 image classification). All predictions delegate directly to the project "
    "inference modules without reimplementing preprocessing. No mock predictions, "
    "fabricated statistics, or calibrated-certainty claims are returned."
)

CANONICAL_PROJECTS: tuple[ProjectId, ...] = ("regression", "classification", "images")

# Default API upload and request-body limits (conservative; never exceed inference module limits).
DEFAULT_MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB (inference allows 64 MiB)
INFERENCE_MAX_IMAGE_BYTES = 64 * 1024 * 1024       # 64 MiB (src.images.inference)
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000              # matches src.images.inference
MULTIPART_OVERHEAD_BYTES = 1 * 1024 * 1024         # 1 MiB allowance for multipart headers/boundaries
DEFAULT_MAX_JSON_BODY_BYTES = 1 * 1024 * 1024      # 1 MiB (~90x larger than 168h A1 demo payload)

ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF"})
ALLOWED_IMAGE_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
        "image/tiff",
        "application/octet-stream",
    }
)

# Explicit development origins allowed by default for the future Vite frontend.
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)

# Default path relative to repo_root for compiled production frontend assets (never built at startup).
DEFAULT_FRONTEND_DIST_REL_PATH = "frontend/dist"

# Default path relative to repo_root for the preserved CP02 candidate uncertainty policy JSON.
# Read-only reference; experimental thresholding stays strictly DISABLED by default.
DEFAULT_IMAGE_UNCERTAINTY_POLICY_REL_PATH = (
    "docs/evidence/A5/CP02/local_qualification/uncertainty_policy_candidate.json"
)
DEFAULT_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED = False

# Experimental neural-knowledge analysis (A6). Strictly opt-in: disabled by default.
DEFAULT_NEURAL_KNOWLEDGE_ENABLED = False

# Default concurrency limit for CPU/RAM-intensive inference requests.
# Existing inference modules reload Joblib artifacts per request (A1: ~50 MB,
# A2: ~14 MB, A3: ~90 MB), so serializing heavy calls prevents memory spikes on
# constrained 2-core / ~3.8 GiB RAM hosts.
DEFAULT_MAX_CONCURRENT_INFERENCES = 1
DEFAULT_INFERENCE_TIMEOUT_SECONDS = 60.0

# Bounded resource limits for opt-in local dataset browsing (CP04).
DEFAULT_LOCAL_DATASET_BROWSER_ENABLED = True
DEFAULT_LOCAL_DATASET_PAGE_LIMIT = 12
MAX_LOCAL_DATASET_PAGE_LIMIT = 48
MAX_LOCAL_THUMBNAIL_PX = 160
MAX_LOCAL_THUMBNAIL_CACHE_ENTRIES = 256
MAX_LOCAL_IMAGE_FILE_BYTES = DEFAULT_MAX_IMAGE_UPLOAD_BYTES
MAX_LOCAL_STATION_CSV_BYTES = 25 * 1024 * 1024  # 25 MiB per station CSV (~2.7 MiB typical)
MAX_LOCAL_FOREST_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB for covtype.data (~75 MiB typical)


@dataclass(frozen=True)
class ProjectSpec:
    """Immutable specification of a canonical EcoVision ML project."""

    project: ProjectId
    title: str
    phase: str
    required_model_families: int
    model_rel_path: str
    metadata_rel_path: str
    results_rel_dir: str
    figures_rel_dir: str
    manifest_rel_path: str
    expected_artifact_sha256: str
    expected_artifact_size_bytes: int
    expected_selected_model_label: str
    selection_metric: str


PROJECT_SPECS: dict[ProjectId, ProjectSpec] = {
    "regression": ProjectSpec(
        project="regression",
        title="Air Pollution Forecasting (Beijing PM2.5)",
        phase="A1",
        required_model_families=6,
        model_rel_path="models/regression/best_model.joblib",
        metadata_rel_path="models/regression/metadata.json",
        results_rel_dir="results/regression",
        figures_rel_dir="results/regression/figures",
        manifest_rel_path="data/air_quality/manifest.json",
        expected_artifact_sha256="28b84ba98069bedff7afc48112ae1762ef94310027d80ce55a3048737518b002",
        expected_artifact_size_bytes=50036225,
        expected_selected_model_label="Random Forest",
        selection_metric="validation RMSE",
    ),
    "classification": ProjectSpec(
        project="classification",
        title="Forest Cover Classification (UCI Covertype)",
        phase="A2",
        required_model_families=6,
        model_rel_path="models/classification/best_model.joblib",
        metadata_rel_path="models/classification/metadata.json",
        results_rel_dir="results/classification",
        figures_rel_dir="results/classification/figures",
        manifest_rel_path="data/forest_cover/manifest.json",
        expected_artifact_sha256="f208b9803aaac05cfdcd522ec7244133fefd7493436ce121cd15533fd8008912",
        expected_artifact_size_bytes=14088049,
        expected_selected_model_label="HistGradientBoosting",
        selection_metric="validation macro_f1",
    ),
    "images": ProjectSpec(
        project="images",
        title="Plant Disease Image Classification (PlantVillage)",
        phase="A3",
        required_model_families=3,
        model_rel_path="models/images/best_model.joblib",
        metadata_rel_path="models/images/metadata.json",
        results_rel_dir="results/images",
        figures_rel_dir="results/images/figures",
        manifest_rel_path="data/plant_disease/manifest.json",
        expected_artifact_sha256="fa520efffc1e9f701a4572f822b594e9c6c03812885b47767652c971ff7e7f13",
        expected_artifact_size_bytes=90406263,
        expected_selected_model_label="RandomForestClassifier (full 1808-d feature vector)",
        selection_metric="validation macro_f1",
    ),
}

# Authoritative scientific qualifications preserved verbatim in intent from A1/A2/A3 evidence.
SCIENTIFIC_LIMITATIONS: dict[ProjectId, tuple[str, ...]] = {
    "regression": (
        "Mirror provenance: the official UCI host was unreachable in the acquisition sandbox; "
        "data came from a checksum-verified third-party mirror (Afkerian GitHub mirror, rev "
        "c9dad8478b813eccbd5da904b66d8c71c6ee6e36). Official UCI archive byte identity is "
        "NOT_VERIFIED because UCI publishes no authoritative archive checksum. License CC BY 4.0 "
        "was confirmed by central engineering review against the official UCI page.",
        "Training-source provenance discrepancy: models/regression/metadata.json records "
        "training_source_revision=202171f7af48fa2db262b103b079ffec9bf576d6 (the pre-R1 entry HEAD "
        "at notebook execution time), even though the artifact and metadata were generated during "
        "the A1-CP04-R1 run (trained_at=2026-12-14T18:48:00.543663+00:00) and subsequently committed "
        "at 6363bcdb5622ac24545ed9dc9d7354a8ffe09ed1. Historical metadata is preserved unmodified "
        "rather than retroactively rewritten.",
        "Chronological evaluation & prior test exposure: test metrics from an earlier pre-R1 "
        "revision were observed before strict target-time partition isolation (C01) was corrected. "
        "Published figures come from the fixed R1 protocol re-run and must not be claimed as a "
        "previously unseen, independent external test.",
        "Temporal and spatial scope: 1-hour-ahead horizon only across 12 fixed Beijing sites "
        "(2013-2017). Relationships may not transfer to later years or unseen stations.",
        "Evaluation populations: full test (n=61,711) and persistence-matched test (n=61,238) "
        "are kept strictly separate and never mixed. Persistence is a reference baseline, not one "
        "of the six required model families.",
        "History requirement: inference requires exactly 168 consecutive hourly trailing records "
        "ending at t-1h (Beijing local time, UTC+8). Missing history is never fabricated.",
    ),
    "classification": (
        "Acquisition provenance: official UCI and scikit-learn figshare transports were unreachable "
        "in the acquisition sandbox; data came from a hash-pinned GitHub mirror (Alsaxian/coverType) "
        "validated against official UCI covtype.info statistics.",
        "Historical test exposure: the held-out test partition was evaluated during a pre-freeze "
        "smoke run (capped grids) prior to the final executed notebook run (disclosed in A2-CP04-R1 "
        "and A2-CP04-R2). Reported test figures are held-out partition results under a fixed "
        "protocol, not an independent unseen-test validation.",
        "Geographic generalization limitation: random stratified group split over 30x30 m cells "
        "provides no spatial coordinates or geographic block IDs; spatial/block generalization is "
        "not evaluated and is not claimed.",
        "CSV precision note: val_macro_precision and val_macro_recall in "
        "results/classification/model_comparison.csv are four-decimal historical exports from the "
        "training execution, whereas models/classification/metadata.json holds full-precision values.",
        "Probability calibration: predicted probabilities come directly from model.predict_proba() "
        "and are NOT claimed to be calibrated certainty.",
        "Reference baseline: the majority-class predictor is reported separately as a reference "
        "baseline and is not counted among the six required trained model families.",
    ),
    "images": (
        "Laboratory vs. field limitation: the model was trained and evaluated on laboratory-style "
        "PlantVillage leaf photographs with controlled backgrounds and lighting. It is NOT "
        "independently validated for real agricultural field conditions.",
        "Prior test exposure: CP03 and R1 test partitions were previously observed before the final "
        "R2 execution. Test metrics must not be presented as a previously unseen external test.",
        "Incomplete verified physical-leaf identities: 40,483 eligible images map via the authors' "
        "leaf-map.json, 2,025 via verified aliases (Apple frogeye spot / Tomato target spot), "
        "1,563 via conservative inferred sequences, and 10,213 via derived filename keys "
        "(8,869 unverified singletons and 1,344 unverified non-singleton images). Inferred groups "
        "do not establish verified physical leaf independence.",
        "Remaining ambiguous grouping candidates: two GH_HL leaf-number filenames appear in "
        "Tomato___Late_blight while the documented GH_HL rule applies to Tomato___healthy "
        "(cb3bd866-dd84-4f7e-9226-b4a2a2c7f2ae___GH_HL Leaf 173.2.JPG and "
        "d674cbf6-0cdc-407a-97ea-c3f53f2c51e4___GH_HL Leaf 170.JPG). No cross-class edge is "
        "inferred because class labels conflict.",
        "Acquisition & redistribution: huggingface.co was unreachable in the acquisition sandbox, "
        "so data was acquired from the pinned official GitHub repository "
        "(spMohanty/PlantVillage-Dataset @ 7f7ecc7e1eaca78107e3affe7cb5abd9427e139a, raw/color only). "
        "Raw images are not redistributed in Git or served by this API.",
        "Confidence interpretation: confidence is the raw predicted-class probability from "
        "model.predict_proba() when available (null otherwise). Decision scores are never converted "
        "into probabilities. Probabilities are NOT calibrated certainty.",
    ),
}


def _parse_origins(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or DEFAULT_CORS_ORIGINS


def _parse_positive_int(raw: str | None, default: int, *, maximum: int | None = None) -> int:
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value <= 0:
        raise ValueError(f"Expected positive integer environment value, got {raw!r}.")
    if maximum is not None:
        return min(value, maximum)
    return value


def _parse_positive_float(raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    value = float(raw.strip())
    if value <= 0:
        raise ValueError(f"Expected positive float environment value, got {raw!r}.")
    return value


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the backend server."""

    repo_root: Path = REPO_ROOT
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    max_image_upload_bytes: int = DEFAULT_MAX_IMAGE_UPLOAD_BYTES
    multipart_overhead_bytes: int = MULTIPART_OVERHEAD_BYTES
    max_json_body_bytes: int = DEFAULT_MAX_JSON_BODY_BYTES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    max_concurrent_inferences: int = DEFAULT_MAX_CONCURRENT_INFERENCES
    inference_timeout_seconds: float = DEFAULT_INFERENCE_TIMEOUT_SECONDS
    verify_hashes_on_startup: bool = True
    frontend_dist_dir: Path | None = None
    experimental_image_uncertainty_enabled: bool = DEFAULT_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED
    image_uncertainty_policy_path: Path | None = None
    local_dataset_browser_enabled: bool = DEFAULT_LOCAL_DATASET_BROWSER_ENABLED
    local_plant_dataset_dir: Path | None = None
    local_air_quality_dir: Path | None = None
    local_forest_data_path: Path | None = None
    neural_knowledge_enabled: bool = DEFAULT_NEURAL_KNOWLEDGE_ENABLED
    neural_artifact_dir: Path | None = None
    neural_index_dir: Path | None = None
    neural_policy_path: Path | None = None
    neural_facts_path: Path | None = None

    @property
    def resolved_frontend_dist_dir(self) -> Path:
        """Return the resolved path to the production frontend build directory."""
        if self.frontend_dist_dir is not None:
            return self.frontend_dist_dir.resolve()
        return (self.repo_root / DEFAULT_FRONTEND_DIST_REL_PATH).resolve()

    @property
    def resolved_image_uncertainty_policy_path(self) -> Path:
        """Return the resolved read-only path to the CP02 uncertainty policy candidate JSON."""
        if self.image_uncertainty_policy_path is not None:
            return self.image_uncertainty_policy_path.resolve()
        return (self.repo_root / Path(*DEFAULT_IMAGE_UNCERTAINTY_POLICY_REL_PATH.split("/"))).resolve()

    @classmethod
    def from_env(cls, *, repo_root: Path | None = None) -> "Settings":
        resolved_root = (repo_root or REPO_ROOT).resolve()
        raw_dist = os.getenv("ECOVISION_FRONTEND_DIST_DIR")
        if raw_dist and raw_dist.strip():
            dist_path = Path(raw_dist.strip()).expanduser()
            resolved_dist = dist_path.resolve() if dist_path.is_absolute() else (resolved_root / dist_path).resolve()
        else:
            resolved_dist = (resolved_root / DEFAULT_FRONTEND_DIST_REL_PATH).resolve()
        raw_policy = os.getenv("ECOVISION_IMAGE_UNCERTAINTY_POLICY_PATH")
        if raw_policy and raw_policy.strip():
            policy_path = Path(raw_policy.strip()).expanduser()
            resolved_policy: Path | None = (
                policy_path.resolve()
                if policy_path.is_absolute()
                else (resolved_root / policy_path).resolve()
            )
        else:
            resolved_policy = None

        def _parse_optional_path(env_name: str) -> Path | None:
            raw_val = os.getenv(env_name)
            if not raw_val or not raw_val.strip():
                return None
            return Path(raw_val.strip()).expanduser()

        def _parse_repo_path(env_name: str) -> Path | None:
            path = _parse_optional_path(env_name)
            if path is None:
                return None
            return path.resolve() if path.is_absolute() else (resolved_root / path).resolve()

        return cls(
            repo_root=resolved_root,
            cors_origins=_parse_origins(os.getenv("ECOVISION_CORS_ORIGINS")),
            max_image_upload_bytes=_parse_positive_int(
                os.getenv("ECOVISION_MAX_IMAGE_UPLOAD_BYTES"),
                DEFAULT_MAX_IMAGE_UPLOAD_BYTES,
                maximum=INFERENCE_MAX_IMAGE_BYTES,
            ),
            multipart_overhead_bytes=_parse_positive_int(
                os.getenv("ECOVISION_MULTIPART_OVERHEAD_BYTES"),
                MULTIPART_OVERHEAD_BYTES,
                maximum=4 * 1024 * 1024,
            ),
            max_json_body_bytes=_parse_positive_int(
                os.getenv("ECOVISION_MAX_JSON_BODY_BYTES"),
                DEFAULT_MAX_JSON_BODY_BYTES,
                maximum=10 * 1024 * 1024,
            ),
            max_image_pixels=_parse_positive_int(
                os.getenv("ECOVISION_MAX_IMAGE_PIXELS"),
                DEFAULT_MAX_IMAGE_PIXELS,
                maximum=DEFAULT_MAX_IMAGE_PIXELS,
            ),
            max_concurrent_inferences=_parse_positive_int(
                os.getenv("ECOVISION_MAX_CONCURRENT_INFERENCES"),
                DEFAULT_MAX_CONCURRENT_INFERENCES,
            ),
            inference_timeout_seconds=_parse_positive_float(
                os.getenv("ECOVISION_INFERENCE_TIMEOUT_SECONDS"),
                DEFAULT_INFERENCE_TIMEOUT_SECONDS,
            ),
            verify_hashes_on_startup=_parse_bool(
                os.getenv("ECOVISION_VERIFY_HASHES_ON_STARTUP"),
                True,
            ),
            frontend_dist_dir=resolved_dist,
            experimental_image_uncertainty_enabled=_parse_bool(
                os.getenv("ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED"),
                DEFAULT_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED,
            ),
            image_uncertainty_policy_path=resolved_policy,
            local_dataset_browser_enabled=_parse_bool(
                os.getenv("ECOVISION_ENABLE_LOCAL_DATASET_BROWSER"),
                DEFAULT_LOCAL_DATASET_BROWSER_ENABLED,
            ),
            local_plant_dataset_dir=_parse_optional_path("ECOVISION_LOCAL_PLANT_DATASET_DIR"),
            local_air_quality_dir=_parse_optional_path("ECOVISION_LOCAL_AIR_QUALITY_DIR"),
            local_forest_data_path=_parse_optional_path("ECOVISION_LOCAL_FOREST_DATA_PATH"),
            neural_knowledge_enabled=_parse_bool(
                os.getenv("ECOVISION_ENABLE_NEURAL_KNOWLEDGE"),
                DEFAULT_NEURAL_KNOWLEDGE_ENABLED,
            ),
            neural_artifact_dir=_parse_repo_path("ECOVISION_NEURAL_ARTIFACT_DIR"),
            neural_index_dir=_parse_repo_path("ECOVISION_NEURAL_INDEX_DIR"),
            neural_policy_path=_parse_repo_path("ECOVISION_NEURAL_POLICY_PATH"),
            neural_facts_path=_parse_repo_path("ECOVISION_NEURAL_FACTS_PATH"),
        )
