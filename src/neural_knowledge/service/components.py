"""Lazy, fail-closed loading of the sibling neural-knowledge modules.

The call signatures used here are exactly the CP00 v1 interfaces:

* ``NeuralRuntime.load(artifact_dir, device="cpu")`` (CP01)
* ``CaseIndex.load(index_dir, expected_model_sha256, split_manifest)`` (CP02)
* ``load_facts(path, class_names)`` and ``reason(prediction, cases, policy=...)`` (CP02)
* ``explain(runtime, image, class_id)`` (CP03)

Nothing here substitutes a stand-in for a missing module or artifact. Every
failure becomes an explicit ``missing`` or ``invalid`` component state with a
path-free message; details go to the server log only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import importlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Literal

from src.neural_knowledge.service.cases import CaseLookup
from src.neural_knowledge.service.config import NeuralServiceConfig

logger = logging.getLogger("ecovision.neural_knowledge")

RUNTIME_MODULE = "src.neural_knowledge.model.runtime"
RETRIEVAL_MODULE = "src.neural_knowledge.knowledge.retrieval"
FACTS_MODULE = "src.neural_knowledge.knowledge.facts"
REASONING_MODULE = "src.neural_knowledge.knowledge.reasoning"
GRADCAM_MODULE = "src.neural_knowledge.xai.gradcam"

MODEL_FILES = ("metadata.json", "best_model.pt", "artifact_manifest.json")
INDEX_FILES = ("cases.jsonl", "case_embeddings.npz")
SCORE_TYPES = ("softmax_uncalibrated", "temperature_scaled_softmax")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_JSON_BYTES = 1024 * 1024

ComponentStatusValue = Literal["ok", "missing", "invalid", "not_checked"]


@dataclass(frozen=True)
class ComponentState:
    status: ComponentStatusValue
    detail: str


NOT_CHECKED = ComponentState("not_checked", "Not checked.")


@dataclass
class LoadedComponents:
    model: ComponentState
    case_index: ComponentState = NOT_CHECKED
    policy_state: ComponentState = NOT_CHECKED
    facts_state: ComponentState = NOT_CHECKED
    attribution: ComponentState = NOT_CHECKED
    runtime: Any = None
    score_type: str | None = None
    class_names: tuple[str, ...] = ()
    index: Any = None
    case_lookup: CaseLookup | None = None
    reason_fn: Callable[..., Any] | None = None
    policy: dict[str, Any] | None = None
    # Exact bytes of the validation report bound to ``policy`` (CP05B). The
    # reasoning gate re-verifies them on every request; ``None`` fails closed
    # for any reviewed policy.
    validation_report: bytes | None = None
    facts: Mapping[str, Any] | None = None
    explain_fn: Callable[..., Any] | None = None


class _LoadFailure(Exception):
    def __init__(self, status: ComponentStatusValue, detail: str) -> None:
        super().__init__(detail)
        self.state = ComponentState(status, detail)


def _import_attr(module_name: str, attr: str, label: str) -> Any:
    """Import ``module_name.attr`` distinguishing a missing module from a broken one."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if module_name == missing or module_name.startswith(f"{missing}."):
            raise _LoadFailure("missing", f"The {label} module is not installed in this deployment.") from exc
        raise _LoadFailure("missing", f"A required runtime dependency is not installed: {missing}.") from exc
    except Exception as exc:
        logger.exception("Import of %s failed.", module_name)
        raise _LoadFailure("invalid", f"The {label} module failed to import.") from exc
    value = getattr(module, attr, None)
    if value is None:
        raise _LoadFailure("invalid", f"The {label} module does not provide the expected interface.")
    return value


def _read_json(path: Path) -> Any:
    if path.stat().st_size > _MAX_JSON_BYTES:
        raise ValueError("JSON file exceeds the size limit")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_runtime(config: NeuralServiceConfig) -> tuple[Any, str, tuple[str, ...]]:
    runtime_cls = _import_attr(RUNTIME_MODULE, "NeuralRuntime", "neural model runtime")
    if not all((config.artifact_dir / name).is_file() for name in MODEL_FILES):
        raise _LoadFailure(
            "missing",
            "No neural model artifacts are present (metadata.json, best_model.pt and "
            "artifact_manifest.json are required in the artifact directory).",
        )
    try:
        runtime = runtime_cls.load(config.artifact_dir, device="cpu")
        class_names = tuple(runtime.class_names)
        model_sha256 = str(runtime.model_sha256)
        score_type = getattr(runtime, "score_type", None)
        if score_type is None:
            score_type = _read_json(config.artifact_dir / "metadata.json").get("score_type")
    except ModuleNotFoundError as exc:
        raise _LoadFailure("missing", f"A required runtime dependency is not installed: {exc.name}.") from exc
    except FileNotFoundError as exc:
        logger.warning("Neural artifacts incomplete: %s", type(exc).__name__)
        raise _LoadFailure("missing", "A required neural model artifact file is missing.") from exc
    except Exception as exc:
        logger.exception("Neural artifact verification failed.")
        raise _LoadFailure("invalid", "Neural model artifacts failed verification and were not loaded.") from exc

    try:
        canonical = tuple(_read_json(config.class_map_path)["class_names"])
    except Exception as exc:
        logger.exception("Canonical class map unavailable.")
        raise _LoadFailure("invalid", "The canonical class map could not be read.") from exc
    if class_names != canonical:
        raise _LoadFailure("invalid", "Neural model class order does not match the canonical class map.")
    if not _SHA256_RE.match(model_sha256):
        raise _LoadFailure("invalid", "Neural model checksum is not a SHA-256 digest.")
    if score_type not in SCORE_TYPES:
        raise _LoadFailure("invalid", "Neural model metadata declares an unsupported score type.")
    return runtime, str(score_type), class_names


def _load_case_index(
    config: NeuralServiceConfig, model_sha256: str, class_names: tuple[str, ...]
) -> tuple[Any, CaseLookup]:
    index_cls = _import_attr(RETRIEVAL_MODULE, "CaseIndex", "case retrieval")
    if config.index_dir is None:
        raise _LoadFailure("missing", "No case index is configured (ECOVISION_NEURAL_INDEX_DIR).")
    if not all((config.index_dir / name).is_file() for name in INDEX_FILES):
        raise _LoadFailure("missing", "Case index files are missing from the configured directory.")
    try:
        index = index_cls.load(config.index_dir, model_sha256, config.split_manifest_path)
        lookup = CaseLookup.load(config.index_dir / "cases.jsonl", class_names)
    except ModuleNotFoundError as exc:
        raise _LoadFailure("missing", f"A required runtime dependency is not installed: {exc.name}.") from exc
    except Exception as exc:
        logger.exception("Case index verification failed.")
        raise _LoadFailure("invalid", "The case index failed verification and was not loaded.") from exc
    return index, lookup


VALIDATION_REPORT_NAME = "validation_report.json"
_MAX_REPORT_BYTES = 4 * 1024 * 1024


def _load_policy(config: NeuralServiceConfig) -> tuple[dict[str, Any], bytes | None]:
    """Load the policy and, when present, its sibling validation report.

    CP05B: ``select_policy`` writes ``policy_candidate.json`` and
    ``validation_report.json`` into one directory, so the report is expected
    beside the configured policy file. A reviewed+enabled policy without a
    sibling report — or with one that fails ``verify_validation_evidence``
    (hash, bindings or selected thresholds) — is rejected as invalid and no
    policy is handed to reasoning. Unreviewed policies load as before and
    still cannot support a result.
    """
    if config.policy_path is None:
        raise _LoadFailure(
            "missing",
            "No decision policy is configured (ECOVISION_NEURAL_POLICY_PATH); "
            "results cannot be reported as supported.",
        )
    try:
        policy = _read_json(config.policy_path)
    except FileNotFoundError as exc:
        raise _LoadFailure("missing", "The configured decision policy file was not found.") from exc
    except Exception as exc:
        logger.exception("Decision policy unreadable.")
        raise _LoadFailure("invalid", "The decision policy file is unreadable or too large.") from exc
    if not isinstance(policy, dict):
        raise _LoadFailure("invalid", "The decision policy must be a JSON object.")

    report_path = config.policy_path.with_name(VALIDATION_REPORT_NAME)
    report_bytes: bytes | None = None
    if report_path.is_file():
        try:
            if report_path.stat().st_size > _MAX_REPORT_BYTES:
                raise ValueError("validation report exceeds the size limit")
            report_bytes = report_path.read_bytes()
        except Exception as exc:
            logger.exception("Validation report unreadable.")
            raise _LoadFailure("invalid", "The validation report is unreadable or too large.") from exc

    reviewed = policy.get("status") == "REVIEWED" and policy.get("enabled") is True
    if reviewed and report_bytes is None:
        raise _LoadFailure(
            "invalid",
            "The reviewed decision policy has no sibling validation report "
            f"({VALIDATION_REPORT_NAME}); it cannot be verified.",
        )
    if report_bytes is not None:
        verifier = None
        try:
            verifier = getattr(importlib.import_module(REASONING_MODULE), "verify_validation_evidence", None)
        except Exception:  # a stub/older reasoning module without the verifier
            verifier = None
        if verifier is None:
            if reviewed:
                raise _LoadFailure(
                    "invalid",
                    "Validation evidence verification is unavailable; the reviewed policy was not loaded.",
                )
        elif verifier(policy, report_bytes) is not None:
            logger.warning("Decision policy does not verify against its validation report.")
            raise _LoadFailure(
                "invalid",
                "The decision policy does not match its validation report and was not loaded.",
            )
    return policy, report_bytes


def _load_facts(config: NeuralServiceConfig, class_names: tuple[str, ...]) -> Mapping[str, Any]:
    load_facts = _import_attr(FACTS_MODULE, "load_facts", "curated facts")
    if not config.facts_path.is_file():
        raise _LoadFailure("missing", "The curated facts file is not present.")
    try:
        facts = load_facts(config.facts_path, class_names)
        if not isinstance(facts, Mapping):
            raise TypeError("load_facts must return a mapping")
    except Exception as exc:
        logger.exception("Curated facts failed validation.")
        raise _LoadFailure("invalid", "Curated facts failed validation.") from exc
    return facts


def load_components(config: NeuralServiceConfig) -> LoadedComponents:
    """Load every component; never raises and never imports torch unless needed."""
    try:
        runtime, score_type, class_names = _load_runtime(config)
    except _LoadFailure as failure:
        return LoadedComponents(model=failure.state)

    loaded = LoadedComponents(
        model=ComponentState("ok", "Model artifacts loaded and verified by the neural runtime."),
        runtime=runtime,
        score_type=score_type,
        class_names=class_names,
    )

    try:
        loaded.index, loaded.case_lookup = _load_case_index(config, str(runtime.model_sha256), class_names)
        loaded.case_index = ComponentState("ok", "Train-only case index verified.")
    except _LoadFailure as failure:
        loaded.case_index = failure.state

    try:
        loaded.reason_fn = _import_attr(REASONING_MODULE, "reason", "reasoning")
        loaded.policy, loaded.validation_report = _load_policy(config)
        loaded.policy_state = ComponentState("ok", "Decision policy loaded.")
    except _LoadFailure as failure:
        loaded.policy_state = failure.state

    try:
        loaded.facts = _load_facts(config, class_names)
        loaded.facts_state = ComponentState("ok", "Curated facts loaded.")
    except _LoadFailure as failure:
        loaded.facts_state = failure.state

    try:
        loaded.explain_fn = _import_attr(GRADCAM_MODULE, "explain", "attribution (Grad-CAM)")
        loaded.attribution = ComponentState("ok", "Grad-CAM module available.")
    except _LoadFailure as failure:
        loaded.attribution = failure.state

    return loaded
