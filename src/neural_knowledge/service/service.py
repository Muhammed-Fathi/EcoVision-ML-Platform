"""Bounded, synchronized orchestration of the experimental neural-knowledge analysis.

Pipeline: runtime embedding and classifier scores -> train-only case retrieval
-> CP02 reasoning -> (only for ``supported``) curated facts and Grad-CAM.
The service is the last gate on public output: anything that is not supported by
verified evidence and a configured policy is withheld.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator
import contextlib
from dataclasses import dataclass
import hashlib
import io
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from backend.config import API_PREFIX
from backend.schemas.common import ApiError, ServiceBusyError
from backend.services.local_datasets import _validate_root_dir
from backend.services.predictions import ValidatedImageUpload
from src.neural_knowledge.service import disclosure
from src.neural_knowledge.service.cases import (
    CASE_ID_RE,
    CaseLookup,
    read_case_image,
    render_thumbnail,
)
from src.neural_knowledge.service.components import (
    NOT_CHECKED,
    ComponentState,
    LoadedComponents,
    load_components,
)
from src.neural_knowledge.service.config import NeuralServiceConfig
from src.neural_knowledge.service.schemas import (
    ComponentStatus,
    Explanation,
    NeuralComponentsStatus,
    NeuralPrediction,
    NeuralPredictResponse,
    NeuralStatusResponse,
    Reasoning,
    SimilarCase,
)

logger = logging.getLogger("ecovision.neural_knowledge")

TOP_K = 5
EMBEDDING_DIM = 128
MAX_OVERLAY_BYTES = 4 * 1024 * 1024
MAX_OVERLAY_SIDE = 2048
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_DECISIONS = ("supported", "uncertain", "unavailable")

LIMITATIONS: tuple[str, ...] = (
    "Experimental analysis, separate from the classical A3 model. Not a field diagnosis "
    "or treatment advice.",
    "Developed on laboratory-style PlantVillage photographs; not validated for field "
    "conditions.",
    "Scores are softmax outputs (uncalibrated unless stated) and are not disease "
    "probabilities.",
    "Other species, non-leaf images and unfamiliar conditions are not reliably detected.",
    "Similar cases are nearest neighbours in a learned feature space, not detected lesions.",
    "Grad-CAM shows where the model's score was sensitive; it is not causal and not "
    "symptom segmentation.",
    "'Supported' means the experimental evidence rules agreed. It is not a guarantee.",
)
WITHHELD_REASON = (
    "No supported result: class identity, similar cases, curated facts and attribution "
    "are withheld."
)
_EXACT_MATCH_NOTE = (
    "The uploaded image is identical to an indexed training case; it was excluded from "
    "the evidence."
)


@dataclass(frozen=True)
class _Classification:
    class_id: int
    class_name: str
    score: float
    score_type: str
    embedding: np.ndarray


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _no_grad() -> Any:
    torch = sys.modules.get("torch")
    return torch.no_grad() if torch is not None else contextlib.nullcontext()


def _state_of(components: LoadedComponents) -> str:
    if components.model.status == "missing":
        return "missing"
    if components.model.status != "ok":
        return "invalid"
    others = (
        components.case_index,
        components.policy_state,
        components.facts_state,
        components.attribution,
    )
    return "ready" if all(state.status == "ok" for state in others) else "limited"


def _component_status(state: ComponentState) -> ComponentStatus:
    return ComponentStatus(status=state.status, detail=state.detail)


def _valid_overlay(png: Any) -> bool:
    if not isinstance(png, bytes) or not png.startswith(_PNG_SIGNATURE) or len(png) > MAX_OVERLAY_BYTES:
        return False
    try:
        with Image.open(io.BytesIO(png)) as img:
            if img.format != "PNG" or max(img.size) > MAX_OVERLAY_SIDE:
                return False
            img.verify()
    except Exception:
        return False
    return True


class NeuralKnowledgeService:
    """One instance per app. Components load lazily once; restart to reload."""

    def __init__(
        self,
        config: NeuralServiceConfig,
        loader: Callable[[NeuralServiceConfig], LoadedComponents] = load_components,
        inference_slot: threading.Semaphore | None = None,
    ) -> None:
        self.config = config
        self._loader = loader
        # Shared with classical inference so the configured concurrency limit covers both.
        self._shared_slot = inference_slot
        self._load_lock = threading.Lock()
        # Grad-CAM registers hooks on the shared model, so inference is strictly serial.
        self._inference_lock = threading.Lock()
        self._components: LoadedComponents | None = None

    # --- state -------------------------------------------------------------

    def ensure_enabled(self) -> None:
        if not self.config.enabled:
            raise ApiError(
                status_code=503,
                code="NEURAL_KNOWLEDGE_DISABLED",
                message=(
                    "Experimental neural knowledge is disabled. An operator can enable it "
                    "with ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true."
                ),
            )

    def components(self) -> LoadedComponents:
        with self._load_lock:
            if self._components is None:
                try:
                    self._components = self._loader(self.config)
                except Exception:
                    logger.exception("Neural component loading failed unexpectedly.")
                    self._components = LoadedComponents(
                        model=ComponentState("invalid", "Neural components failed to load.")
                    )
            return self._components

    def _require_model(self) -> LoadedComponents:
        self.ensure_enabled()
        components = self.components()
        if components.model.status != "ok" or components.runtime is None:
            missing = components.model.status == "missing"
            raise ApiError(
                status_code=503,
                code="NEURAL_KNOWLEDGE_MISSING" if missing else "NEURAL_KNOWLEDGE_INVALID",
                message=components.model.detail,
            )
        return components

    def _dataset_root(self) -> Path | None:
        if not self.config.dataset_browser_enabled or self.config.dataset_dir is None:
            return None
        root, _reason, _message = _validate_root_dir(self.config.dataset_dir)
        return root

    def status(self, *, request_is_local: bool) -> NeuralStatusResponse:
        if self.config.enabled:
            components = self.components()
            state = _state_of(components)
        else:
            components = LoadedComponents(model=NOT_CHECKED)
            state = "disabled"
        usable = state in ("limited", "ready")
        return NeuralStatusResponse(
            enabled=self.config.enabled,
            state=state,
            can_predict=usable,
            model_sha256=str(components.runtime.model_sha256) if usable else None,
            score_type=components.score_type if usable else None,
            max_upload_bytes=self.config.max_upload_bytes,
            thumbnails_available=(
                usable
                and request_is_local
                and components.case_lookup is not None
                and self._dataset_root() is not None
            ),
            components=NeuralComponentsStatus(
                model=_component_status(components.model),
                case_index=_component_status(components.case_index),
                policy=_component_status(components.policy_state),
                facts=_component_status(components.facts_state),
                attribution=_component_status(components.attribution),
            ),
            limitations=list(LIMITATIONS),
        )

    # --- prediction ----------------------------------------------------------

    def predict(self, upload: ValidatedImageUpload, request_is_local: bool) -> NeuralPredictResponse:
        components = self._require_model()
        with self._bounded(self._inference_lock), self._bounded(self._shared_slot):
            return self._predict_locked(components, upload, request_is_local)

    @contextlib.contextmanager
    def _bounded(self, slot: threading.Lock | threading.Semaphore | None) -> Iterator[None]:
        if slot is None:
            yield
            return
        if not slot.acquire(timeout=self.config.inference_timeout_seconds):
            raise ServiceBusyError("The inference service is busy. Please retry shortly.")
        try:
            yield
        finally:
            slot.release()

    def _predict_locked(
        self,
        components: LoadedComponents,
        upload: ValidatedImageUpload,
        request_is_local: bool,
    ) -> NeuralPredictResponse:
        started = time.perf_counter()
        with Image.open(io.BytesIO(upload.raw_bytes)) as source:
            image = source.convert("RGB")
        result = self._classify(components, image)
        cases, retrieval_issue, notes = self._retrieve(components, result.embedding, upload.raw_bytes)
        decision, reasons, rules = self._decide(components, result, cases, retrieval_issue)
        reasons = notes + reasons

        if decision == "supported":
            response = self._supported(components, result, cases, reasons, rules, image, request_is_local)
        else:
            response = self._withheld(components, decision, reasons, rules)
        logger.info(
            "Neural analysis decision=%s elapsed_ms=%.1f",
            response.decision,
            (time.perf_counter() - started) * 1000.0,
        )
        return response

    def _classify(self, components: LoadedComponents, image: Image.Image) -> _Classification:
        runtime = components.runtime
        try:
            model = getattr(runtime, "model", None)
            if model is not None and hasattr(model, "eval"):
                model.eval()
            tensor = runtime.prepare(image)
            with _no_grad():
                logits, embedding = runtime.forward_tensor(tensor)
                scores = runtime.scores(logits)
            logits_np = _to_numpy(logits)
            scores_np = _to_numpy(scores)
            embedding_np = _to_numpy(embedding)
        except Exception as exc:
            logger.exception("Neural inference failed (%s).", type(exc).__name__)
            raise ApiError(
                status_code=503,
                code="NEURAL_KNOWLEDGE_INFERENCE_FAILED",
                message="Neural inference failed for this image.",
            ) from exc

        n_classes = len(components.class_names)
        valid = (
            logits_np.shape == (1, n_classes)
            and scores_np.shape == (1, n_classes)
            and embedding_np.shape == (1, EMBEDDING_DIM)
            and bool(np.isfinite(logits_np).all())
            and bool(np.isfinite(scores_np).all())
            and bool(np.isfinite(embedding_np).all())
        )
        if valid:
            valid = (
                float(scores_np.min()) >= -1e-6
                and float(scores_np.max()) <= 1.0 + 1e-6
                and abs(float(scores_np.sum()) - 1.0) <= 1e-3
                and abs(float(np.linalg.norm(embedding_np)) - 1.0) <= 1e-3
            )
        if not valid:
            logger.error("Neural runtime output violated the CP00 interface contract.")
            raise ApiError(
                status_code=503,
                code="NEURAL_KNOWLEDGE_INVALID",
                message="The neural model output violates its interface contract.",
            )
        class_id = int(np.argmax(scores_np[0]))
        return _Classification(
            class_id=class_id,
            class_name=components.class_names[class_id],
            score=min(1.0, max(0.0, float(scores_np[0, class_id]))),
            score_type=str(components.score_type),
            embedding=embedding_np[0].astype(np.float32),
        )

    def _retrieve(
        self, components: LoadedComponents, embedding: np.ndarray, raw_bytes: bytes
    ) -> tuple[list[dict[str, Any]], str | None, list[str]]:
        """Return (validated cases, issue message, public notes)."""
        lookup = components.case_lookup
        if components.index is None or lookup is None:
            return [], "No verified train-only case index is available, so the classifier output cannot be checked.", []
        matches = lookup.matching_image(hashlib.sha256(raw_bytes).hexdigest())
        excluded = {record.case_id for record in matches}
        notes = [_EXACT_MATCH_NOTE] if matches else []
        try:
            raw_cases = components.index.retrieve(
                embedding,
                k=TOP_K,
                exclude_case_id=matches[0].case_id if matches else None,
                exclude_leaf_group=matches[0].leaf_group if matches else None,
            )
            checked = [
                self._checked_case(item, lookup)
                for item in raw_cases
                if str(item["case_id"]) not in excluded
            ][:TOP_K]
        except Exception as exc:
            logger.exception("Case retrieval failed (%s).", type(exc).__name__)
            return [], "Case retrieval failed, so the classifier output cannot be checked.", notes
        # CP05A (conflict D): CP02's reasoning gates verify the identity of the
        # index that produced these cases, carried on RetrievedCases.binding.
        # A plain list (or slice/copy) has no identity and can never support a
        # result, so re-wrap the checked cases in the same binding-aware type.
        # Display sanitization still happens afterwards, in _supported/disclosure.
        binding = getattr(raw_cases, "binding", None)
        if binding is not None:
            return type(raw_cases)(checked, binding), None, notes
        return checked, None, notes

    @staticmethod
    def _checked_case(item: dict[str, Any], lookup: CaseLookup) -> dict[str, Any]:
        record = lookup.get(str(item["case_id"]))
        similarity = float(item["cosine_similarity"])
        if (
            record is None
            or item["class_id"] != record.class_id
            or item["class_name"] != record.class_name
            or not math.isfinite(similarity)
            or abs(similarity) > 1.001
        ):
            raise ValueError("retrieved case does not match the verified index")
        return {
            "case_id": record.case_id,
            "class_id": record.class_id,
            "class_name": record.class_name,
            "cosine_similarity": max(-1.0, min(1.0, similarity)),
        }

    def _decide(
        self,
        components: LoadedComponents,
        result: _Classification,
        cases: list[dict[str, Any]],
        retrieval_issue: str | None,
    ) -> tuple[str, list[str], list[str]]:
        if retrieval_issue:
            return "unavailable", [retrieval_issue], []
        if components.reason_fn is None:
            return "unavailable", ["The reasoning module is not available."], []
        prediction = {
            "class_id": result.class_id,
            "class_name": result.class_name,
            "score": result.score,
            "score_type": result.score_type,
            "model_sha256": str(components.runtime.model_sha256),
        }
        try:
            # Pass the cases exactly as retrieval returned them: copying into a
            # plain list would discard the verified index binding CP02 requires.
            outcome = components.reason_fn(
                prediction,
                cases,
                policy=components.policy,
                validation_report=getattr(components, "validation_report", None),
            )
            decision = outcome["decision"]
            if decision not in _DECISIONS:
                raise ValueError("unknown decision value")
            reasons = disclosure.clean_strings(outcome["reasons"])
            rules = disclosure.clean_strings(outcome["applied_rules"])
        except Exception as exc:
            logger.exception("Decision reasoning failed (%s).", type(exc).__name__)
            return "unavailable", ["Decision reasoning failed; no supported result can be reported."], []
        if decision == "supported" and (components.policy is None or not cases):
            decision = "uncertain"
            reasons.append("A supported result requires a reviewed decision policy and retrieved case evidence.")
        return decision, reasons, rules

    def _supported(
        self,
        components: LoadedComponents,
        result: _Classification,
        cases: list[dict[str, Any]],
        reasons: list[str],
        rules: list[str],
        image: Image.Image,
        request_is_local: bool,
    ) -> NeuralPredictResponse:
        thumbnails = request_is_local and self._dataset_root() is not None
        knowledge = None
        if components.facts is not None:
            knowledge = disclosure.sanitize_knowledge(
                components.facts.get(result.class_name),
                class_id=result.class_id,
                class_name=result.class_name,
            )
        limitations = list(LIMITATIONS)
        if knowledge is None:
            limitations.append("Curated reference facts are not available for this result.")
        return NeuralPredictResponse(
            model_sha256=str(components.runtime.model_sha256),
            decision="supported",
            prediction=NeuralPrediction(
                class_id=result.class_id,
                class_name=result.class_name,
                score=result.score,
                score_type=result.score_type,
            ),
            similar_cases=[
                SimilarCase(
                    **case,
                    thumbnail_url=(
                        f"{API_PREFIX}/neural-knowledge/cases/{case['case_id']}" if thumbnails else None
                    ),
                )
                for case in cases
            ],
            knowledge=knowledge,
            explanation=self._explain(components, image, result.class_id),
            reasoning=Reasoning(reasons=reasons, applied_rules=rules),
            limitations=limitations,
        )

    def _withheld(
        self, components: LoadedComponents, decision: str, reasons: list[str], rules: list[str]
    ) -> NeuralPredictResponse:
        terms = disclosure.diagnostic_terms(components.class_names)
        return NeuralPredictResponse(
            model_sha256=str(components.runtime.model_sha256),
            decision=decision,
            prediction=None,
            similar_cases=[],
            knowledge=None,
            explanation=Explanation(
                status="unavailable",
                reason="Attribution is withheld because the result is not supported.",
            ),
            reasoning=Reasoning(
                reasons=[WITHHELD_REASON, *disclosure.withheld_reasons(reasons, terms)],
                applied_rules=disclosure.withheld_rules(rules, terms),
            ),
            limitations=list(LIMITATIONS),
        )

    def _explain(self, components: LoadedComponents, image: Image.Image, class_id: int) -> Explanation:
        if components.explain_fn is None:
            return Explanation(status="unavailable", reason=components.attribution.detail)
        try:
            outcome = components.explain_fn(components.runtime, image.copy(), class_id)
            if outcome.get("status") == "ok":
                png = outcome.get("overlay_png")
                if outcome.get("method") != "Grad-CAM" or outcome.get("class_id") != class_id:
                    reason = "Attribution did not match the predicted class."
                elif not _valid_overlay(png):
                    reason = "Attribution output was not a valid bounded PNG."
                else:
                    return Explanation(status="ok", overlay_png_base64=base64.b64encode(png).decode("ascii"))
            else:
                reason = disclosure.scrub_paths(str(outcome.get("reason") or "Grad-CAM was unavailable for this image."))
        except Exception as exc:
            logger.exception("Grad-CAM failed (%s).", type(exc).__name__)
            reason = "Grad-CAM computation failed."
        return Explanation(status="unavailable", reason=reason[:300])

    # --- thumbnails ------------------------------------------------------------

    def case_thumbnail(self, case_id: str) -> bytes:
        self.ensure_enabled()
        if not CASE_ID_RE.match(case_id):
            raise ApiError(
                status_code=400,
                code="INVALID_CASE_ID",
                message="Case ID must be a 64-character lowercase hexadecimal identifier.",
            )
        components = self._require_model()
        if components.case_lookup is None:
            raise ApiError(
                status_code=503,
                code="NEURAL_KNOWLEDGE_CASE_INDEX_UNAVAILABLE",
                message="No verified case index is available.",
            )
        root = self._dataset_root()
        if root is None:
            raise ApiError(
                status_code=503,
                code="LOCAL_DATASET_UNAVAILABLE",
                message="Local dataset thumbnails are disabled or not configured on this server.",
            )
        record = components.case_lookup.get(case_id)
        if record is None:
            raise ApiError(status_code=404, code="CASE_NOT_FOUND", message="No indexed case matches this ID.")
        raw = read_case_image(root, record, max_bytes=self.config.max_upload_bytes)
        return render_thumbnail(raw, max_pixels=self.config.max_image_pixels)
