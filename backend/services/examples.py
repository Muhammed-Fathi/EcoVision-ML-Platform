"""Service returning real published demo examples for each EcoVision project.

Never fabricates sample inputs, labels, confidence scores, or image files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import ProjectId
from backend.schemas.common import DatasetExamplesResponse, NotFoundError
from backend.services.artifacts import ArtifactRegistry
from src.classification import features as clf_features


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise NotFoundError(
            f"Published example file is not available: {path.name}.",
            code="RESULTS_UNAVAILABLE",
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


class ExamplesService:
    def __init__(self, registry: ArtifactRegistry) -> None:
        self.registry = registry

    def get_examples(self, project: ProjectId) -> DatasetExamplesResponse:
        if project == "regression":
            return self._regression_examples()
        if project == "classification":
            return self._classification_examples()
        return self._image_examples()

    def _regression_examples(self) -> DatasetExamplesResponse:
        paths = self.registry.paths_for("regression")
        demo_path = paths.results_dir / "demo_inputs.json"
        demos = _load_json(demo_path)
        if not isinstance(demos, list):
            raise NotFoundError("Regression demo_inputs.json has unexpected format.", code="RESULTS_INVALID")

        # Attach reference prediction / observed next-hour PM2.5 strictly where matched
        # in the committed parity fixture.
        parity_index: dict[tuple[str, str], dict[str, Any]] = {}
        parity_path = paths.results_dir / "parity_predictions.json"
        if parity_path.is_file():
            parity_data = _load_json(parity_path)
            for item in parity_data.get("inputs", []):
                key = (str(item.get("station")), str(item.get("timestamp")))
                parity_index[key] = item

        enriched: list[dict[str, Any]] = []
        for idx, record in enumerate(demos):
            key = (str(record.get("station")), str(record.get("timestamp")))
            match = parity_index.get(key)
            entry: dict[str, Any] = {
                "example_id": f"reg_demo_{idx + 1}",
                "station": record.get("station"),
                "timestamp": record.get("timestamp"),
                "history_length": len(record.get("history", [])),
                "input": record,
            }
            if match is not None:
                entry["reference_prediction_ug_m3"] = match.get("direct_model_prediction")
                entry["observed_pm25_next_hour_ug_m3"] = match.get("observed_pm25_next_hour")
            enriched.append(entry)

        return DatasetExamplesResponse(
            project="regression",
            source_file="results/regression/demo_inputs.json",
            count=len(enriched),
            examples=enriched,
            notes=[
                "Every example includes 168 consecutive hourly trailing observations strictly "
                "before the issuance timestamp (Beijing local time, UTC+8).",
                "reference_prediction_ug_m3 and observed_pm25_next_hour_ug_m3 are joined verbatim "
                "from results/regression/parity_predictions.json where matched.",
            ],
        )

    def _classification_examples(self) -> DatasetExamplesResponse:
        metadata = self.registry.get_metadata("classification")
        user_facing = metadata.get("input_schema", {}).get("user_facing", {})
        raw_examples = user_facing.get("examples", [])
        if not isinstance(raw_examples, list):
            raise NotFoundError(
                "Classification metadata user_facing.examples is malformed.",
                code="RESULTS_INVALID",
            )

        enriched: list[dict[str, Any]] = []
        for idx, record in enumerate(raw_examples):
            wa_raw = record.get("Wilderness_Area")
            soil_raw = record.get("Soil_Type")
            wa_name = (
                clf_features.WILDERNESS_AREA_NAMES.get(int(wa_raw))
                if isinstance(wa_raw, int)
                else None
            )
            soil_name = (
                clf_features.SOIL_TYPE_NAMES.get(int(soil_raw))
                if isinstance(soil_raw, int)
                else None
            )
            enriched.append(
                {
                    "example_id": f"clf_demo_{idx + 1}",
                    "wilderness_area_name": wa_name,
                    "soil_type_name": soil_name,
                    "input": record,
                }
            )

        return DatasetExamplesResponse(
            project="classification",
            source_file="models/classification/metadata.json#input_schema.user_facing.examples",
            count=len(enriched),
            examples=enriched,
            notes=[
                "Real published user-facing Covertype examples (10 continuous measurements plus "
                "one Wilderness_Area and one Soil_Type choice). Can be posted directly to "
                "POST /api/v1/predict/classification.",
            ],
        )

    def _image_examples(self) -> DatasetExamplesResponse:
        paths = self.registry.paths_for("images")
        demo_path = paths.results_dir / "demo_examples.json"
        data = _load_json(demo_path)
        raw_examples = data.get("examples", []) if isinstance(data, dict) else []
        fresh_parity = data.get("fresh_process_parity", {}) if isinstance(data, dict) else {}
        parity_preds = fresh_parity.get("fresh_process_predictions", [])

        examples: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_examples):
            entry: dict[str, Any] = {
                "example_id": f"img_demo_{idx + 1}",
                "relative_path": item.get("relative_path"),
                "reference_predicted_class_name": item.get("class_name"),
                "reference_confidence": item.get("confidence"),
                "image_available_locally": False,
            }
            if idx < len(parity_preds) and isinstance(parity_preds[idx], dict):
                entry["reference_prediction_detail"] = parity_preds[idx]
            examples.append(entry)

        return DatasetExamplesResponse(
            project="images",
            source_file="results/images/demo_examples.json",
            count=len(examples),
            examples=examples,
            notes=[
                "Raw PlantVillage image bytes are NOT redistributed in Git or served by this API "
                "(image_available_locally=false). Upload a real leaf image via multipart/form-data "
                "to POST /api/v1/predict/images.",
                "Notice the second documented example is a genuine model misclassification "
                "(Apple___Apple_scab predicted as Tomato___Tomato_Yellow_Leaf_Curl_Virus with low "
                "raw probability ~0.1225), preserved honestly from A3 evaluation.",
            ],
        )
