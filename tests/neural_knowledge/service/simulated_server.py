"""Serve the real app with SIMULATED neural components, for browser checks only.

This is a test harness, never a deployment path: it binds to 127.0.0.1 and every
neural output is synthetic. Classical endpoints stay real.

    PYTHONPATH=. python tests/neural_knowledge/service/simulated_server.py --port 8000

A blue-dominant upload yields an abstention; any other upload a "supported" result.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import tempfile

from PIL import Image
import uvicorn

from backend.config import Settings
from backend.main import create_app
from src.neural_knowledge.service.components import ComponentState
from tests.neural_knowledge.service import fakes

SIMULATED = ComponentState("ok", "SIMULATED test double, not a real model component.")


class _ColourRuntime(fakes.FakeRuntime):
    blue = False

    def prepare(self, image: Image.Image):
        red, green, blue = image.resize((1, 1)).getpixel((0, 0))
        self.blue = blue > red and blue > green
        return super().prepare(image)


def build_app(root: Path):
    case_set = fakes.build_case_set(root, classes=(0, 0, 0, 0, 0), label="SIMULATED")
    runtime = _ColourRuntime()
    supported = fakes.FakeReason(
        "supported",
        reasons=["SIMULATED: retrieved training cases agree with the classifier."],
        rules=["simulated_agreement"],
    )
    uncertain = fakes.FakeReason(
        "uncertain",
        reasons=["SIMULATED: neighbour agreement is below the policy minimum."],
        rules=["simulated_minimum_agreement"],
    )

    def reason(prediction, cases, *, policy):
        return (uncertain if runtime.blue else supported)(prediction, cases, policy=policy)

    overlay = fakes.image_bytes((120, 40, 160), size=224, label="SIMULATED CAM")

    def explain(_runtime, _image, class_id):
        return {"status": "ok", "overlay_png": overlay, "class_id": class_id, "method": "Grad-CAM"}

    facts = {
        name: {
            **entry,
            "description": "SIMULATED TEST FACT, not curated knowledge.",
            "typical_visual_signs": ["SIMULATED visual sign"],
            "sources": [{"title": "SIMULATED source", "url": "https://example.org/simulated"}],
            "limitations": ["SIMULATED fixture content."],
        }
        for name, entry in fakes.FAKE_FACTS.items()
    }
    components = fakes.make_components(
        case_set,
        runtime=runtime,
        reason_fn=reason,
        explain_fn=explain,
        facts=facts,
        model=SIMULATED,
        case_index=SIMULATED,
        policy_state=SIMULATED,
        facts_state=SIMULATED,
        attribution=SIMULATED,
    )
    settings = replace(
        Settings.from_env(),
        neural_knowledge_enabled=True,
        local_dataset_browser_enabled=True,
        local_plant_dataset_dir=case_set.root,
    )
    app = create_app(settings)
    app.state.neural_knowledge_service._loader = lambda _config: components
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print("WARNING: SIMULATED neural components. Test harness only; results are fake.", flush=True)
    with tempfile.TemporaryDirectory(prefix="neural_sim_") as tmp:
        uvicorn.run(build_app(Path(tmp)), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
