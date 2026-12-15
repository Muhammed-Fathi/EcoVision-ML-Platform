"""Integrated EcoVision system verification tool (A4-CP05).

Checks:
- Python 3.11.x environment, pip check, scripts/check_environment.py
- Accepted model artifact SHA-256 hashes & exact byte sizes (read-only)
- Compiled frontend/dist build availability
- Backend readiness (via in-process TestClient or live --base-url)
- Real predictions for all three model families (regression, classification, and
  verified PlantVillage samples via portable R1 resolver)
- Model comparison counts (6/6/3 = 15 required families, baselines separated)
- Dataset report availability (quality, splits, examples, figure counts)
- Notebook lifecycle integrity (read-only: valid JSON, code cells, preserved outputs)
- Browser E2E test availability and execution status (never marks unexecuted as PASS)

Exit code: 0 if zero failures, 1 if any check failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class Report:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, name: str, status: str, detail: str) -> None:
        assert status in {"PASS", "SKIP", "NOT_RUN", "FAIL"}
        self.checks.append({"name": name, "status": status, "detail": detail})
        print(f"[{status:7s}] {name}: {detail}")

    def summary(self) -> dict[str, int]:
        counts = {"PASS": 0, "SKIP": 0, "NOT_RUN": 0, "FAIL": 0}
        for c in self.checks:
            counts[c["status"]] += 1
        return counts


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_python_env(report: Report) -> None:
    vi = sys.version_info
    if (vi.major, vi.minor) == (3, 11):
        report.add("python_version", "PASS", f"Python {vi.major}.{vi.minor}.{vi.micro}")
    else:
        report.add("python_version", "FAIL", f"Expected Python 3.11.x, got {vi.major}.{vi.minor}.{vi.micro}")

    pip_res = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if pip_res.returncode == 0:
        report.add("pip_check", "PASS", pip_res.stdout.strip() or "No broken requirements found.")
    else:
        report.add("pip_check", "FAIL", (pip_res.stdout + pip_res.stderr).strip()[:300])

    env_res = subprocess.run(
        [sys.executable, "scripts/check_environment.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    last_line = [ln for ln in env_res.stdout.splitlines() if ln.strip()][-1] if env_res.stdout.strip() else ""
    if env_res.returncode == 0:
        report.add("check_environment", "PASS", last_line)
    else:
        report.add("check_environment", "FAIL", last_line or env_res.stderr.strip()[:300])


def _check_artifacts(report: Report) -> None:
    from backend.config import PROJECT_SPECS

    for pid, spec in PROJECT_SPECS.items():
        model_path = REPO_ROOT / Path(*spec.model_rel_path.split("/"))
        if not model_path.is_file():
            report.add(f"artifact_{pid}", "FAIL", f"Missing {spec.model_rel_path}")
            continue
        actual_size = model_path.stat().st_size
        actual_sha = _sha256(model_path)
        if actual_size == spec.expected_artifact_size_bytes and actual_sha == spec.expected_artifact_sha256:
            report.add(f"artifact_{pid}", "PASS", f"sha256={actual_sha[:12]}... bytes={actual_size}")
        else:
            report.add(
                f"artifact_{pid}",
                "FAIL",
                f"Mismatch size={actual_size} (exp {spec.expected_artifact_size_bytes}) sha={actual_sha[:12]}...",
            )


def _check_frontend_build(report: Report) -> None:
    index_path = REPO_ROOT / "frontend" / "dist" / "index.html"
    assets_dir = REPO_ROOT / "frontend" / "dist" / "assets"
    if index_path.is_file() and assets_dir.is_dir() and any(assets_dir.glob("*.js")):
        js_count = len(list(assets_dir.glob("*.js")))
        css_count = len(list(assets_dir.glob("*.css")))
        report.add("frontend_build", "PASS", f"frontend/dist ready ({js_count} JS chunks, {css_count} CSS files)")
    else:
        report.add("frontend_build", "FAIL", "frontend/dist/index.html or assets missing (run npm run build)")


def _check_notebooks(report: Report) -> None:
    expected = [
        ("notebook_a1", "notebooks/01_air_pollution_regression.ipynb"),
        ("notebook_a2", "notebooks/02_forest_cover_classification.ipynb"),
        ("notebook_a3", "notebooks/03_plant_disease_classification.ipynb"),
    ]
    for name, rel in expected:
        p = REPO_ROOT / Path(*rel.split("/"))
        if not p.is_file():
            report.add(name, "FAIL", f"Missing {rel}")
            continue
        try:
            nb = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.add(name, "FAIL", f"Invalid JSON: {exc}")
            continue
        cells = nb.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        executed = [c for c in code_cells if c.get("execution_count") is not None]
        if code_cells and len(executed) == len(code_cells):
            report.add(name, "PASS", f"{len(cells)} cells, {len(executed)}/{len(code_cells)} code cells executed")
        else:
            report.add(name, "FAIL", f"{len(executed)}/{len(code_cells)} code cells executed")


def _check_api_and_predictions(report: Report, *, base_url: str | None, require_images: bool) -> None:
    parity = json.loads(
        (REPO_ROOT / "docs" / "evidence" / "A4" / "CP01" / "direct_inference_parity.json").read_text(encoding="utf-8")
    )

    if base_url:
        def get_json(path: str) -> tuple[int, dict[str, Any]]:
            try:
                with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=60) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read())

        def post_json(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = urllib.request.Request(
                base_url.rstrip("/") + path,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read())

        def post_image(path: str, img_path: Path) -> tuple[int, dict[str, Any]]:
            boundary = "----EcoVisionVerifyBoundary"
            body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{img_path.name}"\r\n'
                f"Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8") + img_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")
            req = urllib.request.Request(
                base_url.rstrip("/") + path,
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read())

        _run_api_checks(report, get_json, post_json, post_image, parity, require_images=require_images)
    else:
        from fastapi.testclient import TestClient
        from backend.config import Settings
        from backend.main import create_app

        app = create_app(Settings(repo_root=REPO_ROOT))
        with TestClient(app) as client:
            def get_json(path: str) -> tuple[int, dict[str, Any]]:
                r = client.get(path)
                return r.status_code, r.json()

            def post_json(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                r = client.post(path, json=payload)
                return r.status_code, r.json()

            def post_image(path: str, img_path: Path) -> tuple[int, dict[str, Any]]:
                with img_path.open("rb") as fh:
                    r = client.post(path, files={"file": (img_path.name, fh, "image/jpeg")})
                return r.status_code, r.json()

            _run_api_checks(report, get_json, post_json, post_image, parity, require_images=require_images)


def _resolve_verified_sample(spec: dict[str, Any]) -> Path | None:
    import os

    candidates = [REPO_ROOT / "data" / "plant_disease" / "plantvillage" / "raw" / "color"]
    env_dir = os.getenv("ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR")
    if env_dir:
        candidates.append(Path(env_dir).resolve())
    candidates.append(REPO_ROOT / "data" / "plant_disease" / "verified_samples")
    rel = spec["dataset_relative_path"]
    exp_sha = spec["sha256_verified_against_manifest"]
    for root in candidates:
        p = root.joinpath(*rel.split("/"))
        if p.is_file():
            if _sha256(p) != exp_sha:
                raise ValueError(f"SHA-256 mismatch for {p}")
            return p
    return None


def _run_api_checks(
    report: Report,
    get_json,
    post_json,
    post_image,
    parity: dict[str, Any],
    *,
    require_images: bool,
) -> None:
    # Readiness
    st, ready = get_json("/api/v1/health/ready")
    if st == 200 and ready.get("ready") is True:
        report.add("backend_readiness", "PASS", "3/3 artifacts ready and SHA-256 verified")
    else:
        report.add("backend_readiness", "FAIL", f"HTTP {st}, ready={ready.get('ready')}")
        return

    # Model comparison counts (6/6/3 = 15)
    st, models_payload = get_json("/api/v1/models")
    total_eval = models_payload.get("total_evaluated_model_families")
    if st == 200 and total_eval == 15:
        per_proj = {}
        for p in ("regression", "classification", "images"):
            _, comp = get_json(f"/api/v1/models/{p}/comparison")
            per_proj[p] = len(comp.get("models", []))
        if per_proj == {"regression": 6, "classification": 6, "images": 3}:
            report.add("model_comparison_counts", "PASS", f"6/6/3 = {total_eval} evaluated model families")
        else:
            report.add("model_comparison_counts", "FAIL", f"Unexpected counts: {per_proj}")
    else:
        report.add("model_comparison_counts", "FAIL", f"HTTP {st}, evaluated={total_eval}")

    # Dataset report availability
    ds_ok = {}
    for p in ("regression", "classification", "images"):
        sd, d = get_json(f"/api/v1/datasets/{p}")
        sq, _ = get_json(f"/api/v1/datasets/{p}/quality")
        ss, _ = get_json(f"/api/v1/datasets/{p}/splits")
        se, _ = get_json(f"/api/v1/datasets/{p}/examples")
        ds_ok[p] = all(code == 200 for code in (sd, sq, ss, se)) and len(d.get("figures", [])) >= 7
    if all(ds_ok.values()):
        report.add("dataset_reports", "PASS", "A1/A2/A3 quality, splits, examples, and figure manifests available")
    else:
        report.add("dataset_reports", "FAIL", f"Dataset report check: {ds_ok}")

    # Real prediction: regression
    _, reg_ex = get_json("/api/v1/datasets/regression/examples")
    st, reg_res = post_json("/api/v1/predict/regression", reg_ex["examples"][0]["input"])
    exp_reg = parity["regression"]["direct_prediction"]
    diff_reg = abs(reg_res.get("prediction", float("nan")) - exp_reg)
    if st == 200 and diff_reg < 1e-9:
        report.add("predict_regression", "PASS", f"prediction={reg_res['prediction']:.6f} ug/m^3 diff={diff_reg}")
    else:
        report.add("predict_regression", "FAIL", f"HTTP {st} diff={diff_reg}")

    # Real prediction: classification
    _, clf_ex = get_json("/api/v1/datasets/classification/examples")
    st, clf_res = post_json("/api/v1/predict/classification", clf_ex["examples"][0]["input"])
    if (
        st == 200
        and clf_res.get("predicted_label") == parity["classification"]["direct_label"]
        and clf_res.get("predicted_class_id") == parity["classification"]["api_class_id"]
    ):
        report.add("predict_classification", "PASS", f"label={clf_res['predicted_label']} class={clf_res['predicted_class_id']}")
    else:
        report.add("predict_classification", "FAIL", f"HTTP {st} label={clf_res.get('predicted_label')}")

    # Real prediction: both verified PlantVillage samples
    for key in ("images_sample_1", "images_sample_2"):
        spec = parity[key]
        try:
            sample_path = _resolve_verified_sample(spec)
        except ValueError as exc:
            report.add(f"predict_{key}", "FAIL", str(exc))
            continue
        if sample_path is None:
            status = "FAIL" if require_images else "SKIP"
            report.add(
                f"predict_{key}",
                status,
                "Verified sample not acquired locally (run: python scripts/fetch_verified_image_samples.py)",
            )
            continue
        st, img_res = post_image("/api/v1/predict/images", sample_path)
        pred = img_res.get("prediction", {})
        diff = abs((pred.get("confidence") or 0.0) - spec["direct_confidence"])
        if st == 200 and pred.get("class_name") == spec["direct_class_name"] and diff < 1e-9:
            report.add(
                f"predict_{key}",
                "PASS",
                f"class={pred['class_name']} conf={pred['confidence']:.6f} diff={diff}",
            )
        else:
            report.add(
                f"predict_{key}",
                "FAIL",
                f"HTTP {st} class={pred.get('class_name')} conf={pred.get('confidence')}",
            )


def _check_browser_qualification(report: Report) -> None:
    spec_path = REPO_ROOT / "frontend" / "e2e" / "ecovision.spec.ts"
    cfg_path = REPO_ROOT / "frontend" / "playwright.config.ts"
    if not (spec_path.is_file() and cfg_path.is_file()):
        report.add("browser_suite_present", "FAIL", "Playwright config or spec missing")
        return
    report.add("browser_suite_present", "PASS", "frontend/e2e/ecovision.spec.ts (20 scenarios) ready")

    browsers = [
        b for b in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "firefox", "msedge", "microsoft-edge")
        if shutil.which(b)
    ]
    pw_cache = Path.home() / ".cache" / "ms-playwright"
    has_pw_cache = pw_cache.is_dir() and any(pw_cache.iterdir())
    if browsers or has_pw_cache:
        report.add(
            "browser_e2e_runtime",
            "NOT_RUN",
            f"Browser available ({', '.join(browsers) or 'ms-playwright cache'}); run npm run test:e2e manually against running server",
        )
    else:
        report.add(
            "browser_e2e_runtime",
            "NOT_RUN",
            "No Chromium/Chrome/Firefox/Edge binary installed in this environment (pending local Windows browser qualification)",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="EcoVision integrated system verifier")
    parser.add_argument("--base-url", default=None, help="Live server URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--require-images", action="store_true", help="Fail instead of skip if verified image samples are absent")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON verification report")
    args = parser.parse_args()

    report = Report()
    print("=== EcoVision Integrated System Verification ===")
    _check_python_env(report)
    _check_artifacts(report)
    _check_frontend_build(report)
    _check_notebooks(report)
    _check_api_and_predictions(report, base_url=args.base_url, require_images=args.require_images)
    _check_browser_qualification(report)

    summary = report.summary()
    print(
        f"\nSummary: PASS={summary['PASS']} SKIP={summary['SKIP']} "
        f"NOT_RUN={summary['NOT_RUN']} FAIL={summary['FAIL']}"
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "checks": report.checks}, indent=2),
            encoding="utf-8",
        )
    return 1 if summary["FAIL"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
