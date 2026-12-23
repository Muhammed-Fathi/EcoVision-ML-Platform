"""CP06 preparation guards: notebook/runbook honesty and evaluator gating."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

MODEL_SHA256 = "ab70419804a946a54b790f5f4f934285ab3a0f01ee17508cf3e23e0cfda40c77"
INDEX_SHA256 = "d318827f93317da2b4e98428592971fc3f753c7c063a81925a9c70801fabe0e6"
REPORT_SHA256 = "c4d8895f61e38b86bfafdfe62ce98a45f355213fced35baafacb4cd4f439abb9"
RESULT_ZIP_SHA256 = "6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702"


POLICY_SHA256 = "62b1d4b4889218846eabdb5c532f679da244ce4f297333ab9766a67418a25d77"


def test_notebook04_cp07_final_is_honest_safe_and_report_driven():
    notebook = json.loads((ROOT / "notebooks/04_plant_neural_knowledge_base.ipynb").read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    for digest in (MODEL_SHA256, INDEX_SHA256, REPORT_SHA256, RESULT_ZIP_SHA256, POLICY_SHA256):
        assert digest in source
    # Genuine final results, with the binding scientific qualification intact.
    assert "0.9952306625043358" in source
    assert "0.9962637935528716" in source
    assert "did **not** demonstrate greater accuracy" in source
    assert "owner-executed" in source.lower()
    assert "11532" in source
    # Obsolete pre-closeout status statements must not survive CP07.
    assert "BLOCKED" not in source
    assert "final held-out evaluation NOT_RUN" not in source
    # Pilots are quarantined in an appendix, never presented as final results.
    assert "Appendix A" in source and "not final" in source.lower()
    # The notebook must never invoke the evaluator, unseal test rows, or train.
    assert "evaluate_final_heldout" not in source
    assert "select_authorized_heldout_rows" not in source
    assert "docs/evidence/A6/CP07" in source
    assert (ROOT / "docs/evidence/A6/CP07/final_evaluation/final_evaluation_report.json").is_file()
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell.get("source", [])), f"notebook04 cell {index}", "exec")


def test_cp06_runbook_has_exact_gated_windows_commands():
    runbook = (ROOT / "docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md").read_text(encoding="utf-8")
    for digest in (MODEL_SHA256, INDEX_SHA256, REPORT_SHA256, RESULT_ZIP_SHA256):
        assert digest in runbook
    assert "--audit-only" in runbook
    assert "--evaluate-heldout" in runbook
    assert "central_authorization.json" in runbook
    assert "CP06_FINAL_HELDOUT_EVALUATION_ONLY" in runbook
    assert "rerun **exactly**" in runbook
    assert "heldout_predictions.jsonl" in runbook
    assert "test_cp06_real_artifacts.py" in runbook
    assert "cp06RealArtifacts.spec.ts" in runbook
    # The audit-only step must be presented before the authorized evaluation.
    assert runbook.index("--audit-only") < runbook.index("--evaluate-heldout")


def test_evaluator_cli_has_no_unqualified_bypass():
    cli = (ROOT / "scripts/neural_knowledge/evaluate_final_heldout.py").read_text(encoding="utf-8")
    assert "require_evaluator_commit=True" in cli
    assert "--authorization-file" in cli
    assert "allow_unqualified=True" not in cli
    assert "--allow-unqualified" not in cli
    assert "evaluate_final_heldout(" in cli


def test_cp06_r1_evaluator_bindings_are_present():
    cli = (ROOT / "scripts/neural_knowledge/evaluate_final_heldout.py").read_text(encoding="utf-8")
    heldout = (ROOT / "src/neural_knowledge/evaluation/heldout.py").read_text(encoding="utf-8")
    runbook = (ROOT / "docs/A6_CP06_FINAL_EVALUATION_RUNBOOK.md").read_text(encoding="utf-8")
    # Pinned-split enforcement reaches the audit through the renamed flag;
    # the old bool-shadowing parameter name must not return.
    assert "enforce_pinned_split_manifest=True" in cli
    assert "require_pinned_split_manifest=True" not in cli
    assert "enforce_pinned_split_manifest: bool" in heldout
    # Evaluator commit is bound to actual HEAD; no explicit-commit bypass,
    # and an unreadable clean-tree answer refuses like a dirty tree.
    assert "args.expected_evaluator_commit or _git_head" not in cli
    assert "differs from the actual git HEAD" in cli
    assert "_git_tree_is_clean(ROOT) is not True" in cli
    # Disabled candidate + exact membership + calibration + resume hash.
    assert "disabled policy candidate" in heldout
    assert "exact complete train split" in heldout
    assert "score_type differs from the frozen model calibration" in heldout
    assert "temperature differs from the frozen model calibration" in heldout
    assert "does not match the acknowledged record prefix" in heldout
    assert "result_zip_sha256" in heldout
    # Runbook binds the verified owner result ZIP through §4/§5.
    assert "CP06-R1" in runbook
    assert '"result_zip_sha256": "6f2525134ca73e36285c4786c2d8b7149d95748d444d4fbec2f5f44efc5e7702"' in runbook
    assert runbook.index("--result-zip", runbook.index("## 5.")) < runbook.index("--evaluate-heldout", runbook.index("## 5."))


def test_real_artifact_acceptance_suites_are_env_gated():
    api_test = (ROOT / "tests/neural_knowledge/service/test_cp06_real_artifacts.py").read_text(encoding="utf-8")
    browser_test = (ROOT / "frontend/e2e/cp06RealArtifacts.spec.ts").read_text(encoding="utf-8")
    for needle in ("ECOVISION_CP06_ARTIFACT_DIR", "ECOVISION_CP06_SUPPORTED_IMAGE", "ECOVISION_CP06_UNCERTAIN_IMAGE"):
        assert needle in api_test
    assert "pytestmark = pytest.mark.skipif" in api_test
    assert "ECOVISION_CP06_REAL_BROWSER" in browser_test
    assert "ECOVISION_CP06_CORRUPT_SERVER" in browser_test


def test_cp07r1_launcher_forces_neural_off_unless_opted_in():
    bat = (ROOT / "scripts/run_a6_demo.bat").read_text(encoding="utf-8").replace("\r\n", "\n")
    # Inherited ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true must never bypass opt-in:
    # force-off is unconditional and precedes the single opt-in set-true line.
    assert 'set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false"' in bat
    assert 'if /i "%ECOVISION_A6_NEURAL_MODE%"=="true" set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true"' in bat
    assert bat.index('set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=false"') < bat.index(
        'set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true"'
    )
    assert bat.count('set "ECOVISION_ENABLE_NEURAL_KNOWLEDGE=true"') == 1
    # Localhost-only + explicit dependency preflight guidance preserved.
    assert "127.0.0.1" in bat
    assert "requirements-neural.txt" in bat
    # Deployed backend default remains OFF.
    config = (ROOT / "backend/config.py").read_text(encoding="utf-8")
    assert "DEFAULT_NEURAL_KNOWLEDGE_ENABLED = False" in config


def test_cp07r1_notebook_wording_export_boundary_and_staging_ignores():
    notebook = json.loads((ROOT / "notebooks/04_plant_neural_knowledge_base.ipynb").read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    flat = re.sub(r"\s+", " ", source)
    assert "symbolicNowledge" not in source
    assert "never used for tuning" not in source
    assert "exclusively from the train split" in flat
    assert "scored on the validation split" in flat
    assert "no role in training, tuning, model selection, calibration, or policy selection" in flat
    assert "does not guarantee verified physical-leaf independence" in flat
    # Baseline license texts preserved byte-for-byte (git blob ids of f3690623).
    for rel, want in (
        ("LICENSE", "e669121cd10e60f65cb1ca6294985020e6c9a00c"),
        ("THIRD_PARTY_NOTICES.md", "334e85cb764a21908e421e4b2ea16428e0f51544"),
    ):
        data = (ROOT / rel).read_bytes()
        assert hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest() == want
    # Minimal overlay allowlist: exact count matches the manifest; no payloads.
    allowlist = (ROOT / "docs/evidence/A6/CP07/clean_export_allowlist.txt").read_text(encoding="utf-8").splitlines()
    manifest = (ROOT / "docs/evidence/A6/CP07/clean_export_manifest.md").read_text(encoding="utf-8")
    assert str(len(allowlist)) in manifest
    for required in (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "notebooks/04_plant_neural_knowledge_base.ipynb",
        "notebooks/05_kaggle_neural_training.ipynb",
        "docs/evidence/A6/CP02/source_quotes.csv",
        "scripts/run_a6_demo.bat",
    ):
        assert required in allowlist
    # No neural payloads or Dev-only result trees in the overlay (baseline
    # legacy .joblib artifacts and results/ paths are preserved by design).
    assert not any(
        p.endswith((".pt", ".pth", ".npz")) or p.startswith("results/images_neural/") or "Transport" in p
        for p in allowlist
    )
    # Narrow staging protection + corrected README setup/staleness.
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for needle in ("/case_index/", "/validation_outputs/", "/policy_selection/"):
        assert needle in gitignore
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "has **not** been created yet" not in readme
    assert "requirements-neural.txt" in readme
