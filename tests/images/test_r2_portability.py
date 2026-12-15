"""Bounded fixtures for portable R2 helpers; no production fitting is performed."""
import builtins, json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from sklearn.dummy import DummyClassifier
import joblib
from src.images.features import build_input_schema, extract_features, DEFAULT_FEATURE_CONFIG
from src.images.training import memory_snapshot, parity_against_reference, sha256_file
from src.images.cache import build_cache_binding, save_feature_cache, load_feature_cache


def test_memory_telemetry_is_optional(monkeypatch):
    real=builtins.__import__
    def fake(name,*args,**kwargs):
        if name=='psutil': raise ImportError('not installed')
        return real(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',fake)
    assert memory_snapshot()['current_rss_bytes'] is None


def test_cache_binding_tracks_split_and_mmap(tmp_path):
    manifest={'acquisition':{'source_revision':'pinned'},'integrity':{'inventory_digest_sha256':'digest'}}
    a=[{'relative_path':'a/x','split':'train','cv_fold':0,'in_tuning_subset':True,'leaf_group':'g'}]
    b=[dict(a[0],split='test',cv_fold=-1,in_tuning_subset=False)]
    ba=build_cache_binding(manifest=manifest,feature_config=DEFAULT_FEATURE_CONFIG,records=a)
    bb=build_cache_binding(manifest=manifest,feature_config=DEFAULT_FEATURE_CONFIG,records=b)
    assert ba != bb
    save_feature_cache(tmp_path,ba,np.zeros((1,2),dtype=np.float32),{})
    assert isinstance(load_feature_cache(tmp_path,ba,mmap_mode='r')[0],np.memmap)
    assert load_feature_cache(tmp_path,bb,mmap_mode='r') is None


def test_reference_parity_uses_fresh_python_and_exact_hash(tmp_path,monkeypatch):
    image=tmp_path/'leaf image.png';Image.fromarray(np.full((64,64,3),128,dtype=np.uint8)).save(image)
    x=extract_features(image);model=DummyClassifier(strategy='prior').fit(np.stack([x,x]),['a','b'])
    artifact=tmp_path/'model.joblib';joblib.dump(model,artifact)
    metadata={'project':'images','task_type':'image_classification','model_name':'dummy','target':'test',
              'input_schema':build_input_schema(),'output_schema':{},'class_names':['a','b'],
              'class_details':{'a':{'class_id':0},'b':{'class_id':1}},'artifact_sha256':sha256_file(artifact)}
    meta=tmp_path/'metadata.json';meta.write_text(json.dumps(metadata))
    root=Path(__file__).resolve().parents[2]
    result=parity_against_reference([image],[{'class_name':'a','confidence':0.5}],repo_root=root,model_path=artifact,metadata_path=meta)
    assert result['full_match']
    metadata['artifact_sha256']='wrong';meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='hash'):
        parity_against_reference([image],[{'class_name':'a','confidence':0.5}],repo_root=root,model_path=artifact,metadata_path=meta)


def test_qualification_preparation_and_execution_input_fail_closed(tmp_path):
    """Verify preparation integrity guard and make_execution_input lifecycle transformation.

    Uses a temporary pre-execution source notebook fixture matching the exact lifecycle
    marker expected by ``make_execution_input()`` because the published production
    notebook ``notebooks/03_plant_disease_classification.ipynb`` has already been
    promoted with real executed outputs after A3 completion.
    """
    import shutil
    import nbformat
    from src.images.local_qualification import make_execution_input, verify_preparation

    root = Path(__file__).resolve().parents[2]
    work = tmp_path / "work"
    (work / "preparation").mkdir(parents=True)
    shutil.copy2(
        root / "results/images/r2_preparation/grouping_policy.json",
        work / "preparation/grouping_policy.json",
    )
    verify_preparation(root, work)

    # Retain split-policy corruption rejection check.
    policy_path = work / "preparation/grouping_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["split_assignment_sha256"] = "wrong"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError, match="split_assignment_sha256"):
        verify_preparation(root, work)

    # Construct temporary pre-execution notebook fixture with exact expected marker.
    fixture_root = tmp_path / "fixture_repo"
    nb_dir = fixture_root / "notebooks"
    nb_dir.mkdir(parents=True)
    old_marker = (
        "**Status: production execution pending central authorization.** "
        "No fabricated results: this R2 candidate has not been executed on the production data."
    )
    expected_new_marker = (
        "**Status: authorized local execution.** "
        "This notebook records the actual local run; results require central review."
    )
    fixture_nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell(f"# Plant Disease R2\n\n{old_marker}\n"),
            nbformat.v4.new_code_cell("x = 1\ny = x + 2\n"),
            nbformat.v4.new_code_cell("assert y == 3\n"),
        ]
    )
    fixture_nb_path = nb_dir / "03_plant_disease_classification.ipynb"
    nbformat.write(fixture_nb, fixture_nb_path)

    dest = tmp_path / "authorized.ipynb"
    make_execution_input(fixture_root, dest)

    source = nbformat.read(fixture_nb_path, as_version=4)
    actual = nbformat.read(dest, as_version=4)

    # All code-cell sources preserved identically.
    source_code = [c for c in source.cells if c.cell_type == "code"]
    actual_code = [c for c in actual.cells if c.cell_type == "code"]
    assert len(actual_code) == len(source_code) == 2
    assert all(a.source == b.source for a, b in zip(actual_code, source_code))
    # Expected lifecycle transformation applied.
    assert expected_new_marker in actual.cells[0].source
    assert old_marker not in actual.cells[0].source
    assert not any(
        "pending" in c.source.lower() or "scaffold" in c.source.lower()
        for c in actual.cells
    )
    # No invented execution outputs or counts.
    assert all(not c.outputs and c.execution_count is None for c in actual_code)

    # Negative check: wrong lifecycle marker fails closed.
    bad_root = tmp_path / "bad_fixture_repo"
    (bad_root / "notebooks").mkdir(parents=True)
    bad_nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# Plant Disease\n\nExecuted notebook.\n"),
            nbformat.v4.new_code_cell("x = 1\n"),
        ]
    )
    nbformat.write(bad_nb, bad_root / "notebooks" / "03_plant_disease_classification.ipynb")
    with pytest.raises(ValueError, match="Expected source notebook lifecycle marker not found"):
        make_execution_input(bad_root, tmp_path / "bad_out.ipynb")

    # Negative check: leftover 'pending' or 'scaffold' marker in another cell fails closed.
    extra_root = tmp_path / "extra_marker_repo"
    (extra_root / "notebooks").mkdir(parents=True)
    extra_nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell(f"# Plant Disease R2\n\n{old_marker}\n"),
            nbformat.v4.new_markdown_cell("Section note: still scaffold text here."),
            nbformat.v4.new_code_cell("x = 1\n"),
        ]
    )
    nbformat.write(extra_nb, extra_root / "notebooks" / "03_plant_disease_classification.ipynb")
    with pytest.raises(ValueError, match="Unexpected lifecycle marker remains"):
        make_execution_input(extra_root, tmp_path / "extra_out.ipynb")

    # Independent read-only verification that the published production notebook
    # retains real executed code cells and outputs with no execution errors.
    prod_nb = nbformat.read(root / "notebooks/03_plant_disease_classification.ipynb", as_version=4)
    prod_code = [c for c in prod_nb.cells if c.cell_type == "code"]
    assert len(prod_code) >= 1
    assert all(c.execution_count is not None for c in prod_code)
    assert all(not any(o.output_type == "error" for o in c.outputs) for c in prod_code)
    assert any(len(c.outputs) > 0 for c in prod_code)


def test_qualification_rejects_wrong_source_and_failed_step(tmp_path):
    import os, sys
    from src.images.local_qualification import validate_source_revision, run_step
    root=Path(__file__).resolve().parents[2]
    with pytest.raises(ValueError,match='Unexpected source revision'): validate_source_revision(root,'0'*40)
    with pytest.raises(RuntimeError,match='failed'):
        run_step('failure',[sys.executable,'-c','raise SystemExit(7)'],root,tmp_path,os.environ.copy())
    assert 'Exit code: 7' in (tmp_path/'failure.log').read_text()


def test_synthetic_sequential_workflow_captures_winner_before_parity(tmp_path):
    from src.images.review_workflow import evaluate_test_finalists
    from src.images.training import FAMILY_ORDER
    # Synthetic stand-ins only: no production data or model tuning.
    finals=tmp_path/'finals';results=tmp_path/'results';finals.mkdir();results.mkdir()
    x=np.array([[1.,0.],[0.,1.],[.9,.1],[.8,.2]],dtype=np.float32)
    y=np.array(['a','b','a','b'])
    model=DummyClassifier(strategy='most_frequent').fit(x[:2],y[:2])
    for family in FAMILY_ORDER: joblib.dump(model,finals/(family+'.joblib'))
    selection={'selected_family':'linear_svc'};(results/'model_selection.json').write_text(json.dumps(selection))
    records=[{'split':'test','relative_path':f'folder/{i}.jpg','group_source':('verified_leaf_map' if i%2==0 else 'conservative_inferred_sequence')} for i in range(4)]
    val={f:{'accuracy':.5,'balanced_accuracy':.5,'macro_precision':.5,'macro_recall':.5,'macro_f1':.5,'weighted_f1':.5} for f in FAMILY_ORDER}
    timings={f:{'fit_seconds':0.,'validation_predict_seconds':0.} for f in FAMILY_ORDER}
    metrics,examples,diagnostics,reference=evaluate_test_finalists(x,y,records,['a','b'],selection,val,timings,finals,results)
    assert len(reference['samples'])==2
    assert reference['samples'][0]['relative_path']=='folder/0.jpg'
    assert reference['samples'][1]['relative_path']=='folder/1.jpg'
    assert diagnostics['linear_svc']['support']==2
    assert all(reference['samples'][i]['class_name']=='a' for i in (0,1))


def test_r1_integrity_gate_checks_model_and_metadata(tmp_path,monkeypatch):
    from src.images import local_qualification as qualify
    path=tmp_path/'models/images';path.mkdir(parents=True)
    model=path/'best_model.joblib';model.write_bytes(b'synthetic model')
    meta=path/'metadata.json';meta.write_bytes(b'synthetic metadata')
    monkeypatch.setattr(qualify,'R1_SHA',sha256_file(model))
    monkeypatch.setattr(qualify,'R1_BYTES',model.stat().st_size)
    monkeypatch.setattr(qualify,'R1_METADATA_SHA',sha256_file(meta))
    qualify.verify_r1_artifact(tmp_path)
    meta.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='metadata'): qualify.verify_r1_artifact(tmp_path)
    meta.write_bytes(b'synthetic metadata');model.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='artifact'): qualify.verify_r1_artifact(tmp_path)


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_release_memory_non_linux_never_loads_libc(monkeypatch, platform):
    import ctypes
    import gc
    from src.images import training
    collected = []
    def unexpected(*args, **kwargs):
        raise AssertionError("Non-Linux memory release must not load libc")
    with monkeypatch.context() as m:
        m.setattr(training.sys, "platform", platform)
        m.setattr(gc, "collect", lambda: collected.append(True))
        m.setattr(ctypes, "CDLL", unexpected)
        training.release_memory()
    assert collected == [True]


def test_release_memory_linux_optional_trim(monkeypatch):
    import ctypes
    import gc
    from types import SimpleNamespace
    from src.images import training
    calls = []
    def fake_cdll(name):
        assert name is None
        return SimpleNamespace(malloc_trim=lambda value: calls.append(value))
    with monkeypatch.context() as m:
        m.setattr(training.sys, "platform", "linux")
        m.setattr(gc, "collect", lambda: calls.append("collect"))
        m.setattr(ctypes, "CDLL", fake_cdll)
        training.release_memory()
        m.setattr(ctypes, "CDLL", lambda name: SimpleNamespace())
        training.release_memory()
    assert calls == ["collect", 0, "collect"]
