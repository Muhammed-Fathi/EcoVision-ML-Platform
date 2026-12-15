"""Explicit local preparation and, only after authorization, R2 qualification.

Run ``python -m src.images.local_qualification --help``. Never uploads, merges,
or declares acceptance. Raw data, run staging, backups, and logs remain ignored.
"""
from __future__ import annotations
import argparse, csv, json, os, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
from .training import sha256_file, parity_against_reference

R1_SHA='a706c309ef453422c1e8d795bc511bc692e66382f165e9562fe02a7e6e5226f2'
R1_BYTES=90661335
R1_METADATA_SHA='18609f4962599ecd01dd780046b3fa450247743849e8171baddd59ff334acc2f'


def source_revision(root: Path) -> str:
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(root),text=True).strip()


def validate_source_revision(root: Path, expected: str):
    if len(expected)!=40 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Expected source revision must be a full lowercase 40-character SHA')
    actual=source_revision(root)
    if actual!=expected: raise ValueError(f'Unexpected source revision: expected {expected}, got {actual}')
    dirty=subprocess.check_output(['git','status','--porcelain'],cwd=str(root),text=True)
    if dirty.strip(): raise ValueError('Worktree must be clean before qualification; preserve any local changes first')
    return actual


def verify_r1_artifact(root: Path):
    path=root/'models/images/best_model.joblib'
    if not path.is_file() or path.stat().st_size!=R1_BYTES or sha256_file(path)!=R1_SHA:
        raise ValueError('Existing R1 artifact does not match the pinned hash and size; refusing to replace it')
    if sha256_file(root/'models/images/metadata.json')!=R1_METADATA_SHA:
        raise ValueError('Existing R1 metadata does not match the pinned hash')


def run_step(name, command, root, logs, env):
    """Run one mandatory step without a shell; preserve its real exit code and output."""
    logfile=logs/f'{name}.log'; start=time.time()
    with logfile.open('w',encoding='utf-8') as stream:
        stream.write('Command: '+repr(command)+'\n');stream.flush()
        result=subprocess.run(command,cwd=str(root),env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
        stream.write(f'\nExit code: {result.returncode}; elapsed seconds: {time.time()-start:.2f}\n')
    print(name,'exit',result.returncode,'log',logfile,flush=True)
    if result.returncode: raise RuntimeError(f'Mandatory gate {name} failed; inspect {logfile}')


def verify_preparation(root, work):
    committed=json.loads((root/'results/images/r2_preparation/grouping_policy.json').read_text())
    current=json.loads((work/'preparation/grouping_policy.json').read_text())
    for key in ('dataset_inventory_sha256','grouping_policy_version','split_assignment_sha256','grouping_source_file_sha256'):
        # Policy version is called policy_version in the canonical file.
        field='policy_version' if key=='grouping_policy_version' else key
        if current[field] != committed[field]: raise ValueError(f'Prepared policy differs from reviewed evidence: {field}')
    if current['independent_repeat_sha256'] != current['split_assignment_sha256']:
        raise ValueError('Independent split reconstruction did not match')


def notebook_syntax(root):
    import nbformat
    nb=nbformat.read(root/'notebooks/03_plant_disease_classification.ipynb',as_version=4);nbformat.validate(nb)
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=='code': compile(cell.source,f'notebook cell {i}','exec')
    return len(nb.cells)



def make_execution_input(root: Path, destination: Path):
    """Before execution only, replace the source notebook's honest lifecycle marker.

    The executable code and all outputs remain unmodified. The prepared input is
    retained beside the real executed notebook so this transformation is auditable.
    """
    import nbformat
    nb=nbformat.read(root/'notebooks/03_plant_disease_classification.ipynb',as_version=4)
    old='**Status: production execution pending central authorization.** No fabricated results: this R2 candidate has not been executed on the production data.'
    new='**Status: authorized local execution.** This notebook records the actual local run; results require central review.'
    if old not in nb.cells[0].source: raise ValueError('Expected source notebook lifecycle marker not found')
    nb.cells[0].source=nb.cells[0].source.replace(old,new)
    if any('pending' in c.source.lower() or 'scaffold' in c.source.lower() for c in nb.cells):
        raise ValueError('Unexpected lifecycle marker remains in execution input')
    nbformat.write(nb,destination)


def verify_staged(root, staged):
    """Verify actual staged evidence and run fresh-process parity without loading the model here."""
    import nbformat
    staged=Path(staged); model=staged/'best_model.joblib'; meta_path=staged/'metadata.json'
    meta=json.loads(meta_path.read_text()); frozen=json.loads((staged/'model_selection.json').read_text())
    expected=json.loads((staged/'demo_examples.json').read_text())['examples']
    if meta['training_source_revision']!=source_revision(root): raise ValueError('Training source revision mismatch')
    policy=json.loads((root/'results/images/r2_preparation/grouping_policy.json').read_text())
    if meta['splits']['split_assignment_digest_sha256']!=policy['split_assignment_sha256']: raise ValueError('Artifact split binding mismatch')
    if sha256_file(model)!=meta['artifact_sha256'] or model.stat().st_size!=meta['artifact_size_bytes']: raise ValueError('Staged artifact mismatch')
    with (staged/'model_comparison.csv').open(encoding='utf-8',newline='') as handle: rows=list(csv.DictReader(handle))
    if len(rows)!=3 or {r['model_family'] for r in rows}!={'linear_svc','random_forest','knn'}: raise ValueError('Three-model comparison missing')
    best=[r['model_family'] for r in rows if r['is_best'].strip().lower() in ('true','1')]
    if best != [frozen['selected_family']] or meta['model_family']!=frozen['selected_family']: raise ValueError('Frozen selection mismatch')
    notebook=nbformat.read(staged/'executed.ipynb',as_version=4)
    code=[c for c in notebook.cells if c.cell_type=='code']
    if not code or any(c.execution_count is None or any(o.output_type=='error' for o in c.outputs) for c in code):
        raise ValueError('Notebook did not complete all code cells without errors')
    color=root/'data/plant_disease/plantvillage/raw/color'
    parity=parity_against_reference([color/r['relative_path'] for r in expected],expected,
        repo_root=root,model_path=model,metadata_path=meta_path)
    if not parity['full_match']: raise ValueError('Fresh process parity failed')
    return {'artifact_sha256':meta['artifact_sha256'],'artifact_size_bytes':model.stat().st_size,
            'split_assignment_sha256':meta['splits']['split_assignment_digest_sha256'],'parity':parity}


def backup_r1(root, dest):
    dest.mkdir(parents=True,exist_ok=False)
    shutil.copytree(root/'models/images',dest/'models_images')
    shutil.copytree(root/'results/images',dest/'results_images')
    shutil.copy2(root/'notebooks/03_plant_disease_classification.ipynb',dest/'candidate_notebook.ipynb')
    if sha256_file(dest/'models_images/best_model.joblib')!=R1_SHA: raise ValueError('Backup artifact integrity check failed')


def promote(root, staged):
    """Publish only after all gates pass; the separate backup is never deleted."""
    staged=Path(staged); result=root/'results/images'; result.mkdir(parents=True,exist_ok=True)
    for item in staged.iterdir():
        if item.name in ('best_model.joblib','metadata.json','executed.ipynb','finalists','preparation'): continue
        dest=result/item.name
        if item.is_dir(): shutil.copytree(item,dest,dirs_exist_ok=True)
        elif item.is_file(): shutil.copy2(item,dest)
    for name in ('best_model.joblib','metadata.json'):
        dest=root/'models/images'/name; temporary=dest.with_suffix(dest.suffix+'.tmp')
        shutil.copyfile(staged/name,temporary); os.replace(temporary,dest)
    shutil.copy2(staged/'executed.ipynb',root/'notebooks/03_plant_disease_classification.ipynb')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('prepare','train'),required=True)
    parser.add_argument('--expected-revision',required=True,help='Full centrally reviewed 40-character source SHA')
    parser.add_argument('--authorize-training',action='store_true',help='Use only after central explicitly authorizes the full local run')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[2]
    if sys.version_info[:2]!=(3,11): raise RuntimeError('Python 3.11 is required')
    validate_source_revision(root,args.expected_revision);verify_r1_artifact(root)
    if args.phase=='train' and not args.authorize_training:
        raise RuntimeError('Full training is not authorized; pass --authorize-training only after central approval')
    runid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    work=root/'data/plant_disease/local_qualification'/runid;logs=work/'logs';logs.mkdir(parents=True)
    env=os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[key]='2'
    py=sys.executable
    for name,cmd in [('pip_check',[py,'-m','pip','check']),('environment',[py,'scripts/check_environment.py']),
                     ('dataset_verify',[py,'scripts/download_plant_disease.py','--verify-only']),
                     ('prepare_split',[py,'-m','src.images.prepare_r2','--root',str(root),'--repeat','--output',str(work/'preparation')]),
                     ('pytest_pre',[py,'-m','pytest','-q'])]:
        run_step(name,cmd,root,logs,env)
    verify_preparation(root,work);print('Notebook cells compiled:',notebook_syntax(root),flush=True)
    if args.phase=='prepare':
        print('Preparation complete. No model training was run; no acceptance is claimed. Logs:',logs,flush=True);return 0
    run_step('register_local_kernel',[py,'-m','ipykernel','install','--prefix',sys.prefix,'--name','ecovision','--display-name','EcoVision Python'],root,logs,env)
    backup=work/'backup_r1';backup_r1(root,backup)
    env['ECOVISION_R2_TRAIN_APPROVED']='1';env['ECOVISION_EXPECTED_SOURCE_REVISION']=args.expected_revision;env['ECOVISION_REPO_ROOT']=str(root);env['ECOVISION_EXPECTED_PYTHON']=str(Path(sys.executable).resolve())
    marker=root/'data/plant_disease/r2_active_run.json'
    if marker.exists(): marker.unlink()
    nbout=work/'notebook_output';nbout.mkdir()
    execution_input=work/'authorized_execution_input.ipynb';make_execution_input(root,execution_input)
    run_step('notebook',[py,'-m','jupyter','nbconvert','--to','notebook','--execute','--ExecutePreprocessor.timeout=-1',
             '--output','executed.ipynb','--output-dir',str(nbout),str(execution_input)],root,logs,env)
    if not marker.exists(): raise RuntimeError('Notebook did not record a staging directory')
    staged=Path(json.loads(marker.read_text())['run_dir']).resolve()
    if not staged.is_relative_to((root/'data/plant_disease/r2_runs').resolve()): raise ValueError('Invalid notebook staging path')
    shutil.copy2(nbout/'executed.ipynb',staged/'executed.ipynb')
    run_step('pytest_post',[py,'-m','pytest','-q'],root,logs,env)
    evidence=verify_staged(root,staged)
    # Recheck source cleanliness and the originals before touching published outputs.
    validate_source_revision(root,args.expected_revision);verify_r1_artifact(root)
    # All mandatory gates have passed; explicit local training authorization permits promotion.
    promote(root,staged)
    (work/'qualification_evidence.json').write_text(json.dumps({'source_revision':args.expected_revision,'checks':evidence,
        'backup_r1':str(backup),'staging':str(staged),'note':'Local evidence only; no acceptance, upload, or merge.'},indent=2)+'\n')
    print('Local run complete; evidence requires central review. No upload or merge performed. Logs:',logs,flush=True)
    return 0

if __name__=='__main__':
    try: raise SystemExit(main())
    except Exception as exc:
        print(f'Qualification stopped: {exc}',file=sys.stderr); raise SystemExit(1)
