"""Memory-bounded helpers for the A3 R1 validation-first evaluation.

Finalists are fitted and saved one at a time; the immutable selection record is
written before the function accepting held-out labels is called. All temporary
models are kept under the ignored feature-cache directory, never in Git.
"""
from __future__ import annotations
import gc, json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from .models import compute_metrics
from .training import FAMILY_ORDER, FAMILY_DISPLAY, fit_finalist, select_winner, per_class_metrics, release_memory, describe_model


def fit_validation_finalists(X, y, parts, tuned, classes, temp_dir, results_dir):
    temp=Path(temp_dir); temp.mkdir(parents=True,exist_ok=True)
    results=Path(results_dir); results.mkdir(parents=True,exist_ok=True)
    train=np.flatnonzero(parts=='train'); val=np.flatnonzero(parts=='validation')
    metrics={}; timings={}
    for family in FAMILY_ORDER:
        t=time.perf_counter()
        model, fit_s=fit_finalist(family,tuned[family].best_params,X[train],y[train])
        t=time.perf_counter(); pred=np.concatenate([model.predict(X[val[i:i+512]]) for i in range(0,len(val),512)]); elapsed=time.perf_counter()-t
        metrics[family]=compute_metrics(y[val],pred,labels=classes)
        timings[family]={'fit_seconds':fit_s,'validation_predict_seconds':elapsed}
        joblib.dump(model,temp/f'{family}.joblib',compress=3)
        print(f'validation {family}: {metrics[family]} fit={fit_s}s predict={elapsed:.3f}s',flush=True)
        del model,pred; release_memory()
    selection=select_winner(metrics)
    selection['selection_data']='validation only; prior RF test exposure disclosed in handoff'
    selection['selected_params']={f:tuned[f].best_params for f in FAMILY_ORDER}
    selection['validation_metrics']=metrics
    path=results/'model_selection.json'; tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(selection,indent=2)+'\n'); tmp.replace(path)
    print('Selection persisted before test evaluation:',path,selection['selected_family'],flush=True)
    return selection,metrics,timings


def evaluate_test_finalists(X,y,records,classes,selection,validation_metrics,timings,temp_dir,results_dir):
    # Fail closed if the freeze record was not persisted or differs from caller data.
    result_dir=Path(results_dir); frozen=json.loads((result_dir/'model_selection.json').read_text())
    if frozen != selection: raise ValueError('Persisted selection does not match frozen choice')
    parts=np.array([r['split'] for r in records]); idx=np.flatnonzero(parts=='test')
    verified=np.array([records[i]['group_source'] in ('verified_leaf_map','verified_alias_apple_frogeye_spot','verified_alias_target_spot') for i in idx])
    rows=[]; metrics={}; diagnostics={}; examples={}; reference=None
    for family in FAMILY_ORDER:
        model=joblib.load(Path(temp_dir)/f'{family}.joblib')
        start=time.perf_counter(); chunks=[]
        for offset in range(0,len(idx),512): chunks.append(model.predict(X[idx[offset:offset+512]]))
        predicted=np.concatenate(chunks); pred_s=time.perf_counter()-start; actual=y[idx]
        m=compute_metrics(actual,predicted,labels=classes); metrics[family]=m
        cls=pd.DataFrame(per_class_metrics(actual,predicted,classes)); cls.to_csv(result_dir/f'per_class_metrics_test_{family}.csv',index=False)
        cm=confusion_matrix(actual,predicted,labels=classes)
        pd.DataFrame(cm,index=classes,columns=classes).to_csv(result_dir/f'confusion_matrix_test_{family}.csv',index_label='true_class')
        verified_classes=sorted(set(actual[verified])); vm=compute_metrics(actual[verified],predicted[verified],labels=verified_classes)
        diagnostics[family]={'support':int(verified.sum()),'class_coverage':len(verified_classes),'class_names':verified_classes,'metrics':vm,
          'per_class':per_class_metrics(actual[verified],predicted[verified],classes),
          'caveat':'Supplementary verified-group subset of this same test partition; not external validation.'}
        wrong=np.flatnonzero(actual != predicted); right=np.flatnonzero(actual == predicted)
        examples[family]={'correct':[{'relative_path':records[int(idx[i])]['relative_path'],'true':str(actual[i]),'predicted':str(predicted[i])} for i in right[:4]],
                          'incorrect':[{'relative_path':records[int(idx[i])]['relative_path'],'true':str(actual[i]),'predicted':str(predicted[i])} for i in wrong[:4]],'error_count':int(len(wrong))}
        if family == selection['selected_family']:
            if not len(right) or not len(wrong):
                raise ValueError('Winner needs at least one correct and one incorrect demo example')
            sample=np.array([right[0], wrong[0]])
            proba=model.predict_proba(X[idx[sample]]) if hasattr(model,'predict_proba') else None
            classes_for_model=[str(c) for c in model.classes_]
            refs=[]
            for row_no, pos in enumerate(sample):
                name=str(predicted[pos]); confidence=None if proba is None else float(proba[row_no,classes_for_model.index(name)])
                refs.append({'relative_path':records[int(idx[pos])]['relative_path'],'class_name':name,'confidence':confidence})
            reference={'samples':refs,'model_description':describe_model(model),'has_predict_proba':hasattr(model,'predict_proba')}
        rows.append({'model_name':FAMILY_DISPLAY[family], 'model_family':family,
                     **{f'validation_{k}':v for k,v in validation_metrics[family].items()},
                     **{f'test_{k}':v for k,v in m.items()}, **timings[family],
                     'test_predict_seconds':pred_s,'is_best':family==selection['selected_family']})
        print('test',family,m,'seconds',round(pred_s,2),flush=True)
        del model,predicted,chunks; release_memory()
    pd.DataFrame(rows).to_csv(result_dir/'model_comparison.csv',index=False)
    (result_dir/'verified_group_test_diagnostic.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    (result_dir/'error_analysis.json').write_text(json.dumps({'per_model':examples,'limitations':['Prior RF test exposure; no independent field validation.','Derived filename groups may leave residual same-leaf leakage.']},indent=2)+'\n')
    if reference is None: raise ValueError('Winner reference was not captured')
    return metrics,examples,diagnostics,reference
