"""Audit additional explicit leaf-number sequences without changing splits.

The identifiers are inferred from filenames, not verified author leaf IDs.
This audit does not assert that decimal suffixes prove physical identity.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json, re
from .dataset import build_splits, leaf_lookup_key

PATTERN=re.compile(r'^(gh_hl|ghlb2|ghlb2es)\s+leaf\s+(\d+)(?:\.(\d+))?$',re.I)


def audit_sequences(records):
    groups=defaultdict(list)
    for r in records:
        key=leaf_lookup_key(Path(r['relative_path']).name); match=PATTERN.fullmatch(key)
        if match and r['group_source']=='derived_filename_key':
            groups[(r['class_name'],match[1].lower(),int(match[2]))].append(r)
    counts=Counter(); examples=[]
    for key,rows in groups.items():
        parts={r['split'] for r in rows}; folds={r['cv_fold'] for r in rows if r['split']=='train'}
        if len(parts)>1 or len(folds)>1:
            counts['crossing_groups']+=1; counts['images_in_crossing_groups']+=len(rows)
            counts['test_vs_other']+=int('test' in parts and len(parts)>1)
            counts['train_vs_validation']+=int('train' in parts and 'validation' in parts)
            counts['cv_folds']+=int(len(folds)>1)
            if len(examples)<12:
                examples.append({'sequence':key,'records':[{'path':r['relative_path'],'split':r['split'],'cv_fold':r['cv_fold']} for r in rows]})
    return {'scope':'Additional explicit series/Leaf N[.photo] names; filename-derived candidates, not verified physical identifiers',
            'matched_images':sum(map(len,groups.values())),'groups':len(groups),'crossings':dict(counts),'examples':examples,
            'note':'These are plausible same-leaf sequences; similarity/label inspection needed. Results of the current R1 evaluation are qualified until resolved.'}

if __name__=='__main__':
    records=build_splits('data/plant_disease/plantvillage/raw/color','data/plant_disease/plantvillage').records
    result=audit_sequences(records)
    Path('results/images/additional_leaf_sequence_audit_r1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='examples'},indent=2))
