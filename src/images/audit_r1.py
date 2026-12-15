"""Repeatable R1 grouping coverage and conservative image-similarity audit.

A <=2 dHash distance is only a candidate, not proof of the same leaf. Three
bit blocks provide an exhaustive index for this threshold (pigeonhole rule).
Full-resolution RGB MAE is reported only for these candidates. Neither photo
number adjacency nor a low perceptual distance certifies a physical leaf.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import numpy as np
from PIL import Image
from .dataset import (build_splits, leaf_lookup_key, load_leaf_map,
                      load_official_test_paths, split_assignment_digest)
from .quality import _dhash_64


def dhash_candidate_pairs(hashes, classes, max_hamming=2):
    if max_hamming != 2:
        raise ValueError('This index is exhaustive only for hamming <= 2')
    buckets = defaultdict(list)
    for i, (h, cls) in enumerate(zip(hashes, classes)):
        v = int(h)
        for part, (shift, width) in enumerate(((0,22),(22,21),(43,21))):
            buckets[(cls,part,(v >> shift) & ((1 << width)-1))].append(i)
    pairs = set()
    for members in buckets.values():
        for pos, i in enumerate(members):
            for j in members[pos+1:]:
                if (int(hashes[i]) ^ int(hashes[j])).bit_count() <= 2:
                    pairs.add((i,j))
    return sorted(pairs)


def boundary(a, b):
    if a['split'] != b['split']:
        return '/'.join(sorted((a['split'],b['split'])))
    if a['split'] == 'train' and a['cv_fold'] != b['cv_fold']:
        return 'cv_fold'
    return 'same_partition_and_fold'


def make_audit(work, output):
    work=Path(work); root=work/'raw/color'; split=build_splits(root,work)
    records=split.records; leafmap=load_leaf_map(work); official=load_official_test_paths(work)
    classes=sorted({r['class_name'] for r in records})
    byclass={}; bypartition={}; ambiguity=Counter(); examples=defaultdict(list)
    for r in records:
        cls=r['class_name']; part=r['split']; verified=r['group_source'] != 'derived_filename_key'
        row=byclass.setdefault(cls,{'verified':0,'unverified':0}); row['verified' if verified else 'unverified'] += 1
        row=bypartition.setdefault(part,{'verified':0,'unverified':0}); row['verified' if verified else 'unverified'] += 1
        key=leaf_lookup_key(r['relative_path'].split('/',1)[1]); entries=leafmap.get(key,[])
        matches=[x for x in entries if x.rsplit(':::',1)[0]==cls]
        status=('ambiguous_class_matches' if len(matches)>1 else 'no_key' if not entries else 'other_class_only' if not matches else 'unique_class_match')
        ambiguity[status]+=1
        if status!='unique_class_match' and len(examples[status])<8: examples[status].append({'class':cls,'key':key,'entries':entries[:5]})
    dh=[]
    for i,r in enumerate(records):
        with Image.open(root/r['relative_path']) as im:
            gray=np.asarray(im.convert('L').resize((9,8),Image.Resampling.BILINEAR),dtype=np.uint8)
        dh.append(_dhash_64(gray))
        if i and i%10000==0: print('dhash',i,flush=True)
    pairs=dhash_candidate_pairs(dh,[r['class_name'] for r in records]); print('candidate pairs',len(pairs),flush=True)
    counts=Counter(); near=Counter(); cross_examples=[]
    for i,j in pairs:
        a,b=records[i],records[j]; category=boundary(a,b); counts[category]+=1
        # Only potentially crossing pairs need full-resolution verification here.
        if category=='same_partition_and_fold': continue
        with Image.open(root/a['relative_path']) as im: aa=np.asarray(im.convert('RGB'),dtype=np.int16)
        with Image.open(root/b['relative_path']) as im: bb=np.asarray(im.convert('RGB'),dtype=np.int16)
        if aa.shape!=bb.shape: continue
        mae=float(np.abs(aa-bb).mean())
        if mae < 2:
            near[category]+=1
        if len(cross_examples)<20 and mae<8:
            cross_examples.append({'a':a['relative_path'],'b':b['relative_path'],'boundary':category,'mae':round(mae,4),'dhash_hamming':(int(dh[i])^int(dh[j])).bit_count()})
    result={'source_revision':'7f7ecc7e1eaca78107e3affe7cb5abd9427e139a','split_digest':split_assignment_digest(records),
        'coverage_per_class':byclass,'coverage_per_partition':bypartition,'lookup_status':dict(ambiguity),'lookup_examples':dict(examples),
        'official_test_paths':len(official),'eligible_official_test':sum(r['official_test_member'] for r in records),
        'excluded_exact_duplicate_count':len(split.excluded),'group_crossing_checks':split.diagnostics['verification'],
        'near_duplicate_audit':{'scope':'same-class eligible images, exhaustive dHash Hamming <= 2 candidates, cross-boundary full-resolution RGB MAE < 2',
             'candidate_counts':dict(counts),'cross_boundary_mae_lt_2':dict(near),'low_mae_examples':cross_examples,
             'limitations':'dHash threshold and pixel MAE cannot detect all same-leaf photographs; this is not proof of physical independence.'},
        'qualification':'Derived filename groups are not verified physical leaves; unmatched photos may cross evaluation boundaries.'}
    Path(output).write_text(json.dumps(result,indent=2)+'\n'); print('saved',output,flush=True)
    return result

if __name__=='__main__':
    make_audit('data/plant_disease/plantvillage','results/images/grouping_audit_r1.json')
