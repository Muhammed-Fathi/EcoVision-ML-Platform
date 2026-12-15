"""Reconstruct and audit the fixed R2 grouping/split without fitting a model.

Run after verifying the pinned inventory. This module is safe to import on
Windows; no worker processes are spawned. CSV contains relative paths only.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, subprocess
from collections import Counter, defaultdict
from pathlib import Path
from .dataset import (build_splits, split_assignment_digest, legacy_group_of_image,
    load_leaf_map, load_official_test_paths, explicit_sequence_key, leaf_lookup_key,
    _assign_stratified_group_folds, _select_group_safe_tuning_subset,
    GROUP_SOURCE_VERIFIED, GROUP_SOURCE_ALIAS_APPLE, GROUP_SOURCE_ALIAS_TARGET,
    GROUP_SOURCE_INFERRED, GROUP_SOURCE_DERIVED, GROUPING_POLICY_VERSION)
from .features import DEFAULT_FEATURE_CONFIG, build_input_schema

SOURCE_REVISION='1c419c73f355a9a3445807de372a4015c016da10'
DATA_REVISION='7f7ecc7e1eaca78107e3affe7cb5abd9427e139a'
INVENTORY='2ffd30e9502df7518ccf0481c6f6aa82ac8f478a538c8a27e48967abef7300ae'
PREVIOUS_DIGEST='fdae0a093938dcc6c0436a7cc20a45a6aeb0e78587aa315c601040308d4670e3'


def r1_records(paths, work, leafmap):
    """Reconstruct exact R1 assignment from original official mapping and R1 rules."""
    official=load_official_test_paths(work); groups={p:legacy_group_of_image(p,leafmap)[0] for p in paths}
    testgroups={groups[p] for p in paths if p in official}
    test={p for p in paths if groups[p] in testgroups}
    pool=sorted(p for p in paths if p not in test)
    fold=_assign_stratified_group_folds(pool,groups,10,42,label='legacy-validation')
    validation={p for p,f in zip(pool,fold) if f==0}; train=[p for p in pool if p not in validation]
    for cls in sorted({p.split('/',1)[0] for p in pool}):
        if any(p.split('/',1)[0]==cls for p in validation): continue
        candidates=[p for p in train if p.split('/',1)[0]==cls]
        if candidates:
            moved={p for p in train if groups[p]==groups[candidates[0]]}
            validation |= moved; train=[p for p in train if p not in moved]
    cv=_assign_stratified_group_folds(train,groups,3,42,label='legacy-cv'); byfold=dict(zip(train,cv))
    tuning=set(_select_group_safe_tuning_subset(train,groups,fraction=.28,target_images=12000,seed=42))
    return [{'relative_path':p,'split':'test' if p in test else 'validation' if p in validation else 'train',
             'cv_fold':byfold.get(p,-1),'in_tuning_subset':p in tuning,'leaf_group':groups[p]} for p in paths]


def sequence_crossings(records, sequence_field='sequence_key'):
    by=defaultdict(list)
    for r in records:
        key=r.get(sequence_field)
        if key: by[key].append(r)
    counts=Counter(); examples=[]
    for key, rows in sorted(by.items()):
        parts={r['split'] for r in rows}; folds={r['cv_fold'] for r in rows if r['split']=='train'}
        if len(parts)>1 or len(folds)>1:
            counts['any']+=1;counts['test_vs_other']+=int('test' in parts and len(parts)>1)
            counts['train_validation']+=int('train' in parts and 'validation' in parts)
            counts['cv']+=int(len(folds)>1)
            if len(examples)<20: examples.append(key)
    return dict(counts),examples


def prepare(root: Path, *, repeat=False, output_dir: Path | None = None):
    root=Path(root).resolve(); work=root/'data/plant_disease/plantvillage'; color=work/'raw/color'
    out=Path(output_dir).resolve() if output_dir is not None else root/'results/images/r2_preparation';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'data/plant_disease/manifest.json').read_text())
    if manifest['integrity']['inventory_digest_sha256']!=INVENTORY or manifest['acquisition']['source_revision']!=DATA_REVISION:
        raise ValueError('Pinned dataset manifest identity mismatch')
    split=build_splits(color,work);records=split.records; digest=split_assignment_digest(records)
    if manifest['counts']['images'] != 54305 or len(records)!=54284 or len(split.excluded)!=21:
        raise ValueError('Pinned dataset count or exact duplicate exclusion mismatch')
    paths=[r['relative_path'] for r in records]; leaf=load_leaf_map(work)
    previous=r1_records(paths,work,leaf);previous_digest=split_assignment_digest(previous)
    if previous_digest!=PREVIOUS_DIGEST: raise ValueError(f'R1 reconstruction mismatch: {previous_digest}')
    prev_by={r['relative_path']:r for r in previous}; previous_test={p for p,r in prev_by.items() if r['split']=='test'}
    now_test={r['relative_path'] for r in records if r['split']=='test'}
    if previous_test-now_test: raise ValueError('Previously evaluated R1 test records moved out of test')
    for r in previous: r['sequence_key']=explicit_sequence_key(r['relative_path'])
    old_cross,old_examples=sequence_crossings(previous); new_cross,new_examples=sequence_crossings(records)
    if new_cross: raise ValueError(f'Accepted sequences cross evaluation boundaries: {new_cross}')
    # Independently check each R1 author group / alias was not split by closure.
    baseline_groups = defaultdict(list)
    for r in records:
        old_group, old_source = legacy_group_of_image(r['relative_path'], leaf)
        if old_source in (GROUP_SOURCE_VERIFIED, GROUP_SOURCE_ALIAS_APPLE, GROUP_SOURCE_ALIAS_TARGET):
            baseline_groups[(old_source, old_group)].append(r)
    author_crossings = Counter()
    for (source, _), members in baseline_groups.items():
        if len({r['leaf_group'] for r in members}) != 1:
            raise ValueError('R2 closure split an existing author group')
        partitions={r['split'] for r in members}; folds={r['cv_fold'] for r in members if r['split']=='train'}
        if len(partitions)>1 or len(folds)>1: author_crossings[source]+=1
    if author_crossings: raise ValueError(f'Author groups cross boundaries: {author_crossings}')
    # R1 reported 235 keys for the three newly accepted series; reconstruct all of them.
    extra_previous=[r for r in previous if r['sequence_key'] and any(f'::{series}::' in r['sequence_key'] for series in ('gh_hl','ghlb2','ghlb2es'))]
    extra_cross,_=sequence_crossings(extra_previous)
    from .sequence_audit_r1 import PATTERN as R1_NUMBER_PATTERN
    strict_previous=[r for r in extra_previous if R1_NUMBER_PATTERN.fullmatch(leaf_lookup_key(r['relative_path'].split('/',1)[1]))
                     and legacy_group_of_image(r['relative_path'],leaf)[1] == GROUP_SOURCE_DERIVED]
    r1_extra_cross,_=sequence_crossings(strict_previous)
    if r1_extra_cross.get('any',0)!=235: raise ValueError(f'Expected 235 R1 crossing keys, got {r1_extra_cross}')
    repeat_digest=None
    if repeat:
        again=build_splits(color,work);repeat_digest=split_assignment_digest(again.records)
        if digest!=repeat_digest: raise ValueError('Independent reconstruction did not match')
    counts=Counter(r['split'] for r in records); sources=Counter(r['group_source'] for r in records)
    class_part=defaultdict(lambda:defaultdict(Counter));unmatched=Counter(); unmatched_examples=defaultdict(list)
    for r in records:
        cls=r['class_name']; part=r['split']; class_part[cls][part][r['group_source']]+=1
        # Broad, deliberately unaccepted leaf-like patterns, by normalized filename shape.
        key=r['relative_path'].split('/')[-1].lower()
        if 'leaf ' in key and not r['sequence_key'] and r['group_source']==GROUP_SOURCE_DERIVED:
            tail=key.rsplit('___',1)[-1]; pattern=re.sub(r'\d+','#',tail)
            label=f'{cls} | {pattern}';unmatched[label]+=1
            if len(unmatched_examples[label])<2: unmatched_examples[label].append(r['relative_path'])
    # CP03 predates the day rule; explicitly verify its prior test group completion too.
    official = load_official_test_paths(work)
    def cp03_group(p):
        gid, src = legacy_group_of_image(p,leaf)
        if explicit_sequence_key(p) and src == GROUP_SOURCE_DERIVED and gid.startswith('derived::'):
            cls, filename = p.split('/',1)
            return f'derived::{cls}::{leaf_lookup_key(filename)}'
        return gid
    cp03_groups = {p:cp03_group(p) for p in paths}
    cp03_test_groups = {cp03_groups[p] for p in paths if p in official}
    cp03_test = {p for p in paths if cp03_groups[p] in cp03_test_groups}
    if cp03_test - now_test: raise ValueError('Previously evaluated CP03 test moved out of test')
    # Class conflicts are not merged merely because series and leaf numbers match.
    cross_class_candidates=[]
    for r in records:
        if r['class_name'] != 'Tomato___Late_blight': continue
        key=leaf_lookup_key(r['relative_path'].split('/',1)[1])
        match=re.fullmatch(r'gh_hl\s+leaf\s+(\d+)(?:\.\d+)?',key)
        if not match: continue
        seq=f"sequence::Tomato___healthy::gh_hl::leaf::{int(match[1])}"
        counterparts=[{'path':q['relative_path'],'split':q['split'],'cv_fold':q['cv_fold']} for q in records if q['sequence_key']==seq]
        cross_class_candidates.append({'path':r['relative_path'],'split':r['split'],'cv_fold':r['cv_fold'],
            'counterparts':counterparts,'reason':'Same apparent series/number but conflicting class labels; physical identity not verified, cross-class union is not authorized without further evidence.'})
    group_sizes=Counter(r['leaf_group'] for r in records)
    derived_singletons=sum(group_sizes[r['leaf_group']]==1 for r in records if r['group_source']==GROUP_SOURCE_DERIVED)
    source_file=root/'src/images/dataset.py'; source_hash=hashlib.sha256(source_file.read_bytes()).hexdigest()
    policy={'policy_version':GROUPING_POLICY_VERSION,'dataset_inventory_sha256':INVENTORY,
        'grouping_source_revision':SOURCE_REVISION,'grouping_source_file_sha256':source_hash,
        'rules':['Author map exact class match; Apple Black rot and Tomato Target Spot verified aliases.',
          'Within Tomato late blight, same GHLB or GHLB_PS series and integer Leaf across day and decimal suffix.',
          'Within Tomato late blight, same GHLB2 or GHLB2ES series and integer Leaf across decimal suffix.',
          'Within Tomato healthy, same GH_HL series and integer Leaf across decimal suffix.',
          'Connected-component closure of every author/alias group and accepted sequence edge; preserve class and series boundaries.',
          'Other normalized filename groups remain unverified; no unique-leaf claim.',
          'Keep all R1 test records in test and complete R2 groups into test; stratified group-safe validation, CV and tuning, seed 42.'],
        'previous_split_sha256':PREVIOUS_DIGEST,'split_assignment_sha256':digest,'independent_repeat_sha256':repeat_digest,
        'counts':{'raw':54305,'eligible':len(records),'excluded':len(split.excluded),'train':counts['train'],'validation':counts['validation'],'test':counts['test'],'tuning':sum(r['in_tuning_subset'] for r in records)},
        'source_counts':dict(sources),'cv_fold_counts':dict(Counter(str(r['cv_fold']) for r in records if r['split']=='train')),
        'exclusions':split.excluded,'limits':['Inferred sequences are conservative hypotheses, not author-verified leaf IDs.','Other same-leaf photos may exist across group boundaries.','Earlier test results have been observed; no independent field validation.']}
    # Independent per-evidence boundary checks, including author groups and all accepted edges.
    checks=split.diagnostics['verification'];checks['accepted_sequence_crossings']=new_cross.get('any',0)
    checks['r1_235_sequence_crossings_before']=r1_extra_cross.get('any',0)
    checks['r1_235_sequence_crossings_remaining']=new_cross.get('any',0)
    checks['author_group_crossings']=author_crossings.get(GROUP_SOURCE_VERIFIED,0)
    checks['verified_alias_crossings']=sum(author_crossings.get(x,0) for x in (GROUP_SOURCE_ALIAS_APPLE,GROUP_SOURCE_ALIAS_TARGET))
    checks['cp03_test_moved_out']=len(cp03_test-now_test)
    checks['previous_test_retained']=len(previous_test & now_test); checks['previous_test_moved_out']=len(previous_test-now_test)
    coverage={p:len({r['class_name'] for r in records if r['split']==p}) for p in ('train','validation','test')}
    coverage['tuning']=len({r['class_name'] for r in records if r['in_tuning_subset']})
    audit={'split_digest':digest,'previous_digest_reconstructed':previous_digest,'repeated_digest':repeat_digest,
        'verification':checks,'counts':policy['counts'],'source_counts':dict(sources),'class_coverage':coverage,
        'coverage_per_class_and_partition':{k:{p:dict(c) for p,c in sorted(v.items())} for k,v in sorted(class_part.items())},
        'r1_sequence_crossings':old_cross,'r1_reported_235_crossings':r1_extra_cross,'r1_new_series_including_doubled_extension':extra_cross,'r2_sequence_crossings':new_cross,
        'sequence_link_counts':split.diagnostics['sequence_links_by_original_source'],
        'previous_test_added_vs_official': len(previous_test - load_official_test_paths(work)),
        'all_r2_test_added_vs_official': len(now_test - load_official_test_paths(work)),
        'previous_test_membership':{'previous_r1':len(previous_test),'r1_retained':len(previous_test & now_test),'r1_moved_out':len(previous_test-now_test),'added_vs_r1':len(now_test-previous_test),'previous_cp03':len(cp03_test),'cp03_retained':len(cp03_test & now_test),'cp03_moved_out':len(cp03_test-now_test)},
        'unaccepted_leaf_filename_patterns':dict(sorted(unmatched.items())), 'unaccepted_examples':dict(unmatched_examples),
        'cross_class_ambiguous_candidates':cross_class_candidates,
        'remaining_unverified_singleton_images':derived_singletons,
        'remaining_unverified_non_singleton_images':sources[GROUP_SOURCE_DERIVED]-derived_singletons,
        'unresolved_note':'Two GH_HL leaf-number names are in Tomato late blight while the documented GH_HL rule is scoped to Tomato healthy. Class labels conflict, so no cross-class edge is inferred without further evidence. Other unverified filename keys cannot establish physical independence.'}
    for name,data in [('grouping_policy.json',policy),('split_audit.json',audit),('feature_config.json',build_input_schema(DEFAULT_FEATURE_CONFIG)),
                      ('data_quality.json',{'project':'images','dataset_name':'PlantVillage','source_url':manifest['acquisition']['source_url'],
                         'record_count_before':54305,'record_count_after':len(records),'duplicate_count_before':len(split.excluded),'duplicate_count_after':0,
                         'missing_values_before':{'not_applicable':'image files'},'missing_values_after':{'not_applicable':'image files'},
                         'unreadable_files_before':0,'unreadable_files_after':0,
                         'steps':['Pinned inventory verification required','All files decoded for exact pixel hashing; any decode failure aborts preparation','Exact decoded-pixel duplicate exclusions','R2 grouping closure and deterministic split'],
                         'notes':['Prior near-duplicate analyses are historical; no exhaustive physical-identity claim.']})]:
        (out/name).write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    with (out/'split_manifest.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['relative_path','class_name','leaf_group','group_source','sequence_key','split','cv_fold','in_tuning_subset','official_test_member']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
    print(json.dumps({'counts':policy['counts'],'source_counts':dict(sources),'coverage':coverage,'previous_test':audit['previous_test_membership'],
       'r1_extra_crossings':r1_extra_cross,'r1_with_doubled_extension':extra_cross,'r2_crossings':new_cross,'split_digest':digest,'repeat_digest':repeat_digest},indent=2),flush=True)
    return audit

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.cwd());parser.add_argument('--repeat',action='store_true');parser.add_argument('--output',type=Path);args=parser.parse_args()
    prepare(args.root,repeat=args.repeat,output_dir=args.output)
