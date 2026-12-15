"""Audit author grouping maps as data; never execute upstream scripts."""
import collections
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from .dataset import group_of_image, load_leaf_map


def audit_upstream(work_dir, output):
    work=Path(work_dir); leaf=load_leaf_map(work); aggregate=collections.defaultdict(list)
    files=sorted((work/'leaf_grouping/filtered_leafmaps').glob('*.csv'))
    for path in files:
        with path.open(newline='',encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                key='.'.join(row['File Name'].split('.')[:-1]).lower().strip()
                aggregate[key].append(path.stem+':::'+row['Leaf #'])
    mismatch=sum(sorted(v)!=sorted(leaf.get(k,[])) for k,v in aggregate.items())
    extra=sum(k not in aggregate for k in leaf)
    rootmap=subprocess.run(['git','-C',str(work),'show','HEAD:leaf-map.json'],capture_output=True,check=True).stdout
    aliases={}
    for name in ('Apple___Black_rot','Tomato___Target_Spot'):
        aliases[name]=dict(collections.Counter(group_of_image(f'{name}/{p.name}',leaf)[1]
                            for p in (work/'raw/color'/name).iterdir() if p.is_file()))
    result={'filtered_csv_count':len(files),'filtered_csv_rows':sum(map(len,aggregate.values())),
            'filtered_map_keys':len(aggregate),'leaf_map_keys':len(leaf),'mismatched_keys':mismatch,
            'extra_leaf_map_keys':extra,'root_leaf_map_sha256':hashlib.sha256(rootmap).hexdigest(),
            'group_leaf_map_sha256':hashlib.sha256((work/'leaf_grouping/leaf-map.json').read_bytes()).hexdigest(),
            'root_map_matches_group_map':json.loads(rootmap)==leaf,'aliases_per_image':aliases,
            'upstream_code_executed':False,
            'notes':'Filtered CSVs parsed as data using the inspected author aggregation logic. Raw worksheets were inspected but are not additional verified group IDs.'}
    Path(output).write_text(json.dumps(result,indent=2)+'\n'); return result


if __name__=='__main__':
    print(json.dumps(audit_upstream('data/plant_disease/plantvillage','results/images/upstream_map_audit_r1.json'),indent=2))
