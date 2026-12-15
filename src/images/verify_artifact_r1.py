"""Independently smoke-test the selected artifact and record measured memory."""
from pathlib import Path
import json, tempfile, time
import numpy as np
from PIL import Image
from .inference import predict
from .training import fresh_process_parity, release_memory, memory_snapshot


def verify(root=Path('.')):
    root=Path(root).resolve(); out=root/'results/images'; color=root/'data/plant_disease/plantvillage/raw/color'
    selection=json.loads((out/'model_selection.json').read_text()); winner=selection['selected_family']
    cases=json.loads((out/'error_analysis.json').read_text())['per_model'][winner]
    chosen=cases['correct'][:1]+cases['incorrect'][:1]
    if len(chosen)!=2: raise ValueError('Expected both a correct and an incorrect demo example')
    paths=[color/c['relative_path'] for c in chosen]
    started=time.perf_counter(); path_result=predict(paths[0]); latency=time.perf_counter()-started
    release_memory()
    byte_result=predict(paths[0].read_bytes()); release_memory()
    with Image.open(paths[0]) as im:
        pil_result=predict(im); release_memory()
        array_result=predict(np.asarray(im)); release_memory()
    assert path_result==byte_result==pil_result==array_result
    try: predict(b'corrupt image data')
    except ValueError: corrupt_rejected=True
    else: raise AssertionError('Corrupt bytes were accepted')
    metadata=json.loads((root/'models/images/metadata.json').read_text())
    metadata['input_schema']['limits']['max_image_pixels']=20
    with tempfile.TemporaryDirectory() as d:
        meta=Path(d)/'metadata.json'; meta.write_text(json.dumps(metadata))
        try: predict(paths[0],metadata_path=meta)
        except ValueError as exc:
            if 'too large' not in str(exc): raise
        else: raise AssertionError('Oversized image was accepted')
    parity=fresh_process_parity(paths,repo_root=root)
    if not parity['full_match']: raise AssertionError('Fresh-process prediction mismatch')
    for case,prediction in zip(chosen,parity['in_process_predictions']):
        if case['predicted']!=prediction['class_name']: raise AssertionError('Artifact differs from frozen test prediction')
        case['prediction']=prediction
    result={'examples':chosen,'fresh_process_parity':parity,'forms_equal':True,
        'corrupt_rejected':corrupt_rejected,'pixel_limit_rejected':True,'first_path_prediction_seconds':latency,
        'process_memory':memory_snapshot(),
        'memory_note':'Portable current RSS snapshot; this is not a peak measurement.'}
    (out/'demo_examples.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
