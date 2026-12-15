"""CP03 model selection and feature-backed inference without external data."""
import json
import numpy as np
import pytest
from PIL import Image
from sklearn.dummy import DummyClassifier
import joblib

from src.images.features import build_input_schema, extract_features
from src.images.inference import predict
from src.images.training import select_winner, fresh_process_parity, per_class_metrics


def fixture_model(tmp_path):
    image = np.random.default_rng(42).integers(0, 256, (80, 96, 3), dtype=np.uint8)
    path = tmp_path / 'leaf.png'
    Image.fromarray(image).save(path)
    vector = extract_features(path)
    model = DummyClassifier(strategy='prior').fit(np.stack([vector, vector]), ['a', 'b'])
    artifact = tmp_path / 'model.joblib'; joblib.dump(model, artifact)
    metadata = {'project':'images', 'task_type':'image_classification', 'model_name':'test', 'target':'disease',
                'input_schema':build_input_schema(), 'output_schema':{}, 'class_names':['a','b'],
                'class_label_map':{'a':'Apple healthy','b':'Apple disease'},
                'class_details': {'a':{'class_id':0,'plant':'Apple','disease':'healthy','is_healthy':True},
                                  'b':{'class_id':1,'plant':'Apple','disease':'disease','is_healthy':False}}}
    meta = tmp_path / 'metadata.json'; meta.write_text(json.dumps(metadata))
    return path, artifact, meta, metadata


def test_hog_inference_and_process_parity(tmp_path):
    path, artifact, meta, _ = fixture_model(tmp_path)
    result = predict(path, model_path=artifact, metadata_path=meta)
    assert result['predictions'][0] == {'label':'Apple healthy','confidence':0.5,'class_id':0,
        'class_name':'a','plant':'Apple','disease':'healthy','is_healthy':True}
    assert predict(path.read_bytes(), model_path=artifact, metadata_path=meta) == result
    assert fresh_process_parity([path], model_path=artifact, metadata_path=meta)['full_match']


def test_hog_bad_metadata_and_image_limits(tmp_path):
    path, artifact, meta, metadata = fixture_model(tmp_path)
    metadata['input_schema']['feature_dimension'] += 1
    meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='dimension'):
        predict(path, model_path=artifact, metadata_path=meta)
    metadata['input_schema'] = build_input_schema()
    metadata['input_schema']['limits']['max_image_pixels'] = 20
    meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='too large'):
        predict(path, model_path=artifact, metadata_path=meta)


def test_selection_ties_and_per_class():
    assert select_winner({'z':{'macro_f1':.8,'accuracy':.9}, 'a':{'macro_f1':.8,'accuracy':.9}})['selected_family'] == 'a'
    assert select_winner({'z':{'macro_f1':.8,'accuracy':.9}, 'a':{'macro_f1':.7,'accuracy':1}})['selected_family'] == 'z'
    assert per_class_metrics(['a','b'],['a','a'],['a','b'])[1]['recall'] == 0


def test_hog_all_documented_input_forms_and_corrupt_bytes(tmp_path):
    path, artifact, meta, _ = fixture_model(tmp_path)
    expected = predict(path, model_path=artifact, metadata_path=meta)
    with Image.open(path) as image:
        assert predict(image, model_path=artifact, metadata_path=meta) == expected
        assert predict(np.asarray(image), model_path=artifact, metadata_path=meta) == expected
    with pytest.raises(ValueError, match='decode'):
        predict(b'not an image', model_path=artifact, metadata_path=meta)


def test_r1_test_evaluation_requires_frozen_selection(tmp_path):
    from src.images.review_workflow import evaluate_test_finalists
    records=[{'split':'test','group_source':'verified_leaf_map'}]
    with pytest.raises(FileNotFoundError):
        evaluate_test_finalists(np.zeros((1,1)), np.array(['a']), records, ['a'],
                                {'selected_family':'knn'}, {}, {}, tmp_path, tmp_path)
    (tmp_path/'model_selection.json').write_text(json.dumps({'selected_family':'linear_svc'}))
    with pytest.raises(ValueError, match='Persisted selection'):
        evaluate_test_finalists(np.zeros((1,1)), np.array(['a']), records, ['a'],
                                {'selected_family':'knn'}, {}, {}, tmp_path, tmp_path)


@pytest.mark.parametrize('image', [np.full((8,8,3), np.nan), np.full((8,8,3), 256),
                                  np.full((8,8,3), -1), np.zeros((8,8,2)),
                                  np.full((8,8), 'x')])
def test_hog_rejects_invalid_numpy_pixels(tmp_path, image):
    _, artifact, meta, _ = fixture_model(tmp_path)
    with pytest.raises(ValueError, match='numpy image array'):
        predict(image, model_path=artifact, metadata_path=meta)
