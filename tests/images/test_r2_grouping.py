"""R2 sequence rules and closure: synthetic fixtures are not production data."""
import pytest
from src.images.dataset import (explicit_sequence_key, group_closure, group_of_image,
    GROUP_SOURCE_VERIFIED, GROUP_SOURCE_INFERRED, GROUP_SOURCE_DERIVED)

@pytest.mark.parametrize('cls,series',[('Tomato___healthy','GH_HL'),('Tomato___Late_blight','GHLB2'),('Tomato___Late_blight','GHLB2ES')])
def test_leaf_variants_group_within_series(cls,series):
    a=f'{cls}/a___{series} Leaf 121.JPG'; b=f'{cls}/b___{series} Leaf 121.4.JPG'
    assert explicit_sequence_key(a)==explicit_sequence_key(b)
    assert group_of_image(a,{})[0]==group_of_image(b,{})[0]
    assert explicit_sequence_key(f'{cls}/c___{series} Leaf 122.JPG') != explicit_sequence_key(a)


def test_day_class_and_series_isolation():
    a='Tomato___Late_blight/a___GHLB_PS Leaf 26.1 Day 16.jpg'
    assert explicit_sequence_key(a)==explicit_sequence_key('Tomato___Late_blight/b___GHLB_PS Leaf 26 Day 9.jpg')
    assert explicit_sequence_key(a)!=explicit_sequence_key('Tomato___Late_blight/b___GHLB Leaf 26 Day 9.jpg')
    assert explicit_sequence_key('Tomato___healthy/a___GHLB2 Leaf 121.jpg') is None
    assert explicit_sequence_key('Tomato___Late_blight/a___GH_HL Leaf 121.jpg') is None
    assert explicit_sequence_key('Tomato___healthy/a___GH_HL Leaf 121.1.jpeg') is not None


def test_author_group_sequence_transitive_closure_and_evidence():
    cls='Tomato___healthy'; a=f'{cls}/a___GH_HL Leaf 466.JPG'; b=f'{cls}/b___GH_HL Leaf 466.1.JPG'; c=f'{cls}/c___author key.JPG'
    leafmap={'gh_hl leaf 466':['Tomato___healthy:::leafA'], 'author key':['Tomato___healthy:::leafA']}
    groups,sources,_,links=group_closure([c,b,a],leafmap)
    assert groups[a]==groups[b]==groups[c]
    assert sources[a]==sources[c]==GROUP_SOURCE_VERIFIED
    assert sources[b]==GROUP_SOURCE_INFERRED
    assert links[GROUP_SOURCE_VERIFIED]==1 and links[GROUP_SOURCE_DERIVED]==1
    assert group_closure([a,b,c],leafmap)[0]==groups


def test_previously_crossing_r1_sequence_examples_now_one_group():
    import json
    from pathlib import Path
    p=Path('results/images/additional_leaf_sequence_audit_r1.json')
    for group in json.loads(p.read_text())['examples']:
        paths=[row['path'] for row in group['records']]
        groups,_,_,_=group_closure(paths,{})
        assert len({groups[path] for path in paths})==1


def test_doubled_jpg_suffix_normalized_for_explicit_sequence():
    cls='Tomato___healthy/'
    assert explicit_sequence_key(cls+'a___GH_HL Leaf 380.1JPG.JPG') == explicit_sequence_key(cls+'b___GH_HL Leaf 380.JPG')
