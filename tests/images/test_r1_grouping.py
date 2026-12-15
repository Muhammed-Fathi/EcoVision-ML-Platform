from src.images.dataset import group_of_image, GROUP_SOURCE_DERIVED
from src.images.audit_r1 import boundary, dhash_candidate_pairs


def test_leaf_day_sequences_are_conservatively_grouped_not_verified():
    cls='Tomato___Late_blight/'
    a=group_of_image(cls+'uuid___GHLB_PS Leaf 26.1 Day 16.jpg', {})
    b=group_of_image(cls+'uuid___GHLB_PS Leaf 26 Day 9.jpg', {})
    assert a == b and a[1] == GROUP_SOURCE_DERIVED
    assert group_of_image(cls+'uuid___GHLB Leaf 26 Day 9.jpg', {}) != a
    assert group_of_image(cls+'uuid___GHLB_PS Leaf 27 Day 9.jpg', {}) != a
    assert group_of_image(cls+'uuid___GHLB_PS Leaf 26 Day 9.jpeg', {}) == a
    assert group_of_image('Tomato___healthy/uuid___GHLB_PS Leaf 26 Day 9.jpg', {}) != a


def test_hamming_index_is_exhaustive_including_cross_blocks_and_class_scoped():
    values=[0, 3, (1<<22)|(1<<43), 7, 0]
    got=dhash_candidate_pairs(values,['a','a','a','a','b'])
    expected=[(i,j) for i in range(5) for j in range(i+1,5)
              if ('a' if i<4 else 'b')==('a' if j<4 else 'b') and (values[i]^values[j]).bit_count()<=2]
    assert got == expected
    assert boundary({'split':'train','cv_fold':0},{'split':'train','cv_fold':1})=='cv_fold'


def test_unresolved_leaf_number_sequences_are_reported_without_proving_identity():
    from src.images.sequence_audit_r1 import audit_sequences
    rows=[{'relative_path':'Tomato___healthy/a___GH_HL Leaf 466.JPG','class_name':'Tomato___healthy','group_source':'derived_filename_key','split':'train','cv_fold':0},
          {'relative_path':'Tomato___healthy/b___GH_HL Leaf 466.1.JPG','class_name':'Tomato___healthy','group_source':'derived_filename_key','split':'test','cv_fold':-1}]
    result=audit_sequences(rows)
    assert result['matched_images']==2 and result['crossings']['test_vs_other']==1
    assert 'not verified' in result['scope']
