from types import SimpleNamespace as NS
from unittest.mock import Mock
import cv2
import numpy as np
from exploration_wildos.search_image_identity import extract_features, compare_features, ImageIdentityStore


def image(seed=1):
    rng=np.random.default_rng(seed)
    gray=rng.integers(25,180,(240,320),dtype=np.uint8)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)


def test_local_image_features_match_transformed_view():
    source=image()
    transform=cv2.getRotationMatrix2D((160,120),4.,.95)
    view=cv2.warpAffine(source,transform,(320,240))
    mask=np.ones((240,320),np.uint8)
    result=compare_features(extract_features(source,mask),extract_features(view,mask))
    assert result['passed'] and result['inliers']>=10


def test_same_color_unrelated_texture_does_not_confirm():
    mask=np.ones((240,320),np.uint8)
    assert not compare_features(extract_features(image(1),mask),extract_features(image(9),mask))['passed']
    assert extract_features(np.zeros((240,320,3),np.uint8),mask) is None
    assert not compare_features(None,None)['passed']


def capture(store,stamp,picture,identity=1):
    record={'runtime_instance_id':f'vehicle_{identity:02d}'}
    mapper=NS(last_observation_batch=(['car'],[.9],[None],stamp,[identity]),
        navigation_records=lambda:[record])
    height,width=picture.shape[:2]
    store.capture(picture,[NS(class_name='car',box=[0,0,width,height])],
                  [np.ones(picture.shape[:2])],mapper,stamp)
    return record


def test_frozen_reference_requires_independent_new_image_frame():
    store=ImageIdentityStore()
    record=capture(store,10.,image())
    reference=store.reference(record,10.)
    assert not store.match(record,10.,reference)['passed']
    capture(store,11.,image())
    assert store.match(record,11.,reference)['passed']
    capture(store,12.,image(9))
    assert not store.match(record,12.,reference)['passed']
    assert not store.match(record,13.,reference)['passed']
    assert [r['timestamp'] for r in reference]==[10.]


def test_image_match_is_required_even_with_correct_id_and_geometry():
    from test_saved_visual_verification import setup
    from navigation.search_visual_verification import verify_saved_target
    nav,record,goal,now=setup(period=1.)
    nav.image_identity_required=True
    nav._appearance_match=Mock(return_value=False)
    assert verify_saved_target(nav,record,goal) is None
    nav._appearance_match.assert_called()
    nav,record,goal,now=setup(period=1.)
    nav.image_identity_required=True
    nav._appearance_match=Mock(return_value=True)
    assert verify_saved_target(nav,record,goal) is not None
    assert nav._appearance_match.call_count==3


def test_duplicate_vehicle_appearance_remains_ambiguous():
    store=ImageIdentityStore()
    record=capture(store,10.,image())
    ref=store.reference(record,10.)
    # Keep both existing canonical IDs in the published set.
    mapper=NS(last_observation_batch=(['car','car'],[.9,.9],[None,None],11.,[1,2]),
        navigation_records=lambda:[record,{'runtime_instance_id':'vehicle_02'}])
    store.capture(image(),[NS(class_name='car',box=[0,0,320,240]),NS(class_name='car',box=[0,0,320,240])],
                  [np.ones((240,320)),np.ones((240,320))],mapper,11.)
    result=store.match(record,11.,ref)
    assert not result['passed'] and result['reason']=='ambiguous_vehicle_appearance'
