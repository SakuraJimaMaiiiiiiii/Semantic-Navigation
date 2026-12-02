from unittest.mock import patch
import numpy as np
import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
from navigation.search_diagnostics import SearchFlightGuard
from navigation.mission import _FlightGuard
from exploration_wildos.search_image_identity import ImageIdentityStore
from test_search_image_identity import capture,image


def test_revision_churn_keeps_report_event_but_does_not_capture_failure_snapshot():
    guard=object.__new__(SearchFlightGuard)
    with patch.object(_FlightGuard,'capture_failure') as capture_failure:
        guard.capture_failure('map_revision_changed',{'reason':'map_revision_changed'})
        capture_failure.assert_not_called()
        guard.capture_failure('occupied_body_volume',{'reason':'obstacle'})
        guard.capture_failure('map_revision_changed',terminal=True)
        assert capture_failure.call_count==2
    assert SearchFlightGuard.notify_execution is _FlightGuard.notify_execution


def test_zero_match_is_not_misreported_as_missing_image():
    store=ImageIdentityStore()
    record=capture(store,10.,image(1))
    reference=store.reference(record,10.)
    capture(store,11.,image(9))
    result=store.match(record,11.,reference)
    assert not result['passed']
    assert result['reason'] in {'image_features_mismatch','image_geometry_mismatch'}
    assert result['reference_frames']==1 and result['observation_frames']==1
    assert result['independent_comparisons']==1
    assert result['reference_feature_counts'][0]>=12
    assert result['observation_feature_counts'][0]>=12


def test_textureless_new_image_has_explicit_reason():
    store=ImageIdentityStore()
    record=capture(store,10.,image())
    reference=store.reference(record,10.)
    capture(store,11.,np.zeros((240,320,3),np.uint8))
    result=store.match(record,11.,reference)
    assert result['reason']=='insufficient_image_features'
    assert result['observation_feature_counts']==[0]
    assert not result['passed']


def test_absent_and_repeated_frames_are_distinct_from_feature_mismatch():
    store=ImageIdentityStore()
    record=capture(store,10.,image())
    reference=store.reference(record,10.)
    assert store.match(record,11.,reference)['reason']=='image_observation_missing'
    assert store.match(record,10.,[])['reason']=='image_reference_missing'
    assert store.match(record,10.,reference)['reason']=='no_independent_image_frame'
