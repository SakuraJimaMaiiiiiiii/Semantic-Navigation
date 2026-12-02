from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

from exploration_wildos.search_visual import SearchVisualCandidates, VisualReview
from navigation.target import SemanticTargetRequest
from config.semantic_navigation_config import SemanticNavigationConfig


def provider(now):
    result = SearchVisualCandidates(clock=lambda: now[0])
    # Optical +Z is world +X; optical +X is world +Y.
    pose = np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    image = np.zeros((80,100,3),np.uint8)
    image[:,:,2] = 200
    result.publish(image,[NS(box=[50,20,90,60],class_name='car',confidence=.9)],
        camera_intrinsics=np.array([[100,0,50],[0,100,40],[0,0,1]],float),
        camera_pose_world=pose,timestamp=10.,masks=[np.ones((80,100))])
    return result


def explorer(now):
    e = NS(clock=lambda:now[0], deadline=30., config=SemanticNavigationConfig(),
        vehicle=Mock(get_position=Mock(return_value=np.array([0,0,-1.5]))),
        local_map=NS(execution_snapshot=object()), _hold_for_planning=Mock(),
        _align=Mock(), _frame=Mock(), _check_health=Mock(), _grid=Mock(),
        perception=Mock(semantic_snapshot=Mock(return_value=NS(timestamp=10.))))
    e.vehicle.wait.side_effect=lambda seconds:now.__setitem__(0,now[0]+seconds)
    return e


def test_image_ray_and_color_are_not_map_instance():
    snap=provider([0.]).snapshot()
    clue=snap['candidates'][0]
    assert np.isclose(clue['bearing_world'],np.arctan(.2))
    assert clue['color']=='red' and clue['color_confidence'] >= .6
    assert 'runtime_instance_id' not in clue and 'position_world' not in clue


def test_review_waits_for_new_semantic_frame_without_translation():
    now=[0.]; p=provider(now); e=explorer(now)
    e.perception.semantic_snapshot.side_effect=lambda: NS(timestamp=11. if now[0]>=1. else 10.)
    review=VisualReview(p,SemanticTargetRequest(class_name='vehicle',color='red'))
    with patch('navigation.route.execution_segment_free',autospec=True,return_value=True):
        assert review.review(e)
        assert not review.review(e)  # duplicate observation cannot repeat review
    assert e._align.call_count==1 and now[0]<2.
    assert review.events[0]['status']=='new_semantic_frame'
    e.vehicle.move_waypoint_guided.assert_not_called()


def test_frozen_frames_are_bounded_and_do_not_claim_localization():
    now=[0.]; e=explorer(now); e.deadline=2.
    review=VisualReview(provider(now),SemanticTargetRequest(class_name='vehicle'))
    with patch('navigation.route.execution_segment_free',autospec=True,return_value=True):
        assert not review.review(e)
    assert now[0]<=2.001
    assert review.events[0]['status']=='observation_timeout'
    e.vehicle.move_waypoint_guided.assert_not_called()


def test_stale_or_displaced_camera_bearing_is_ignored():
    now=[0.]; p=provider(now); e=explorer(now)
    e.vehicle.get_position.return_value=np.array([1.,0.,-1.5])
    assert not VisualReview(p,SemanticTargetRequest(class_name='vehicle')).review(e)
    e.vehicle.get_position.return_value=np.array([0.,0.,-1.5]);now[0]=6.
    assert not VisualReview(p,SemanticTargetRequest(class_name='vehicle')).review(e)
    e._align.assert_not_called()


def test_unsafe_rotation_does_not_turn():
    now=[0.]; e=explorer(now)
    review=VisualReview(provider(now),SemanticTargetRequest(class_name='vehicle'))
    with patch('navigation.route.execution_segment_free',autospec=True,return_value=False):
        assert not review.review(e)
    e._align.assert_not_called()


def test_requested_instance_cannot_be_resolved_from_image_box():
    now=[0.]; e=explorer(now)
    assert not VisualReview(provider(now),SemanticTargetRequest(instance_id='vehicle_01')).review(e)
    e._align.assert_not_called()


def test_capture_does_not_publish_failed_segmentation():
    now=[0.]; p=provider(now)
    worker=NS(segmenter=NS(segment=Mock(side_effect=RuntimeError('failed'))))
    p.attach(worker)
    import pytest
    with pytest.raises(RuntimeError):
        worker.segmenter.segment(np.zeros((1,1,3)),[])
    assert p.snapshot()['timestamp']==10.


def test_visual_candidate_can_promote_to_localized_in_same_task_step(tmp_path):
    from test_target_driven_search import setup_task, record
    now=[50.]
    task,e,nav=setup_task(tmp_path, (), True)
    task.visual_review=VisualReview(provider(now),task.request)
    e.local_map=NS(execution_snapshot=object())
    e._grid=Mock()
    e._align=Mock()
    e.perception.semantic_snapshot.side_effect=lambda: NS(timestamp=11. if now[0]>50. else 10.)
    e.clock=lambda:now[0]
    e.vehicle.wait.side_effect=lambda seconds:now.__setitem__(0,now[0]+seconds)
    empty=NS(records=(),timestamp=10.,object_inspection_candidates=())
    found=NS(records=(record(),),timestamp=11.,object_inspection_candidates=())
    found.records[0]['last_seen']=11.
    e._frame.side_effect=[empty,found,found]
    with patch('navigation.route.execution_segment_free',autospec=True,return_value=True):
        assert task.step(e)=='target_visually_confirmed'
    assert task.localized and task.confirmed
    assert task.report()['visual_reviews'][0]['status']=='new_semantic_frame'


def test_review_uses_real_execution_clearance_interface():
    from navigation.route import NavigationGrid
    now=[0.]; e=explorer(now)
    grid=NavigationGrid({(x,y) for x in range(-5,6) for y in range(-5,6)},
        set(), .5, (0.,0.), -1.5, e.config)
    e._grid.return_value=grid
    e.local_map.execution_snapshot=NS(resolution=.5,
        origin_ned=np.array([-5.,-5.,-4.]), states=np.zeros((20,20,12),dtype=np.int8))
    e.perception.semantic_snapshot.side_effect=lambda:NS(timestamp=11. if now[0]>=.5 else 10.)
    review=VisualReview(provider(now),SemanticTargetRequest(class_name='vehicle'))
    assert review.review(e)
    e._align.assert_called_once()


def test_real_clearance_rejects_new_obstacle_and_missing_snapshot():
    from navigation.route import NavigationGrid
    for missing in (False,True):
        now=[0.]; e=explorer(now)
        e._grid.return_value=NavigationGrid({(x,y) for x in range(-5,6) for y in range(-5,6)},
            set(), .5, (0.,0.), -1.5, e.config)
        e.local_map.execution_snapshot=None if missing else NS(resolution=.5,
            origin_ned=np.array([-5.,-5.,-4.]), states=np.ones((20,20,12),dtype=np.int8))
        review=VisualReview(provider(now),SemanticTargetRequest(class_name='vehicle'))
        assert not review.review(e)
        e._align.assert_not_called()
        assert review.events[0]['status']=='rotation_clearance_unavailable'
