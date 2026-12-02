"""Query-only flow, delayed detection alignment and detection scheduling."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

from test_search_perception import setup as detector_setup
from exploration_wildos.search_tracking import TargetTracking
from navigation.target import SemanticTargetRequest


def scene(dx=0, textured=True):
    picture=np.full((160,260,3),30,np.uint8)
    rng=np.random.default_rng(3)
    car=rng.integers(0,255,(50,60,3),dtype=np.uint8) if textured else np.full((50,60,3),[0,0,180],np.uint8)
    picture[40:90,60+dx:120+dx]=car
    return picture


def observation(stamp, dx=0, textured=True):
    image=scene(dx,textured)
    return NS(sensor_frame=NS(timestamp=stamp,rgb=image,
        camera_intrinsics=np.array([[120.,0,130],[0,120,80],[0,0,1]])),camera_pose_world=np.eye(4))


def detection(stamp, dx=0, *, color='red', mapped='vehicle_05'):
    mask=np.zeros((40,72),np.uint8)
    source=np.zeros((160,260),np.uint8);source[40:90,60+dx:120+dx]=1
    mask=cv2.resize(source,(72,40),interpolation=cv2.INTER_NEAREST)
    return dict(timestamp=stamp,completed_at=stamp,evidence_kind='detection',image_size=[260,160],
        camera_intrinsics=[[120.,0,130],[0,120,80],[0,0,1]],camera_pose_world=np.eye(4).tolist(),
        candidates=[dict(class_name='car',color=color,color_confidence=.9,confidence=.9,
            box=[60+dx,40,120+dx,90],mask_grid=mask.tolist(),mapped_identity=mapped)])


def tracker():
    return TargetTracking(SemanticTargetRequest(class_name='vehicle',color='red'),clock=lambda:1.)


def seed(t, stamp=1., dx=0, packet=None, textured=True):
    t.submit_detection(scene(dx,textured),packet or detection(stamp,dx),t.request)
    t.process_observation(observation(stamp,dx,textured))


def test_only_requested_objects_get_tracks_and_prediction_is_not_a_detection():
    t=tracker();p=detection(1.)
    p['candidates'] += [dict(p['candidates'][0],color='blue',mapped_identity='vehicle_06'),
                        dict(p['candidates'][0],class_name='column',mapped_identity='column_01')]
    seed(t,packet=p)
    assert len(t.tracks)==1
    before=t.snapshot()['tracks'][0]
    t.process_observation(observation(1.1,2))
    after=t.snapshot()['tracks'][0]
    assert after['id']==before['id'] and after['state']=='TRACKED'
    assert abs(after['box'][0]-62)<.5
    assert after['real_timestamp']==1. and after['timestamp']==1.1
    assert t.snapshot()['evidence_kind']=='prediction'


def test_delayed_detection_replays_at_original_timestamp_without_id_or_position_jump():
    t=tracker();seed(t)
    identity=next(iter(t.tracks))
    for i in range(1,9):t.process_observation(observation(1+i*.1,2*i))
    t.submit_detection(scene(4),detection(1.2,4),t.request)
    t.process_observation(observation(1.9,18))
    result=t.snapshot()['tracks'][0]
    assert result['id']==identity and result['real_timestamp']==1.2
    assert abs(result['box'][0]-78)<1.
    assert result['timestamp']==1.9


def test_detection_with_missing_history_never_seeds_box_on_new_image():
    t=tracker()
    t.process_observation(observation(10.))
    t.submit_detection(scene(),detection(1.),t.request)
    t.process_observation(observation(10.1))
    assert not t.tracks and t.should_detect()


def test_query_change_discards_inflight_old_detection_and_other_colors():
    t=tracker();old=t.request;seed(t)
    t.reset(SemanticTargetRequest(class_name='vehicle',color='blue'))
    t.submit_detection(scene(),detection(1.1),old)
    t.process_observation(observation(1.1))
    assert not t.tracks
    t.submit_detection(scene(),detection(1.2,color='red'),t.request)
    t.process_observation(observation(1.2))
    assert not t.tracks
    t.submit_detection(scene(),detection(1.3,color='blue'),t.request)
    t.process_observation(observation(1.3))
    assert len(t.tracks)==1 and t.snapshot()['query'][1]=='blue'


def test_occlusion_then_lost_requests_redetection_and_real_reacquisition_keeps_id():
    t=tracker();seed(t)
    identity=next(iter(t.tracks))
    blank=observation(1.1);blank.sensor_frame.rgb[:]=0
    t.process_observation(blank)
    assert t.snapshot()['tracks'][0]['state']=='OCCLUDED'
    assert t.should_detect()
    t.process_observation(observation(3.2,textured=False))
    assert t.snapshot()['tracks'][0]['state']=='LOST'
    t.submit_detection(scene(),detection(3.3),t.request)
    t.process_observation(observation(3.3))
    assert list(t.tracks)==[identity] and t.tracks[identity]['state']=='TRACKED'


def test_pinning_and_continue_remove_other_instances_and_skipped_target():
    t=tracker();seed(t)
    t.pin(dict(runtime_instance_id='vehicle_05'))
    assert len(t.tracks)==1
    t.exclude({'vehicle_05'})
    t.submit_detection(scene(),detection(1.1),t.request)
    t.process_observation(observation(1.1))
    assert not t.tracks


def test_instance_only_query_does_not_track_unidentified_or_other_instances():
    t=TargetTracking(SemanticTargetRequest(instance_id='vehicle_05'))
    seed(t,packet=detection(1.,mapped=None))
    assert not t.tracks
    seed(t,1.1,packet=detection(1.1,mapped='vehicle_06'))
    assert not t.tracks


def test_detector_healthy_tracking_skips_only_target_query_and_preserves_background_mapping():
    wrapper,inner,image=detector_setup()
    wrapper.target_tracking=NS(should_detect=Mock(return_value=False),queried=Mock())
    result=wrapper.detect(image)
    assert len(inner.calls)==1
    assert [d.class_name for d in result]==['column','car']
    assert len(wrapper.masks)==2
    assert wrapper.visual_detections[0].class_name=='car'
    wrapper.target_tracking.queried.assert_not_called()
    wrapper.target_tracking.should_detect.return_value=True
    wrapper.detect(image)
    assert len(inner.calls)==3
    wrapper.target_tracking.queried.assert_called_once()


def test_healthy_flow_has_periodic_text_refresh_and_prediction_cannot_refresh_it():
    now=[1.]
    t=TargetTracking(SemanticTargetRequest(class_name='vehicle',color='red'),clock=lambda:now[0])
    seed(t);t.queried()
    assert not t.should_detect()
    t.process_observation(observation(1.1,2))
    now[0]=4.1
    assert t.should_detect()
    p=detection(1.2);p['evidence_kind']='prediction'
    t.submit_detection(scene(),p,t.request)
    assert t.pending.empty()


def test_tracker_worker_is_latest_queue_only_and_stops_without_vehicle_calls():
    source=NS(get_observation=Mock(side_effect=TimeoutError))
    t=TargetTracking(SemanticTargetRequest(class_name='vehicle',color='red'),source)
    t.start();thread=t.thread;t.start()
    assert t.thread is thread
    t.close()
    assert not thread.is_alive()


def test_overlapping_same_color_hypotheses_pause_instead_of_picking_first():
    t=tracker();seed(t)
    p=detection(1.1)
    p['candidates'].append(dict(p['candidates'][0],mapped_identity='vehicle_06'))
    t.submit_detection(scene(),p,t.request)
    t.process_observation(observation(1.1))
    assert len(t.tracks)==1
    assert t.snapshot()['tracks'][0]['state']=='OCCLUDED'
    assert t.should_detect()


def test_command_change_during_inference_cannot_restore_old_tracking_query():
    wrapper,inner,image=detector_setup()
    t=TargetTracking(wrapper.request)
    wrapper.target_tracking=t
    detect=inner.detect
    switched=[False]
    def change_during_background(image):
        if not switched[0]:
            switched[0]=True
            new=SemanticTargetRequest(class_name='vehicle',color='blue')
            t.reset(new)
            wrapper.pending_request=new
        return detect(image)
    inner.detect=change_during_background
    wrapper.detect(image)
    assert t.snapshot()['query'][1]=='blue'
    assert t.snapshot()['last_target_query_completed_at'] is None
    t.submit_detection(image,detection(1.),wrapper.request)
    assert t.pending.empty()


def test_tracked_boxes_follow_scale_change_without_creating_another_identity():
    t=tracker();seed(t)
    identity=next(iter(t.tracks))
    obs=observation(1.1)
    transform=cv2.getRotationMatrix2D((90,65),0.,1.06)
    obs.sensor_frame.rgb=cv2.warpAffine(scene(),transform,(260,160))
    t.process_observation(obs)
    tracked=t.snapshot()['tracks'][0]
    assert tracked['id']==identity and tracked['state']=='TRACKED'
    assert tracked['box'][2]-tracked['box'][0]>62.


def test_duplicate_real_detection_cannot_reseed_or_refresh_track():
    t=tracker();seed(t)
    t.process_observation(observation(1.1,2))
    t.submit_detection(scene(),detection(1.),t.request)
    t.process_observation(observation(1.2,4))
    assert len(t.tracks)==1
    assert t.snapshot()['tracks'][0]['real_timestamp']==1.


def test_instance_only_detector_does_not_require_an_implicit_class_input():
    wrapper,inner,image=detector_setup()
    wrapper.pending_request=SemanticTargetRequest(instance_id='vehicle_05')
    assert wrapper.detect(image)
    assert all('vehicle_05' not in prompt for group in inner.calls for prompt in group)


def test_skipped_instance_cannot_return_as_merged_alias_or_unlocalized_box():
    t=tracker();seed(t);t.exclude({'vehicle_05'})
    p=detection(1.1,mapped='vehicle_06')
    p['candidates'][0]['mapped_aliases']=['vehicle_05','vehicle_06']
    t.submit_detection(scene(),p,t.request);t.process_observation(observation(1.1))
    assert not t.tracks
    p=detection(1.2,mapped=None)
    t.submit_detection(scene(),p,t.request);t.process_observation(observation(1.2))
    assert not t.tracks


def test_canonical_merge_keeps_track_id_when_alias_and_image_association_agree():
    t=tracker();seed(t);identity=next(iter(t.tracks))
    p=detection(1.1,mapped='vehicle_06')
    p['candidates'][0]['mapped_aliases']=['vehicle_05','vehicle_06']
    t.submit_detection(scene(),p,t.request);t.process_observation(observation(1.1))
    assert list(t.tracks)==[identity]
    assert t.tracks[identity]['mapped_identity']=='vehicle_06'
