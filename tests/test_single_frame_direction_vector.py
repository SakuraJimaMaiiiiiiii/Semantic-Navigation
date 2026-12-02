"""A target sighting supplies a direction without ORB or a 3-D target point."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np

from test_directional_pheromones import snapshot
from test_target_driven_search import setup_task
from exploration_wildos.search_visual import SearchVisualCandidates, direction_snapshots
from exploration_wildos.task_scoring import ObservationScorer
from navigation.target import SemanticTargetRequest


def fused(stamp=10.,completed=50.):
    packet=snapshot(stamp=stamp,completed=completed,certainty=.9)
    packet['candidates'][0].update(appearance=None,pixel_color='gray',pixel_share=.6,
        color_evidence={'basis':'semantic_pixel_temporal_fusion','color':'red','frames':3,'confidence':.9})
    return packet


def test_fused_target_frame_guides_search_without_orb_or_localization(tmp_path):
    task,e,nav=setup_task(tmp_path)
    task.request=SemanticTargetRequest(class_name='vehicle',color='red')
    task.session.visual_candidates=NS(recent_snapshots=lambda:[fused()])
    assert task.step(e) is None
    clue=next(iter(task.scorer.bearings.values()))
    assert clue['evidence_basis']=='semantic_pixel_temporal_fusion'
    np.testing.assert_allclose(clue['direction_unit_ned'],[1.,0.,0.])
    assert task.scorer.score(1.,[5.,0.,-1.5],50.)['score']>1.
    assert task.discovered and task.state=='candidate' and not task.localized
    assert not task.scorer.appearances and not task.scorer.clues
    nav.run.assert_not_called()


def test_empty_raw_packet_cannot_block_fused_detection_at_same_timestamp():
    raw=dict(timestamp=10.,completed_at=50.,candidates=[])
    visual=NS(directional_store=NS(recent_snapshots=lambda:[raw]),recent_snapshots=lambda:[fused()])
    packets=direction_snapshots(visual)
    assert len(packets)==1 and len(packets[0]['candidates'])==1
    scorer=ObservationScorer()
    assert scorer.observe_bearings(packets[0],SemanticTargetRequest(class_name='vehicle',color='red'),50.)


def test_raw_and_fused_same_frame_do_not_double_count_reinforcement(tmp_path):
    task,e,nav=setup_task(tmp_path)
    task.request=SemanticTargetRequest(class_name='vehicle',color='red')
    raw=snapshot(completed=50.)
    task.session.visual_candidates=NS(directional_store=NS(recent_snapshots=lambda:[raw]),
                                      recent_snapshots=lambda:[fused()])
    task.step(e)
    first=deepcopy(task.scorer.bearings)
    assert len(first)==1
    assert next(iter(first.values()))['supporting_frames']==1
    task.step(e)
    assert task.scorer.bearings==first


def test_combined_history_is_chronological_and_keeps_original_expiry():
    old=snapshot(stamp=10.,completed=0.)
    recent=fused(stamp=11.,completed=1.)
    visual=NS(directional_store=NS(recent_snapshots=lambda:[old]),
              recent_snapshots=lambda:[recent,dict(old,completed_at=30.)])
    packets=direction_snapshots(visual)
    assert [p['timestamp'] for p in packets]==[10.,11.]
    assert packets[0]['completed_at']==0.
    scorer=ObservationScorer(ttl=5.)
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    assert not scorer.observe_bearings(packets[0],request,6.,30.)
    # The expired packet must never yield a lasting bonus even when history was retained.
    assert scorer.score(1.,[5.,0.,-1.5],6.)['score']==1.


def test_image_ray_uses_camera_pose_and_keeps_planar_direction_distinct_from_target_position():
    store=SearchVisualCandidates(clock=lambda:0.)
    picture=np.zeros((60,80,3),np.uint8);picture[:,:,2]=200
    pose=np.array([[-1,0,0,3],[0,0,1,4],[0,1,0,-1.5],[0,0,0,1]],float)
    store.publish(picture,[NS(box=[30,20,50,40],class_name='car',confidence=.95)],
        masks=[np.ones((60,80))],timestamp=10.,camera_pose_world=pose,
        camera_intrinsics=np.array([[100,0,40],[0,100,30],[0,0,1]]))
    clue=store.snapshot()['candidates'][0]
    np.testing.assert_allclose(clue['ray_unit_ned'],[0.,1.,0.])
    np.testing.assert_allclose(clue['direction_unit_ned'],[0.,1.,0.])
    assert clue['camera_position']==[3.,4.,-1.5]
    assert 'position_world' not in clue


def test_wrong_color_or_zero_bonus_still_cannot_force_target_direction():
    scorer=ObservationScorer(weight=0.)
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    scorer.observe_bearings(fused(completed=0.),request,0.)
    assert scorer.score(1.,[5.,0.,-1.5],0.)['score']==1.
    wrong=fused(completed=0.)
    wrong['candidates'][0]['color']='blue'
    assert not ObservationScorer().observe_bearings(wrong,request,0.)
