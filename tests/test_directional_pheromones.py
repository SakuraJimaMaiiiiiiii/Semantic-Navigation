from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from navigation.target import SemanticTargetRequest
from exploration_wildos.task_scoring import ObservationScorer


def snapshot(stamp=10.,completed=0.,color='red',certainty=.9):
    return dict(timestamp=stamp,completed_at=completed,candidates=[dict(
        class_name='car',color=color,color_confidence=certainty,confidence=.95,
        camera_position=[0,0,-1.5],bearing_world=0.)])


def test_single_frame_boosts_forward_not_backward_or_sideways():
    scorer=ObservationScorer()
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    assert scorer.observe_bearings(snapshot(),request,0.)
    ahead=scorer.score(2.,[5,0,-1.5],0.)
    assert ahead['score']>2. and ahead['score']<=3.
    assert ahead['scoring_reason']=='target_direction_pheromone'
    assert scorer.score(2.,[-5,0,-1.5],0.)['score']==2.
    assert scorer.score(2.,[0,5,-1.5],0.)['score']==2.
    assert not scorer.clues  # no 3D instance required or invented


def test_repeated_frame_does_not_reinforce_and_pheromone_evaporates():
    scorer=ObservationScorer(ttl=10.)
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    scorer.observe_bearings(snapshot(),request,0.)
    first=scorer.score(1.,[5,0,-1.5],0.)['score']
    assert not scorer.observe_bearings(snapshot(),request,4.)
    assert scorer.score(1.,[5,0,-1.5],4.)['score']<first
    assert scorer.score(1.,[5,0,-1.5],10.)['score']==1.


def test_fresh_frames_reinforce_with_cap_wrong_color_and_ambiguous_evidence_do_not():
    scorer=ObservationScorer()
    request=SemanticTargetRequest(class_name='vehicle',color='blue')
    assert not scorer.observe_bearings(snapshot(),request,0.)
    assert not scorer.observe_bearings(snapshot(11.,color='blue',certainty=.5),request,0.)
    for index in range(12,24):
        scorer.observe_bearings(snapshot(float(index),color='blue'),request,0.)
    score=scorer.score(1.,[1,0,-1.5],0.)
    assert 1.<score['score']<=1.5
    assert len(scorer.bearings)==1


def test_failed_clue_cools_down_and_needs_new_frame():
    scorer=ObservationScorer(ttl=10.,cooldown=5.)
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    scorer.observe_bearings(snapshot(),request,0.)
    scorer.reject({'runtime_instance_id':'vehicle_01'},10.,0.)
    assert not scorer.bearings
    assert not scorer.observe_bearings(snapshot(11.,completed=1.),request,1.)
    assert not scorer.observe_bearings(snapshot(11.,completed=1.),request,6.)
    assert scorer.observe_bearings(snapshot(12.,completed=6.),request,6.)


def test_candidate_set_and_route_safety_unchanged():
    from test_search_entry_isolation import prepared
    m,g,current,choices=prepared()
    keys={key for key,_ in choices}
    baseline={key:value['score'] for key,value in m.scores.items()}
    scorer=ObservationScorer()
    scorer.observe_bearings(snapshot(),SemanticTargetRequest(class_name='vehicle',color='red'),0.)
    m.task_scorer=scorer;m.task_clock=lambda:0.
    choices,_,_=m.update(g,current,current,0.,set())
    assert {key for key,_ in choices}<=keys
    assert set(m.candidates)==keys
    for key,_ in choices:
        assert baseline[key]<=m.scores[key]['score']<=1.5*baseline[key]
        assert all(g.segment_free(a,b) for a,b in zip(m.paths[key],m.paths[key][1:]))


def test_one_frame_can_deposit_before_multiframe_color_confirmation():
    from test_search_perception import setup
    from exploration_wildos.search_visual import SearchVisualCandidates
    from exploration_wildos.search_colors import SearchColors
    wrapper,inner,image=setup()
    detections=wrapper.detect(image)
    mapper=NS(search_colors=SearchColors(),_vehicles=NS(canonical_id=lambda i:i),
        last_observation_batch=([],[],[],10.,[None,6]))
    worker=NS(detector=wrapper,segmenter=NS(mapper=mapper,segment=Mock(return_value=(image,2))))
    store=SearchVisualCandidates(clock=lambda:0.)
    store.directional_store=SearchVisualCandidates(clock=lambda:0.)
    store.directional_store.keep_history=True
    store.attach(worker)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    options=dict(timestamp=10.,camera_pose_world=pose,
        camera_intrinsics=np.array([[100,0,40],[0,100,30],[0,0,1]]),masks=wrapper.masks)
    worker.segmenter.segment(image,detections,**options)
    assert not store.snapshot()['candidates']  # colour consensus is not yet available
    bearings=store.directional_store.recent_snapshots()
    assert len(bearings)==1 and bearings[0]['candidates'][0]['color']=='red'
    store.directional_store.publish(image,[],**dict(options,timestamp=11.,masks=[]))
    assert len(store.directional_store.recent_snapshots())==1  # brief sighting survives next empty frame


def test_image_direction_changes_search_score_without_claiming_localization(tmp_path):
    from test_target_driven_search import setup_task
    task,e,nav=setup_task(tmp_path)
    task.request=SemanticTargetRequest(class_name='vehicle',color='red')
    task.session.visual_candidates=NS(recent_snapshots=lambda:[],directional_store=NS(
        recent_snapshots=lambda:[snapshot(completed=50.)]))
    assert task.step(e) is None
    assert task.state=='candidate' and task.discovered
    assert not task.localized and not task.confirmed
    assert task.scorer.score(1.,[5,0,-1.5],50.)['score']>1.
    nav.run.assert_not_called()


def test_zero_bonus_is_exact_baseline_and_stale_bearing_does_not_deposit():
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    scorer=ObservationScorer(weight=0.)
    scorer.observe_bearings(snapshot(),request,0.)
    assert scorer.score(2.,[5,0,-1.5],0.)['score']==2.
    stale=ObservationScorer()
    assert not stale.observe_bearings(snapshot(),request,31.,30.)
    assert stale.score(2.,[5,0,-1.5],31.)['score']==2.
