import math
from types import SimpleNamespace as NS
import numpy as np
from exploration_wildos.search_guidance import observation_opportunity
from exploration_wildos.task_scoring import ObservationScorer
from navigation.target import SemanticTargetRequest
from test_directional_pheromones import snapshot


def context(yaw=0.,occupied=()):
    return dict(grid=NS(resolution=1.,occupied=set(occupied),
        cell=lambda p:tuple(np.floor(np.asarray(p)[:2]).astype(int))),
        unknown_points=[[5.,0.,-1.5]],yaw=yaw,camera_fov_degrees=90.)


def test_visibility_gain_uses_actual_occupied_cells_and_camera_field_of_view():
    clue=dict(origin=[0,0,-1.5],bearing_world=0.)
    clear=observation_opportunity([2.,0.,-1.5],clue,context())
    blocked=observation_opportunity([2.,0.,-1.5],clue,context(occupied=[(4,0)]))
    looking_back=observation_opportunity([2.,0.,-1.5],clue,context(yaw=math.pi))
    assert clear['target_observation_gain_m2']==1.
    assert blocked['target_observation_gain_m2']==0.
    assert blocked['occluded_target_samples']==1
    assert looking_back['target_observation_gain_m2']==0.


def test_lateral_frontier_with_clear_view_beats_more_aligned_but_occluded_one():
    scorer=ObservationScorer()
    scorer.observe_bearings(snapshot(),SemanticTargetRequest(class_name='vehicle',color='red'),0.)
    context_data=context(occupied=[(4,0)])
    blocked=scorer.score(1.,[2,0,-1.5],0.,context=context_data)
    clear=scorer.score(1.,[2,-3,-1.5],0.,context=context_data)
    assert clear['score']>blocked['score']
    assert clear['target_observation_gain_m2']>blocked['target_observation_gain_m2']
    assert clear['score']<=1.5


def test_unknown_area_is_not_assumed_to_contain_a_located_target():
    scorer=ObservationScorer()
    result=scorer.score(2.,[2,0,-1.5],0.,context=context())
    assert result['score']==2.
    assert result['target_observation_gain_m2']==0.
    assert not scorer.clues


def test_consistent_new_frames_increase_support_but_duplicates_do_not():
    scorer=ObservationScorer()
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    scorer.observe_bearings(snapshot(),request,0.)
    first=scorer.score(1.,[2,0,-1.5],0.,context=context())
    scorer.observe_bearings(snapshot(),request,0.)
    assert list(scorer.bearings.values())[0]['supporting_frames']==1
    scorer.observe_bearings(snapshot(stamp=11.),request,0.)
    second=scorer.score(1.,[2,0,-1.5],0.,context=context())
    assert second['score']>first['score']
    assert second['bearing_sources'][0]['multi_frame_support']>first['bearing_sources'][0]['multi_frame_support']


def test_real_frontier_candidate_set_and_paths_stay_unchanged():
    from test_search_entry_isolation import prepared
    m,g,current,choices=prepared()
    keys={key for key,_ in choices}
    scorer=ObservationScorer()
    scorer.observe_bearings(snapshot(),SemanticTargetRequest(class_name='vehicle',color='red'),0.)
    m.task_scorer=scorer;m.task_clock=lambda:0.
    choices,_,_=m.update(g,current,current,0.,set())
    assert {key for key,_ in choices}<=keys
    assert set(m.candidates)==keys
    for key,_ in choices:
        assert 'target_observation_gain_m2' in m.scores[key]
        assert all(g.segment_free(a,b) for a,b in zip(m.paths[key],m.paths[key][1:]))
