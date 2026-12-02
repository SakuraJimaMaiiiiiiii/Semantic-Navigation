"""Prefer real target progress over cheap steps near the robot or stale bearings."""
import math
from types import SimpleNamespace as NS

import numpy as np

from exploration_wildos.search_guidance import direction_first
from exploration_wildos.target_expansion import TargetExpansion
from exploration_wildos.task_scoring import ObservationScorer


def bearing(timestamp=10., yaw=0., strength=.8, gain=2.):
    return dict(origin=[0.,0.,-1.5],bearing_world=yaw,timestamp=timestamp,
                expires_at=30.,strength=strength,supporting_frames=3,evidence_strength=.9,
                alignment=.95,target_observation_fraction=.5,target_observation_gain_m2=gain)


def direction_manager(points, current=(0.,0.,-1.5), costs=None):
    costs=costs or {}
    return NS(task_scorer=ObservationScorer(),_priority_cell_area=1.,
        current_position=np.array(current), candidates={k:NS(point=np.array(p)) for k,p in points.items()},
        scores={k:dict(score=100. if k=='near' else 1.,novel_frontier_cells=2,
                       selection_cost_m=costs.get(k,float(np.linalg.norm(np.array(p)-current))),
                       bearing_sources=[bearing()]) for k,p in points.items()})


def test_forward_frontier_beats_large_gain_cheap_step_and_frontier_behind_robot():
    m=direction_manager({'near':[4.,0.,-1.5],'behind':[2.,0.,-1.5],
                         'ahead':[8.,0.,-1.5],'off_axis':[8.,6.,-1.5]},current=(3.,0.,-1.5))
    m.scores['near'].update(novel_frontier_cells=10000,score=10000.)
    choices,state=direction_first(m,list(m.candidates),0.)
    assert choices==['ahead']
    assert state['mode']=='forward_progress'
    assert m.scores['behind']['target_direction_progress_m']<0.
    assert not m.scores['off_axis']['target_progress_eligible']
    assert m.scores['ahead']['target_progress_eligible']
    assert m.scores['near']['score']==10000.  # ranking does not invent base gains


def test_similar_forward_progress_prefers_efficient_certified_path():
    m=direction_manager({'long_detour':[8.,0.,-1.5],'efficient':[7.,0.,-1.5]},
                        costs={'long_detour':20.,'efficient':7.})
    choices,state=direction_first(m,list(m.candidates),0.)
    assert set(choices)==set(m.candidates)
    assert choices[0]=='efficient'
    assert state['forward_candidate_count']==2


def test_when_no_forward_frontier_exists_safe_side_observation_remains_available():
    m=direction_manager({'side':[3.,2.,-1.5],'back':[1.,0.,-1.5]},current=(3.,0.,-1.5))
    choices,state=direction_first(m,list(m.candidates),0.)
    assert state['mode']=='safe_observation_detour'
    assert choices[0]=='side'
    assert set(choices)<=set(m.candidates)  # no fabricated point on the target ray


def test_expired_or_zero_bonus_cannot_keep_target_progress_filter_active():
    m=direction_manager({'near':[1.,0.,-1.5],'ahead':[8.,0.,-1.5]})
    original=['near','ahead']
    assert direction_first(m,original,31.)[0]==original
    assert not direction_first(m,original,31.)[1]['active']
    m.task_scorer.weight=0.
    assert direction_first(m,original,0.)[0]==original


def test_multiple_sightings_do_not_mix_different_target_directions_in_one_group():
    m=direction_manager({'east':[8.,0.,-1.5],'north':[0.,8.,-1.5]})
    m.scores['east']['bearing_sources']=[bearing(strength=.9)]
    m.scores['north']['bearing_sources']=[bearing(timestamp=11.,yaw=math.pi/2,strength=.6)]
    choices,state=direction_first(m,list(m.candidates),0.)
    assert choices==['east']
    assert state['focus_bearing_world']==0.


def test_recent_local_sighting_can_replace_old_ray_from_distant_position():
    m=direction_manager({'old_ray':[10.,0.,-1.5],'local_ray':[6.,5.,-1.5]},current=(6.,0.,-1.5))
    m.scores['old_ray']['bearing_sources']=[bearing(strength=.9)]
    local=bearing(timestamp=11.,yaw=math.pi/2,strength=.6)
    local['origin']=[6.,0.,-1.5]
    m.scores['local_ray']['bearing_sources']=[local]
    choices,state=direction_first(m,list(m.candidates),0.)
    assert choices==['local_ray']
    assert state['focus_origin']==[6.,0.]


def expansion_manager(points,costs=None):
    costs=costs or {}
    m=NS(current_position=np.array([0.,0.,-1.5]),_priority_cell_area=1.,
        candidates={k:NS(point=np.array(p),score=1.) for k,p in points.items()},
        scores={k:dict(graph_distance_m=costs.get(k,float(np.linalg.norm(p[:2]))),
                       selection_cost_m=costs.get(k,float(np.linalg.norm(p[:2]))),
                       novel_frontier_cells=2,score=1.) for k,p in points.items()},
        identity=lambda key:'frontier:'+key)
    target=TargetExpansion(dict(runtime_instance_id='vehicle_05',position_world=[20.,0.,-1.5]),0.)
    return m,target


def test_localized_target_nearest_band_beats_unrelated_huge_frontier_gain():
    m,target=expansion_manager({'near':[2.,0.,-1.5],'closer':[8.,0.,-1.5],'away':[-5.,0.,-1.5]})
    m.scores['near'].update(score=100000.,novel_frontier_cells=100000)
    keys=target.rank(m,list(m.candidates))
    assert keys==['closer']
    assert m.scores['closer']['target_distance_m']==12.
    assert m.scores['closer']['target_progress_m']==8.
    assert target.last_ranking['mode']=='nearest_target_band'
    assert set(m.candidates)=={'near','closer','away'}


def test_localized_target_within_nearest_band_compares_actual_path_cost():
    m,target=expansion_manager({'closest':[9.,0.,-1.5],'efficient':[8.,0.,-1.5]},
                               costs={'closest':24.,'efficient':8.})
    keys=target.rank(m,list(m.candidates))
    assert keys[0]=='efficient'
    assert set(keys)=={'closest','efficient'}


def test_known_target_detour_is_allowed_when_every_safe_frontier_is_farther():
    m,target=expansion_manager({'back':[-1.,0.,-1.5],'side':[0.,4.,-1.5]})
    target.record['position_world']=[2.,0.,-1.5]
    keys=target.rank(m,list(m.candidates))
    assert set(keys)==set(m.candidates)
    assert target.last_ranking['mode']=='safe_target_detour'
    assert all(m.scores[k]['target_progress_m']<0. for k in keys)


def test_ranking_cannot_add_excluded_or_unreachable_candidate():
    m,target=expansion_manager({'safe':[5.,0.,-1.5],'excluded':[19.,0.,-1.5]})
    assert target.rank(m,['safe'])==['safe']
    assert target.rank(m,[])==[]


def test_excessive_route_detour_does_not_win_merely_by_ending_closer():
    m=direction_manager({'huge_loop':[8.,0.,-1.5],'advance':[2.,0.,-1.5]},
                        costs={'huge_loop':80.,'advance':2.})
    assert direction_first(m,list(m.candidates),0.)[0]==['advance']
    m,target=expansion_manager({'huge_loop':[8.,0.,-1.5],'advance':[2.,0.,-1.5]},
                               costs={'huge_loop':80.,'advance':2.})
    assert target.rank(m,list(m.candidates))==['advance']


def test_reasonable_longer_route_can_beat_tiny_step_despite_old_cost_preference():
    m,target=expansion_manager({'tiny':[2.,0.,-1.5],'closer':[8.,0.,-1.5]},
                               costs={'tiny':2.,'closer':20.})
    assert 18.+.35*2. < 12.+.35*20.  # old formula preferred the tiny advance
    assert target.rank(m,list(m.candidates))==['closer']


def test_real_graph_selection_reports_progress_and_keeps_execution_routes_safe():
    from test_search_entry_isolation import prepared
    m,g,current,baseline=prepared()
    m.target_expansion=TargetExpansion(dict(runtime_instance_id='vehicle_05',position_world=[20.,0.,-1.5]),0.)
    choices,_,_=m.update(g,current,current,0.,set())
    view=m.select(choices)
    assert m.scores[view.key]['target_progress_m']>0.
    assert all(g.segment_free(a,b) for a,b in zip(m.paths[view.key],m.paths[view.key][1:]))
    assert m.priority_snapshot['target_ranking']['mode']=='nearest_target_band'
    selected=next(row for row in m.priority_snapshot['candidates'] if row['stable_id']==f'nav:{view.key[0]}')
    assert selected['target_distance_m'] is not None and selected['target_progress_m']>0.
    from exploration_wildos.search_frontier_view import priority_state,caption
    description=caption(priority_state(m))
    assert '距目标估计位置' in description and '向目标推进' in description
