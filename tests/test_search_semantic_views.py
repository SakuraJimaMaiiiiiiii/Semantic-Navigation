"""Language proposals stay on certified graph paths and remain observation-only."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np

from test_search_entry_isolation import prepared
from test_search_clip_memory import record
from test_target_driven_search import setup_task
from test_wildos_live_explore import grid
from exploration_wildos.search_explore import GraphFrontiers, GraphPlanner
from exploration_wildos.search_terminal import parse_target
from exploration_wildos.task_scoring import ObservationScorer
from config.exploration_config import FrontierExplorationConfig
from navigation.exploration_planner import ExplorationPose, ExplorationHistory
from exploration_wildos.search_semantic_views import route_times
from config.drone_config import Config as MotionConfig


def hint():
    return dict(record=record(),similarity=.35,margin=.04,strength=.6,views=2,
        evidence_timestamp=10.,reference_views=[dict(direction=[-1.,0.,0.],range=10.)],
        purpose='safe_observation_only')


def scene():
    m=GraphFrontiers(FrontierExplorationConfig())
    m.task_clock=lambda:50.; m.task_scorer=ObservationScorer()
    m.task_scorer.language_hints=[hint()]
    m.task_scorer.language_query_key=('red',)
    points=[[0.,0.,-1.5],[3.,0.,-1.5],[5.,0.,-1.5],[3.,3.,-1.5],[-4.,0.,-1.5]]
    m.graph=dict(nodes=[dict(id=i,stable_id=f'nav:{100+i}',position_ned=p,frontier_ids=[])
                        for i,p in enumerate(points)],
        edges=[dict(source=0,target=i,length=float(np.linalg.norm(np.array(points[i])-points[0])))
               for i in range(1,len(points))],
        frontiers=[],components=[list(range(len(points)))],diagnostics={'node_budget_reached':False})
    g=grid(14); current=np.asarray(points[0])
    return m,g,current


def test_missing_frontier_view_is_added_from_real_graph_and_selected_by_gain_over_cost():
    m,g,current=scene()
    choices,_,_=m.update(g,current,current,0.,set())
    assert choices and m.diagnostics['direction_filter']['reason']=='language_object_observation'
    waypoint=GraphPlanner(m).select_next_waypoint(g,ExplorationPose(current,0.),ExplorationHistory(current))
    assert waypoint and m.scores[m.active_key]['language_observation_only']
    node=next(n for n in m.graph['nodes'] if n['stable_id']==f'nav:{m.active_key[0]}')
    assert waypoint['position']==node['position_ned'] and not node['frontier_ids']
    path=m.route(g,current,waypoint['position'],node['stable_id'])
    assert path is not None and all(g.segment_free(a,b) for a,b in zip(path,path[1:]))
    assert m.active_key==max(m.language_keys,key=lambda k:m.scores[k]['direction_search_utility'])
    assert m.priority_snapshot['candidates'][0]['language_similarity']==.35


def test_occlusion_disconnection_unknown_and_zero_motion_never_create_a_route():
    m,g,current=scene()
    # Full separating wall; the only node on our side is the robot itself.
    blocked=grid(14,occupied=[(1,y) for y in range(-14,15)])
    m.graph['nodes']=m.graph['nodes'][:3];m.graph['edges']=m.graph['edges'][:2]
    assert not m.update(blocked,current,current,0.,set())[0]
    m,g,current=scene();m.graph['edges']=[]
    assert not m.update(g,current,current,0.,set())[0]
    m,g,current=scene();g.free={g.cell(current)}
    assert not m.update(g,current,current,0.,set())[0]


def test_visit_budget_and_spatial_dedup_prevent_orbiting_then_reset_for_new_command():
    m,g,current=scene();m.update(g,current,current,0.,set())
    view=m.select([(k,m.candidates[k].point) for k in m.language_keys])
    m.record_visit(view)
    first=np.asarray(view.point)
    m.update(g,current,current,0.,set())
    assert all(np.linalg.norm(m.candidates[k].point[:2]-first[:2])>m.config.viewpoint_spacing
               for k in m.language_keys)
    m.semantic_visits=[dict(target_id='vehicle_01',point=np.zeros(3)) for _ in range(3)]
    assert not m.update(g,current,current,0.,set())[0]
    m.task_scorer.language_query_key=('blue',)
    assert m.update(g,current,current,0.,set())[0]
    assert not m.semantic_visits


def test_zero_bonus_and_no_hints_preserve_existing_frontier_order():
    m,g,current,baseline=prepared()
    m.task_scorer=ObservationScorer(weight=0.);m.task_clock=lambda:0.
    m.task_scorer.language_hints=[hint()]
    choices=m.update(g,current,current,0.,set())[0]
    assert [k for k,_ in choices]==[k for k,_ in baseline]
    np.testing.assert_allclose([p for _,p in choices],[p for _,p in baseline])
    m.task_scorer=ObservationScorer()
    assert [k for k,_ in m.update(g,current,current,0.,set())[0]]==[k for k,_ in baseline]


def test_radius_and_excluded_nodes_are_respected():
    m,g,current=scene();m.config=replace(m.config,max_radius=2.)
    assert not m.update(g,current,current,0.,set())[0]
    m,g,current=scene();keys={(n['stable_id'].split(':')[1],*g.cell(n['position_ned'])) for n in m.graph['nodes']}
    keys={(int(k[0]),*k[1:]) for k in keys}
    assert not m.update(g,current,current,0.,keys)[0]


def test_semantic_hint_does_not_approve_approach_or_mutate_map_attributes(tmp_path):
    task,e,nav=setup_task(tmp_path,[record()])
    task.request=parse_target('red vehicle')
    source=deepcopy(e._frame.return_value.records)
    task.session.language_memory=NS(snapshot=lambda **_: [hint()],report=lambda:{})
    assert task.step(e) is None
    nav.run.assert_not_called()
    assert not task.localized and not task.arrival_success
    assert task.scorer.language_hints
    assert e._frame.return_value.records==source


def test_route_time_accounts_for_real_speed_limits_corners_and_final_facing():
    config=MotionConfig(guided_max_forward_speed=.5,guided_max_yaw_rate=.25)
    straight=route_times([[0,0,0],[2,0,0]],0.,0.,config)
    turned=route_times([[0,0,0],[1,0,0],[1,1,0]],0.,0.,config)
    assert straight==(4.,0.)
    np.testing.assert_allclose(turned,(4.,np.pi/.25))


def test_live_opposing_color_removes_a_completed_but_outdated_clip_hint(tmp_path):
    task,e,nav=setup_task(tmp_path,[record(color='blue',color_confidence=.9)])
    task.request=parse_target('red vehicle')
    task.session.language_memory=NS(snapshot=lambda **_: [hint()])
    task.observe_live(e,force=True,frame=e._frame.return_value)
    assert not task.scorer.language_hints
    nav.run.assert_not_called()
