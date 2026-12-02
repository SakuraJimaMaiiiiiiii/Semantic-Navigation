"""Real observations during transit may yield only at a certified graph node."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import math

import numpy as np
import pytest

from test_directional_pheromones import snapshot
from test_search_entry_isolation import make_explorer, prepared
from test_search_motion import local, mark
from test_target_driven_search import setup_task, record
from exploration_wildos.search_explore import GraphPlanner
from exploration_wildos.search_retarget import MotionTargetSearch, TargetDirectionInterrupt
from exploration_wildos.search_visual import SearchVisualCandidates, direction_snapshots
from navigation.search_frontier_explorer import FrontierExplorer
from navigation.target import SemanticTargetRequest


def live_fixture(tmp_path):
    task,e,nav=setup_task(tmp_path)
    task.request=SemanticTargetRequest(class_name='vehicle',color='red')
    now=[50.]
    e.clock=lambda:now[0]
    e.perception.semantic_snapshot.return_value=NS(timestamp=10.,completed_at=50.,
        records=[],object_inspection_candidates=[])
    packets=[]
    task.session.visual_candidates=NS(recent_snapshots=lambda:list(packets))
    return task,e,nav,now,packets


def test_motion_observer_ingests_new_real_frames_without_owning_flight(tmp_path):
    task,e,nav,now,packets=live_fixture(tmp_path)
    packets.append(snapshot(completed=50.))
    assert task.observe_live(e)
    first=deepcopy(task.scorer.bearings)
    now[0]=50.3
    assert not task.observe_live(e)  # Same packet must not reinforce.
    assert task.scorer.bearings==first
    packets.append(snapshot(11.,completed=50.3))
    now[0]=50.6
    assert task.observe_live(e)
    assert next(iter(task.scorer.bearings.values()))['supporting_frames']==2
    e._frame.assert_not_called()
    e._hold_for_planning.assert_not_called()
    nav.run.assert_not_called()
    assert not any(c[0] in ('hover','move_waypoint_guided','send_velocity')
                   for c in e.vehicle.method_calls)


@pytest.mark.parametrize('kind',['prediction','wrong_color','stale','ignored'])
def test_non_target_and_prediction_observations_never_trigger_live_clues(tmp_path,kind):
    task,e,_,_,packets=live_fixture(tmp_path)
    packet=snapshot(completed=50.)
    if kind=='prediction':packet['evidence_kind']='prediction'
    elif kind=='wrong_color':packet['candidates'][0]['color']='blue'
    elif kind=='stale':packet['completed_at']=0.
    else:
        task.ignored={'vehicle_01'}
        packet['candidates'][0]['mapped_identity']='vehicle_01'
    packets.append(packet)
    assert not task.observe_live(e)
    assert not task.scorer.bearings


@pytest.mark.parametrize('color,count,expected',[('red',3,True),('unknown',3,False),('red',2,False)])
def test_live_map_marker_still_requires_original_target_qualification(tmp_path,color,count,expected):
    task,e,nav,_,_=live_fixture(tmp_path)
    target=dict(record(color=color,color_confidence=.9),observation_count=count)
    e.perception.semantic_snapshot.return_value.records=[target]
    task.observe_live(e)
    assert bool(task.live_targets)==expected
    nav.run.assert_not_called()


def test_bearing_metadata_does_not_copy_appearance_arrays_or_count_fused_frame_twice():
    store=SearchVisualCandidates()
    packet=dict(snapshot(),evidence_kind='detection')
    packet['candidates'][0]['mask']=np.ones((100,100))
    packet['candidates'][0]['appearance']={'descriptors':np.ones((100,32))}
    store._snapshot=packet
    store.directional_store=SearchVisualCandidates()
    store.directional_store._snapshot=packet
    merged=direction_snapshots(store,9.)
    assert len(merged)==1
    assert all('mask' not in c and 'appearance' not in c for c in merged[0]['candidates'])
    assert not direction_snapshots(store,10.)


def motion_fixture(tmp_path):
    e=make_explorer(tmp_path)
    m,g,current,choices=prepared()
    e.frontiers=m
    task,_,_=setup_task(tmp_path)
    task.request=SemanticTargetRequest(class_name='vehicle',color='red')
    e.target_search=task
    now=[50.]
    e.clock=lambda:now[0]
    m.task_scorer=task.scorer;m.task_clock=e.clock
    # Put the vehicle exactly at a known, safe graph node.
    node=min(m.graph['nodes'],key=lambda n:np.linalg.norm(np.array(n['position_ned'])-current))
    current[:]=node['position_ned']
    e.vehicle.get_position.side_effect=lambda:current.copy()
    e.vehicle.get_velocity.return_value=np.zeros(3)
    e.exploration_origin=np.array([0.,0.,-1.5])
    e._committed_epoch=m.epoch_number
    e._committed_revision=0
    e._committed_node='nav:old'
    e._committed_goal=current+[-5.,0.,0.]
    e.local_map.execution_snapshot=local()
    e._guard=NS(_height_needs_recovery=Mock(return_value=False),
                _braking_evidence=Mock(return_value=None))
    e._grid=lambda:g
    e._event=Mock()
    motion=MotionTargetSearch()
    motion.begin(e)
    return motion,e,task,g,current,now


def add_bearing(task,stamp=11.,now=50.,yaw=0.,certainty=.9):
    packet=snapshot(stamp,completed=now,certainty=certainty)
    packet['candidates'][0]['bearing_world']=yaw
    task.scorer.observe_bearings(packet,task.request,now,task.scorer.ttl)


def test_no_early_yield_for_weak_or_old_evidence_and_no_repeat_on_directed_leg(tmp_path):
    motion,e,task,g,current,now=motion_fixture(tmp_path)
    add_bearing(task,certainty=.7)
    assert motion.hint(e) is None  # One medium-confidence frame is insufficient.
    add_bearing(task,stamp=12.,certainty=.7)
    assert motion.hint(e)['reason']=='target_direction_first'
    now[0]=81.
    assert motion.hint(e) is None
    now[0]=50.
    motion.directional=True;motion.yaw=0.
    e._committed_goal=current+[5.,0.,0.]
    assert motion.hint(e) is None
    add_bearing(task,stamp=13.,yaw=math.pi/2)
    add_bearing(task,stamp=14.,yaw=math.pi/2)
    assert motion.hint(e) is not None  # Materially changed direction can yield.
    task.waiting_for_command=True
    assert motion.hint(e) is None


@pytest.mark.parametrize('unsafe',['between_nodes','local_hit','local_unknown','global_unknown',
                                  'height','map_revision','epoch','braking'])
def test_retarget_waits_for_safe_node_and_preserves_all_stop_checks(tmp_path,unsafe):
    motion,e,task,g,current,_=motion_fixture(tmp_path)
    add_bearing(task)
    if unsafe=='between_nodes':
        e.frontiers.graph['nodes']=[dict(stable_id='far',position_ned=(current+[2,0,0]).tolist())]
    elif unsafe in ('local_hit','local_unknown'):
        mark(e.local_map.execution_snapshot,current,1 if unsafe=='local_hit' else -1)
    elif unsafe=='global_unknown':g.free.discard(g.cell(current))
    elif unsafe=='height':e._guard._height_needs_recovery.return_value=True
    elif unsafe=='map_revision':e.global_map.revision+=1
    elif unsafe=='epoch':e._committed_epoch-=1
    else:e.vehicle.get_velocity.return_value=np.array([.5,0.,0.])
    motion.at_boundary(e,g)
    e._hold_for_planning.assert_not_called()
    assert not e._event.called


def test_recheck_after_hover_rejects_new_obstacle(tmp_path):
    motion,e,task,g,current,_=motion_fixture(tmp_path)
    add_bearing(task)
    e._hold_for_planning.side_effect=lambda:mark(e.local_map.execution_snapshot,current,1)
    motion.at_boundary(e,g)
    e._hold_for_planning.assert_called_once()
    assert not e._event.called


def test_new_obstacle_in_braking_corridor_prevents_direction_handoff(tmp_path):
    motion,e,task,g,current,_=motion_fixture(tmp_path)
    add_bearing(task)
    endpoint=current+[.8,0.,0.]
    e.vehicle.get_velocity.return_value=np.array([.5,0.,0.])
    e._guard._braking_evidence.return_value={'braking_endpoint_ned':endpoint}
    mark(e.local_map.execution_snapshot,endpoint,1)
    motion.at_boundary(e,g)
    e._hold_for_planning.assert_not_called()
    assert not e._event.called


def test_known_target_yields_at_node_without_any_raw_ray_flight(tmp_path):
    motion,e,task,g,current,_=motion_fixture(tmp_path)
    task.live_targets=[record(color='red',color_confidence=.9)]
    task.live_observed_at=50.
    with pytest.raises(TargetDirectionInterrupt) as caught:
        motion.at_boundary(e,g)
    assert caught.value.detail['reason']=='new_localized_target'
    assert caught.value.detail['stopped_at_node'].startswith('nav:')
    e._hold_for_planning.assert_called_once()
    assert not e.vehicle.move_waypoint_guided.called


def test_evidence_arriving_during_graph_build_is_not_mistaken_for_prior_decision(tmp_path):
    motion,e,task,g,_,_=motion_fixture(tmp_path)
    add_bearing(task)
    motion.begin(e)  # This packet arrived after the graph's previous scoring.
    assert motion.hint(e)['reason']=='target_direction_first'
    task.live_targets=[record(color='red',color_confidence=.9)]
    task.live_observed_at=50.
    motion.begin(e)
    assert motion.hint(e)['reason']=='new_localized_target'
    task.decision_targets={'car_1'}
    task.live_targets=[dict(task.live_targets[0],runtime_instance_id='car_2',merged_from=['car_1'])]
    motion.begin(e)
    assert motion.hint(e)['reason']=='target_direction_first'  # Merge is not a new car.


def test_travel_unwinds_normal_transition_and_disarms_without_failure(tmp_path):
    e=make_explorer(tmp_path)
    e.active_viewpoint=NS(key=(1,))
    e.target_search=None
    detail={'reason':'new_localized_target','stopped_at_node':'nav:1'}
    with patch('exploration_wildos.search_height.restore_search_height'), patch.object(
            FrontierExplorer,'_travel',side_effect=TargetDirectionInterrupt(detail)):
        assert not e._travel_at_graph_height(np.array([4.,0.,-1.5]))
    assert e._motion_replan==detail and e._last_travel_failure is None
    assert not e._graph_travel and not e._target_motion.armed
    assert e._committed_goal is None


def test_direction_yield_uses_real_safe_frontier_scoring_and_private_preview(tmp_path):
    motion,e,task,g,current,_=motion_fixture(tmp_path)
    # There are reachable observation frontiers in this known square grid.
    add_bearing(task)
    before=deepcopy(e.frontiers.graph)
    visited=dict(e.frontiers.visited)
    with pytest.raises(TargetDirectionInterrupt) as caught:
        motion.at_boundary(e,g)
    detail=caught.value.detail
    assert detail['reason']=='target_direction_first'
    assert detail['recommended_frontier'].startswith('nav:')
    assert detail['direction_filter']['active']
    assert e.frontiers.graph==before
    assert e.frontiers.visited==visited
    # Another new frame during the cooldown cannot make the vehicle stop again.
    add_bearing(task,stamp=12.)
    assert motion.hint(e) is None


def test_no_reachable_target_direction_frontier_keeps_original_goal(tmp_path):
    motion,e,task,g,_,_=motion_fixture(tmp_path)
    add_bearing(task)
    with patch.object(type(e.frontiers),'update',return_value=([],False,False)):
        motion.at_boundary(e,g)
    assert e._committed_node=='nav:old'
    assert e._event.call_args.args[0]=='TARGET_DIRECTION_REPLAN_DEFERRED'
    e.clock=lambda:56.
    assert motion.hint(e) is None  # The same failed observation cannot keep stopping us.


def test_normal_retarget_discards_old_waypoint_without_failure_or_arrival(tmp_path):
    e=make_explorer(tmp_path)
    m,g,_,_=prepared()
    e.frontiers=m;e.exploration_planner=GraphPlanner(m)
    e._grid=lambda:g;e._initial_observation=Mock();e._checkpoint=Mock();e._guard=Mock()
    e._task_step=Mock(side_effect=[None,'retarget_test_finished'])
    e._choices=lambda grid,position,origin:m.update(grid,position,origin,0.,set())
    m.record_visit=Mock()
    def retarget(goal):
        e._motion_replan={'reason':'target_direction_first','stopped_at_node':'nav:1'}
        return False
    e._travel=Mock(side_effect=retarget)
    e.run()
    assert e.exploration_waypoints[0]['status']=='retargeted'
    assert not e.failed_frontiers and e.blocked==0
    m.record_visit.assert_not_called()
    assert not any(c.args[0]=='waypoint_failed' for c in e._guard.capture_failure.call_args_list)
    assert e._task_step.call_count==2


def test_travel_boundary_is_checked_before_passed_node_is_trimmed(tmp_path):
    e=make_explorer(tmp_path)
    _,g,current,_=prepared()
    e._grid=lambda:g
    e.exploration_origin=current.copy()
    e.coverage_progress=None
    e._travel_boundary=Mock(side_effect=TargetDirectionInterrupt({'reason':'test'}))
    e._move=Mock()
    with pytest.raises(TargetDirectionInterrupt):
        FrontierExplorer._travel(e,current+[4.,0.,0.])
    e._travel_boundary.assert_called_once()
    e._move.assert_not_called()
