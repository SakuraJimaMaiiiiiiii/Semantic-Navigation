from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from test_target_driven_search import setup_task,record
from exploration_wildos.target_expansion import TargetExpansion


def test_unreachable_approach_starts_mapping_without_spending_attempt(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav._navigation_grid.return_value.approach.return_value=None
    assert task.step(e) is None
    assert task.state=='mapping_toward_target'
    assert e.frontiers.target_expansion is task.expansion
    assert task.attempts==[] and task.target_attempts=={}
    nav.run.assert_not_called()
    nav._navigation_grid.return_value.approach.return_value=(0,None,[])
    nav.result.update(success=True,visual_confirmed=True,reason='visually_confirmed')
    assert task.step(e)=='target_visually_confirmed'
    nav.run.assert_called_once()
    assert not task.expansion.active
    assert task.expansion.reason=='safe_approach_available'


def test_target_ranking_keeps_only_existing_certified_nodes():
    from test_search_entry_isolation import prepared
    m,g,current,choices=prepared()
    baseline={key for key,_ in choices}
    target={**record(),'position_world':[20.,0.,-1.5]}
    expansion=TargetExpansion(target,0.)
    m.target_expansion=expansion
    choices,_,_=m.update(g,current,current,0.,set())
    selected={key for key,_ in choices}
    assert selected and selected<=baseline
    assert set(m.candidates)==baseline  # keep all certified candidates for diagnostics
    view=m.select(choices)
    assert view.key==min(selected,key=lambda key:(m.scores[key]['target_expansion_cost'],-m.candidates[key].score,key))
    assert m.scores[view.key]['target_progress_m']>0.
    assert g.cell(view.point) in g.free
    assert not np.allclose(view.point,target['position_world'])
    path=m.paths[view.key]
    assert all(g.segment_free(a,b) for a,b in zip(path,path[1:]))
    assert len(expansion.selections)==1


def test_expansion_step_budget_stops_before_any_approach(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav._navigation_grid.return_value.approach.return_value=None
    task.step(e)
    task.expansion.selections=[{}]*12
    assert task.step(e)=='target_mapping_budget_exhausted'
    nav.run.assert_not_called()


def test_expired_target_cannot_guide_more_frontier_flight(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav._navigation_grid.return_value.approach.return_value=None
    task.step(e)
    e._frame.return_value.timestamp=200.
    assert task.step(e)=='target_evidence_expired_or_lost'
    assert not task.expansion.active
    nav.run.assert_not_called()


def test_no_safe_frontier_waits_for_operator(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav._navigation_grid.return_value.approach.return_value=None
    task.step(e)
    task.session.wait_for_commands=True
    task.session.search_commands=NS(poll=Mock(return_value='home'))
    assert task.pause_expansion(e,'no_safe_target_frontier')=='operator_return_home'
    assert task.expansion.reason=='no_safe_target_frontier'
    nav.run.assert_not_called()


def test_route_becomes_unreachable_after_probe_returns_to_mapping(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav.result.update(reason='no_reachable_saved_target',navigation_arrived=False,
                      events=[{'state':'UNREACHABLE'}])
    task.session.wait_for_commands=True
    task.session.search_commands=NS(poll=Mock(side_effect=AssertionError('Must map before asking operator')))
    assert task.step(e) is None
    assert task.expansion.active
    assert task.state=='mapping_toward_target'
    assert task.last_attempt_stamp==-float('inf')


def test_expansion_time_budget_is_shared_not_renewed(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav._navigation_grid.return_value.approach.return_value=None
    task.step(e)
    e.clock=lambda:231.
    e.deadline=400.
    assert task.step(e)=='target_mapping_budget_exhausted'
    assert task.expansion.started==50.
    assert task.expansion.timeout==180.
    nav.run.assert_not_called()


def test_original_exploration_loop_maps_one_leg_then_switches_to_target(tmp_path):
    from test_search_entry_isolation import make_explorer,prepared
    from exploration_wildos.search_explore import GraphPlanner
    e=make_explorer(tmp_path)
    m,g,current,_=prepared()
    e.frontiers=m
    e.exploration_planner=GraphPlanner(m)
    e._grid=lambda:g
    e._initial_observation=Mock()
    e._refresh=Mock()
    e._checkpoint=Mock()
    e._guard=Mock()
    e._observe_arrival=Mock()
    frame=NS(records=(record(),),timestamp=10.,object_inspection_candidates=())
    e._frame=Mock(return_value=frame)
    e.perception.semantic_snapshot.return_value=frame
    e.memory.observe=Mock()
    task,_,nav=setup_task(tmp_path,frame.records,True)
    task.session.wait_for_commands=True
    task.session.search_commands=NS(poll=Mock(return_value='home'))
    e.target_search=task
    nav._navigation_grid.return_value.approach.return_value=None
    e._choices=lambda grid,position,origin:m.update(grid,position,origin,0.,set())
    def travel(goal):
        assert g.cell(goal) in g.free
        assert all(g.segment_free(a,b) for a,b in zip(m.paths[e.active_viewpoint.key],m.paths[e.active_viewpoint.key][1:]))
        e.vehicle.get_position.return_value=goal.copy()
        nav._navigation_grid.return_value.approach.return_value=(0,None,[])
        return True
    e._travel=Mock(side_effect=travel)
    e.run()
    e._travel.assert_called_once()
    nav.run.assert_called_once()
    assert e.result['reason']=='operator_return_home'
    assert e.result['target_search']['visual_confirmed']
    assert e.result['target_search']['target_expansion']['reason']=='safe_approach_available'
    assert len(e.result['target_search']['target_expansion']['selections'])==1
