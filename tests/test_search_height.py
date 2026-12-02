from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
import pytest
from exploration_wildos.search_height import restore_search_height
from config.semantic_navigation_config import SemanticNavigationConfig
from config.exploration_config import FrontierExplorationConfig


def setup():
    now=[0.];current=np.array([5.65,4.50,-1.68])
    e=NS(clock=lambda:now[0],deadline=100.,altitude=-1.51,
        config=SemanticNavigationConfig(),exploration_config=FrontierExplorationConfig(),
        _motion_progress=(current.copy(),0.),_check_health=Mock(),_objects=lambda:[],_event=Mock(),
        local_map=NS(execution_snapshot=object()),local_planner=NS(config=NS(cruise_max_speed=.3)),
        vehicle=Mock(config=NS(guided_z_tolerance=.15)))
    e.vehicle.get_position.side_effect=lambda:current.copy()
    e.vehicle.get_velocity.return_value=np.zeros(3)
    e.vehicle.get_euler.return_value=np.zeros(3)
    e.vehicle.wait.side_effect=lambda seconds:now.__setitem__(0,now[0]+seconds)
    return e,current,now


def test_height_recovery_is_vertical_and_excludes_horizontal_watchdog():
    e,current,now=setup()
    def move(target,**kwargs):
        assert e._motion_progress is None
        np.testing.assert_array_equal(target[:2],current[:2])
        kwargs['local_planner'].check_execution_health()
        current[:]=target
    e.vehicle.move_waypoint_guided.side_effect=move
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        restore_search_height(e)
    assert current[2]==e.altitude
    assert e.vehicle.move_waypoint_guided.call_args.kwargs['z_tolerance']==.03
    assert e._motion_progress is not None


def test_uncorrected_height_aborts_instead_of_silently_continuing():
    e,current,now=setup()
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        with pytest.raises(RuntimeError,match='not_reached'):
            restore_search_height(e)


def test_small_drift_no_longer_starts_a_separate_vertical_stop():
    e,current,now=setup()
    current[2]=e.altitude+.04
    restore_search_height(e)
    e.vehicle.hover.assert_not_called()
    e.vehicle.move_waypoint_guided.assert_not_called()


def test_vertical_stall_has_finite_budget():
    e,current,now=setup()
    def stall(target,**kwargs):
        e.vehicle.waypoint_control_state={'plan_status':'clear','command_ned':target.tolist()}
        kwargs['local_planner'].check_execution_health()
        now[0]=8.1
        kwargs['local_planner'].check_execution_health()
    e.vehicle.move_waypoint_guided.side_effect=stall
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        with pytest.raises(RuntimeError,match='no_vertical_progress'):
            restore_search_height(e)
    e.vehicle.move_waypoint_guided.assert_called_once()
    e.vehicle.hover.assert_called()


def test_unsafe_vertical_corridor_never_commands_recovery():
    e,current,now=setup()
    with patch('exploration_wildos.search_height.vertical_rejection',return_value='occupied body'):
        with pytest.raises(RuntimeError,match='unsafe'):
            restore_search_height(e)
    e.vehicle.move_waypoint_guided.assert_not_called()


def test_recovery_hysteresis_finishes_inside_new_start_threshold():
    e,current,now=setup()
    current[2]=e.altitude-.04
    e._guard=NS(_recovering_height=True)
    def move(target,**kwargs):
        current[:]=target
    e.vehicle.move_waypoint_guided.side_effect=move
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        restore_search_height(e)
    e.vehicle.move_waypoint_guided.assert_called_once()
    assert abs(current[2]-e.altitude)<=.03


def test_existing_height_stall_does_not_repeat_frontier_goals(tmp_path):
    from test_search_entry_isolation import make_explorer
    from navigation.search_frontier_explorer import FrontierExplorer
    e=make_explorer(tmp_path)
    e.started=0.
    e.altitude=-1.5
    e.vehicle.config=NS(guided_z_tolerance=.15)
    e.active_viewpoint=NS(key=(1,0))
    e.frontiers.epoch_number=0
    e._last_travel_failure=dict(reason='exploration_no_motion_progress',local_status='height_recovery')
    with patch.object(FrontierExplorer,'_travel',return_value=False) as travel:
        with pytest.raises(RuntimeError,match='search_height_recovery_stalled'):
            e._travel(np.array([5.,10.,-1.5]))
    assert travel.call_count==2  # one bounded same-goal retry, never a new frontier


def test_mid_leg_height_stall_can_recover_and_retry_same_goal(tmp_path):
    from test_search_entry_isolation import make_explorer
    from navigation.search_frontier_explorer import FrontierExplorer
    e=make_explorer(tmp_path)
    e.started=0.
    e.altitude=-1.5
    e.vehicle.config=NS(guided_z_tolerance=.15)
    e.active_viewpoint=NS(key=(1,0))
    e.frontiers.epoch_number=0
    failure=dict(reason='exploration_no_motion_progress',local_status='height_recovery')
    outcomes=iter([False,True])
    def travel(goal):
        result=next(outcomes)
        e._last_travel_failure=failure if not result else None
        return result
    goal=np.array([5.,10.,-1.5])
    with patch.object(FrontierExplorer,'_travel',side_effect=travel) as execute, \
            patch('exploration_wildos.search_height.restore_search_height') as restore:
        assert e._travel(goal)
    assert execute.call_count==2 and restore.call_count==2
    assert all(call.args[0] is goal for call in execute.call_args_list)


def test_failed_mid_leg_recovery_cannot_resume_horizontal_travel(tmp_path):
    from test_search_entry_isolation import make_explorer
    from navigation.search_frontier_explorer import FrontierExplorer
    e=make_explorer(tmp_path)
    e.started=0.
    e.active_viewpoint=NS(key=(1,0));e.frontiers.epoch_number=0
    e._last_travel_failure=dict(reason='exploration_no_motion_progress',local_status='height_recovery')
    with patch.object(FrontierExplorer,'_travel',return_value=False) as execute, \
            patch('exploration_wildos.search_height.restore_search_height',
                  side_effect=[None,RuntimeError('search_height_recovery_no_vertical_progress')]):
        with pytest.raises(RuntimeError,match='no_vertical_progress'):
            e._travel(np.array([5.,10.,-1.5]))
    execute.assert_called_once()


def test_each_motion_slice_checks_height_before_using_graph_path():
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos.search_explore import GraphExplorer as SearchExplorer
    e=object.__new__(SearchExplorer);e._graph_travel=True
    e._grid=Mock()
    with patch('exploration_wildos.search_height.restore_search_height',
               side_effect=RuntimeError('search_height_recovery_unsafe')):
        with pytest.raises(RuntimeError,match='unsafe'):
            e._move([np.zeros(3),np.ones(3)])
    e._grid.assert_not_called()
