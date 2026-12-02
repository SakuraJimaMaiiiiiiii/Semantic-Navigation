from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
import pytest
from test_search_height import setup
from exploration_wildos.search_height import try_rebase_search_height,restore_search_height


def rebase_fixture():
    e,current,now=setup()
    e._foreground_graph=False
    e.frontiers=NS(graph={},epoch=('frame',e.altitude),active_key=(1,0))
    e.global_map=NS(revision=0)
    e.memory=NS(flight_altitude=e.altitude,home=np.zeros(3))
    e.failed_frontiers={(1,0):(2,10.)}
    e._stop_moving_graph=Mock()
    e._grid=Mock(return_value=NS(cell=lambda p:(0,0),free={(0,0)}))
    e._refresh=Mock(side_effect=lambda grid,point:setattr(e.frontiers,'epoch',('frame',e.altitude)))
    return e,current,now


def test_stable_small_offset_reprojects_graph_at_measured_height_once():
    e,current,now=rebase_fixture()
    home=e.memory.home.copy();deadline=e.deadline
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        assert try_rebase_search_height(e,RuntimeError('search_height_recovery_no_vertical_progress'))
        assert not try_rebase_search_height(e,RuntimeError('search_height_recovery_no_vertical_progress'))
    assert e.altitude==current[2] and e.frontiers.epoch[1]==current[2]
    assert e._height_rebase_count==1 and not e.failed_frontiers
    assert e.deadline==deadline
    np.testing.assert_array_equal(home,e.memory.home)
    e.vehicle.move_waypoint_guided.assert_not_called()  # re-projection itself never commands flight
    e._refresh.assert_called_once()


@pytest.mark.parametrize('reason',['unknown volume','occupied volume'])
def test_unknown_or_occupied_actual_body_cannot_authorize_rebase(reason):
    e,current,now=rebase_fixture();old=e.altitude
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=reason):
        assert not try_rebase_search_height(e,RuntimeError('search_height_recovery_no_vertical_progress'))
    assert e.altitude==old
    e._refresh.assert_not_called()


def test_unstable_large_or_frame_changed_offsets_are_rejected():
    for mode in ['speed','offset','frame']:
        e,current,now=rebase_fixture();old=e.altitude
        if mode=='speed':e.vehicle.get_velocity.return_value=np.array([0,0,.1])
        if mode=='offset':current[2]=old-.3
        if mode=='frame':e._check_health.side_effect=lambda:setattr(e.global_map,'revision',1)
        with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
            assert not try_rebase_search_height(e,RuntimeError('search_height_recovery_no_vertical_progress'))
        assert e.altitude==old
        e._refresh.assert_not_called()


def test_no_current_free_cell_prevents_graph_rebase():
    e,current,now=rebase_fixture();old=e.altitude
    e._grid.return_value.free=set()
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        assert not try_rebase_search_height(e,RuntimeError('search_height_recovery_no_vertical_progress'))
    assert e.altitude==old
    e._refresh.assert_not_called()


def test_planning_wait_does_not_spend_vertical_stall_watchdog():
    e,current,now=setup()
    def move(target,**kwargs):
        e.vehicle.waypoint_control_state={'plan_status':'waiting_for_plan','command_ned':current.tolist()}
        now[0]=9.
        kwargs['local_planner'].check_execution_health()
        e.vehicle.waypoint_control_state={'plan_status':'clear','command_ned':target.tolist()}
        kwargs['local_planner'].check_execution_health()
        current[:]=target
    e.vehicle.move_waypoint_guided.side_effect=move
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        restore_search_height(e)
    assert current[2]==e.altitude


def test_rebased_plane_invalidates_old_goal_instead_of_executing_it(tmp_path):
    from test_search_entry_isolation import make_explorer
    e=make_explorer(tmp_path)
    e._travel_at_graph_height=Mock(side_effect=RuntimeError('search_height_recovery_no_vertical_progress'))
    with patch('exploration_wildos.search_height.try_rebase_search_height',return_value=True):
        assert not e._travel(np.array([5.,10.,-1.5]))
    assert e._last_travel_failure['reason']=='graph_height_rebased'
    e._travel_at_graph_height.assert_called_once()


def test_recovery_failure_carries_tracking_evidence_before_hover():
    e,current,now=setup()
    e.vehicle.height_tracking_diagnostics.return_value={'position_ned':current.tolist(),'command_z':-1.51}
    with patch('exploration_wildos.search_height.vertical_rejection',return_value='occupied'):
        with pytest.raises(RuntimeError) as failure:
            restore_search_height(e)
    assert failure.value.flight_context['height_tracking']['command_z']==-1.51


def test_graph_build_failure_rolls_back_uncommitted_plane():
    e,current,now=rebase_fixture();old=e.altitude
    e._refresh.side_effect=RuntimeError('builder failed')
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        with pytest.raises(RuntimeError,match='builder failed'):
            try_rebase_search_height(e,RuntimeError('search_height_recovery_no_vertical_progress'))
    assert e.altitude==old
    assert not getattr(e,'_height_rebase_count',0)


def test_real_exploration_loop_discards_old_plane_waypoint_without_failed_frontier(tmp_path):
    from test_search_entry_isolation import make_explorer,prepared
    from exploration_wildos.search_explore import GraphPlanner
    e=make_explorer(tmp_path)
    m,g,current,_=prepared()
    e.frontiers=m;e.exploration_planner=GraphPlanner(m)
    e._grid=lambda:g;e._initial_observation=Mock();e._checkpoint=Mock();e._guard=Mock()
    e._task_step=Mock(side_effect=[None,'rebase_test_finished'])
    e._choices=lambda grid,position,origin:m.update(grid,position,origin,0.,set())
    e._travel=Mock(return_value=False)
    e._last_travel_failure={'reason':'graph_height_rebased'}
    e.run()
    assert e.exploration_waypoints[0]['status']=='replanned'
    assert not e.failed_frontiers
    assert not any(call.args[0]=='waypoint_failed' for call in e._guard.capture_failure.call_args_list)
    e._travel.assert_called_once()
