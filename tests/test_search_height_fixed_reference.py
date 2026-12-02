"""Measured height recovery after a stalled waypoint, with live corridor vetoes."""
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_search_height import setup
from exploration_wildos.search_height import restore_search_height


def stalled_waypoint(e, now):
    def move(target, **kwargs):
        e.vehicle.waypoint_control_state={'plan_status':'clear','command_ned':target.tolist()}
        kwargs['local_planner'].check_execution_health()
        now[0]+=8.1
        kwargs['local_planner'].check_execution_health()
    e.vehicle.move_waypoint_guided.side_effect=move


def test_fixed_position_retry_recovers_without_changing_graph_plane():
    e,current,now=setup()
    stalled_waypoint(e,now)
    altitude=e.altitude
    xy=current[:2].copy()
    commands=[]
    def follow(reference,yaw):
        commands.append((now[0],reference.copy()))
        current[:]=reference
    e.vehicle.send_position.side_effect=follow
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        restore_search_height(e)
    assert abs(current[2]-altitude)<=.03
    assert e.altitude==altitude
    assert 8.1<now[0]<12.
    assert len(commands)>5
    for stamp,reference in commands:
        np.testing.assert_array_equal(reference[:2],xy)
    for (t1,a),(t2,b) in zip(commands,commands[1:]):
        assert 0<=b[2]-a[2]<=.12*(t2-t1)+1e-9
    e.vehicle.move_waypoint_guided.assert_called_once()
    e.vehicle.send_velocity.assert_not_called()
    assert e._motion_progress is not None


@pytest.mark.parametrize('hazard',['obstacle','frame','lateral'])
def test_new_hazard_stops_fixed_reference_before_next_command(hazard):
    e,current,now=setup()
    e.global_map=Mock(revision=0)
    stalled_waypoint(e,now)
    count=[0]
    def send(reference,yaw):
        count[0]+=1
        if count[0]==2:
            if hazard=='frame':e.global_map.revision=1
            if hazard=='lateral':current[0]+=.06
    e.vehicle.send_position.side_effect=send
    def corridor(*args):
        return 'occupied body' if hazard=='obstacle' and count[0]>=2 else None
    reason='map_frame_changed' if hazard=='frame' else 'unsafe'
    with patch('exploration_wildos.search_height.vertical_rejection',side_effect=corridor):
        with pytest.raises(RuntimeError,match=reason):
            restore_search_height(e)
    assert count[0]==2
    e.vehicle.hover.assert_called()
    e.vehicle.send_velocity.assert_not_called()


def test_unresponsive_height_still_fails_with_bounded_retry_and_prehover_evidence():
    e,current,now=setup()
    stalled_waypoint(e,now)
    def tracking():
        return {'sdk_position_setpoint_ned':e.vehicle.waypoint_control_state['command_ned'][:]}
    e.vehicle.height_tracking_diagnostics.side_effect=tracking
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        with pytest.raises(RuntimeError,match='no_vertical_progress') as failure:
            restore_search_height(e)
    assert now[0]<17.
    context=failure.value.flight_context
    assert context['recovery_method']=='fixed_position_reference_retry'
    assert context['controller']['status']=='height_recovery_fixed_reference'
    assert context['height_tracking']['sdk_position_setpoint_ned'][2]==e.altitude
    assert context['first_attempt']['evidence']['controller']['command_ned'][2]==e.altitude
    assert abs(current[2]-e.altitude)>.03
    e.vehicle.move_waypoint_guided.assert_called_once()


def test_shared_deadline_limits_retry_instead_of_extending_mission():
    e,current,now=setup()
    stalled_waypoint(e,now)
    e.deadline=9.
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        with pytest.raises(RuntimeError,match='timeout'):
            restore_search_height(e)
    assert now[0]<=9.001
    assert e.deadline==9.
    e.vehicle.hover.assert_called()


def test_wrong_direction_motion_never_counts_as_vertical_progress():
    e,current,now=setup()
    stalled_waypoint(e,now)
    e.vehicle.send_position.side_effect=lambda *args:current.__setitem__(2,current[2]-.0002)
    with patch('exploration_wildos.search_height.vertical_rejection',return_value=None):
        with pytest.raises(RuntimeError,match='no_vertical_progress'):
            restore_search_height(e)
    assert now[0]<17.
    assert current[2]<-1.68
