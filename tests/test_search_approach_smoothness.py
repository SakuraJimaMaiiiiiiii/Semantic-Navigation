"""Regress unnecessary inspection detours, micro-waypoints and view changes."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from test_search_motion import target_nav
from test_search_entry_isolation import make_explorer
from test_saved_visual_verification import setup as visual_setup
from config.semantic_navigation_config import SemanticNavigationConfig
from navigation.target import SemanticTargetRequest
from navigation.search_visual_verification import verify_saved_target
from navigation.exploration_session import SavedMapNavigator
from exploration_wildos.search_target_navigation import GraphTargetNavigator


def test_search_defers_model_completion_for_all_objects_including_target(tmp_path):
    e = make_explorer(tmp_path)
    e.target_search = NS(request=SemanticTargetRequest(class_name='vehicle', color='red'),
                         ignored=set(), expansion=None)
    assert not e._inspection_relevant(dict(runtime_instance_id='column_01', class_name='column'))
    assert not e._inspection_relevant(dict(runtime_instance_id='vehicle_01', class_name='car', color='black'))
    assert not e._inspection_relevant(dict(runtime_instance_id='vehicle_02', class_name='car', color='red'))
    assert not e._inspection_relevant(dict(runtime_instance_id='vehicle_03', class_name='car', color='unknown'))
    e.target_search.request=SemanticTargetRequest(class_name='vehicle',near_instance_id='column_01')
    assert not e._inspection_relevant(dict(runtime_instance_id='column_01', class_name='column'))
    e.target_search.ignored.add('vehicle_02')
    assert not e._inspection_relevant(dict(runtime_instance_id='vehicle_02', class_name='car', color='red'))
    e.target_search = None
    assert e._inspection_relevant(dict(runtime_instance_id='column_01', class_name='column'))


def test_reached_tiny_connector_does_not_stop_again(tmp_path):
    points = np.array([[0., 0., -1.5], [.02, 0., -1.5], [2., 0., -1.5]])
    nav = target_nav(tmp_path, points)
    nav._event = Mock()
    assert nav._move(points)
    assert nav._move_segment.call_count == 1
    assert nav._navigation_state['skipped_reached_nodes'] == 1
    assert nav._move_segment.call_args.kwargs['flowing'] is False  # final still stops


def test_tiny_connector_is_not_skipped_across_unknown_body_volume(tmp_path):
    points = np.array([[0., 0., -1.5], [.02, 0., -1.5], [2., 0., -1.5]])
    nav = target_nav(tmp_path, points)
    nav._event = Mock()
    nav.vehicle.get_euler.return_value = np.zeros(3)
    with patch('navigation.route.execution_segment_free', return_value=False):
        assert nav._move(points)
    assert nav._move_segment.call_count == 2
    assert nav._navigation_state['skipped_reached_nodes'] == 0


def test_residual_motion_does_not_bypass_a_tiny_sharp_turn(tmp_path):
    points = np.array([[0., 0., -1.5], [.02, 0., -1.5], [0., 2., -1.5]])
    nav = target_nav(tmp_path, points)
    nav.vehicle.get_velocity.return_value = np.array([.2, 0., 0.])
    nav.vehicle.get_euler.return_value = np.zeros(3)
    assert nav._move(points)
    assert nav._move_segment.call_count == 2
    assert nav._move_segment.call_args_list[0].kwargs['flowing'] is False
    assert nav._navigation_state['skipped_reached_nodes'] == 0


def test_one_graph_edge_keeps_one_heading_across_short_control_targets(tmp_path):
    points = np.array([[0., 0., -1.5], [3.2, 0., -1.5]])
    nav = target_nav(tmp_path, points)
    nav._move_segment = GraphTargetNavigator._move_segment.__get__(nav)
    nav._sample_position = Mock()
    nav.clock, nav.deadline = lambda: 1., 100.
    current = points[0].copy()
    nav.vehicle.get_position.side_effect = lambda: current.copy()
    def move(goal, **kwargs):
        current[:] = goal
        if kwargs['pass_through']:
            current[1] += .03
    nav.vehicle.move_waypoint_guided.side_effect = move
    assert nav._move(points)
    calls = nav.vehicle.move_waypoint_guided.call_args_list
    assert len(calls) == 3
    assert all(call.kwargs['yaw'] == 0. and not call.kwargs['face_direction'] for call in calls)
    assert calls[-1].kwargs['pass_through'] is False


def test_already_aligned_view_has_no_extra_yaw_settling_wait():
    nav = object.__new__(GraphTargetNavigator)
    nav._check_health, nav._event = Mock(), Mock()
    nav.vehicle = Mock(get_euler=Mock(return_value=np.array([0., 0., np.deg2rad(179.)])))
    with patch.object(SavedMapNavigator, '_align') as align:
        nav._align(np.deg2rad(-178.))  # wraparound: only 3 degrees
        align.assert_not_called()
        nav._align(np.deg2rad(-150.))
        align.assert_called_once()
    nav._check_health.assert_called()


def test_visible_but_semantically_uncertain_target_does_not_trigger_blind_sweep():
    nav, record, goal, now = visual_setup(period=1., matches=False)
    assert verify_saved_target(nav, record, goal) is None
    assert nav._align.call_count == 1
    details = nav._event.call_args.kwargs
    assert details['visible_unconfirmed_frames'] >= 3
    assert details['reason'] == 'target_semantics_not_confirmed'
    assert details['accepted_frames'] == 0


def test_truly_missing_target_keeps_bounded_reacquisition_views():
    nav, record, goal, now = visual_setup(period=1., matches=False)
    frame = nav._frame
    def absent(**kwargs):
        result = frame(**kwargs)
        result.records = []
        return result
    nav._frame = absent
    assert verify_saved_target(nav, record, goal) is None
    assert nav._align.call_count == 3
    assert nav._event.call_args.kwargs['reason'] == 'target_not_reobserved'


def run_setup(tmp_path, completed):
    current, goal, now = np.array([0., 0., -1.5]), np.array([2., 0., -1.5]), [1.]
    record = dict(runtime_instance_id='vehicle_05', class_name='car', position_world=[3., 0., -1.5])
    snapshot = NS(timestamp=1.)
    frame = NS(timestamp=1., completed_at=1., inference_seconds=1., records=[record])
    vehicle = Mock(get_position=Mock(side_effect=lambda: current.copy()))
    nav = GraphTargetNavigator(vehicle=vehicle, perception=Mock(semantic_snapshot=Mock(return_value=frame)),
        local_map=Mock(snapshot=Mock(return_value=snapshot)), global_map=NS(snapshot=lambda: snapshot, revision=0),
        local_planner=NS(config=NS()), config=SemanticNavigationConfig(),
        request=SemanticTargetRequest(class_name='vehicle'), output_path=tmp_path/'run.json',
        records=[record], annotate=Mock(), graph_provider=Mock(), objects_provider=lambda: [],
        frame_validator=Mock(), clock=lambda: now[0])
    nav._check_health, nav._restore_graph_height, nav._publish_navigation = Mock(), Mock(), Mock()
    nav._frame = Mock(return_value=frame)
    nav._query = Mock(return_value=[record])
    nav._on_choice = Mock()
    path = [current.copy(), goal.copy()]
    approach = Mock(return_value=(2., goal, path))
    nav._navigation_grid = Mock(return_value=NS(approach=approach))
    nav._verify = Mock(return_value=record)
    def move(points):
        current[:] = goal
        if not completed:
            now[0] = 1000.
        return completed
    nav._move = Mock(side_effect=move)
    return nav, approach


def test_completed_approach_verifies_without_another_route_selection(tmp_path):
    nav, approach = run_setup(tmp_path, True)
    assert nav.run()
    approach.assert_called_once()
    nav._move.assert_called_once()
    nav._verify.assert_called_once()
    assert nav.result['navigation_arrived'] and nav.result['visual_confirmed']


def test_interrupted_approach_does_not_skip_to_verification(tmp_path):
    nav, approach = run_setup(tmp_path, False)
    assert not nav.run()
    nav._verify.assert_not_called()
    assert not nav.result['navigation_arrived']
