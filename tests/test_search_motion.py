"""Offline safety and handoff checks for the separate search execution path."""
import copy
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_search_entry_isolation import prepared, make_explorer
from test_wildos_live_explore import grid
from config.semantic_navigation_config import SemanticNavigationConfig
from exploration_wildos.search_motion import (straight_continuation, reusable_route,
                                               RoutePreparation)
from exploration_wildos.search_target_navigation import GraphTargetNavigator
from exploration_wildos.vehicle_motion import VehiclePlanningMap
from navigation.search_diagnostics import SearchFlightGuard
from planner.local_avoidance_planner import LocalPlan


def local():
    return NS(resolution=.25, origin_ned=np.array([-10., -10., -5.]),
              states=np.zeros((80, 80, 24), dtype=np.int8),
              observed=np.ones((80, 80, 24), dtype=bool), timestamp=10.)


def mark(snapshot, point, value):
    cell = np.floor((np.asarray(point)-snapshot.origin_ned)/snapshot.resolution).astype(int)
    snapshot.states[tuple(cell)] = value


def test_flow_only_for_fresh_level_straight_corridor():
    g, snapshot = grid(), local()
    a, b, c = np.array([[0., 0., -1.5], [1., 0., -1.5], [2., 0., -1.5]])
    assert straight_continuation(g, a, b, c, snapshot, g.config)
    for following in ([1., 1., -1.5], [0., 0., -1.5], [2., 0., -1.44]):
        assert not straight_continuation(g, a, b, following, snapshot, g.config)
    assert not straight_continuation(g, a+[0, 0, .06], b, c, snapshot, g.config)
    assert not straight_continuation(g, a, b, c, None, g.config)
    for value in (1, -1):  # fresh hit or observed ambiguity
        snapshot = local()
        mark(snapshot, [1.5, 0., -1.5], value)
        assert not straight_continuation(g, a, b, c, snapshot, g.config)
    unknown = grid()
    unknown.free.discard(unknown.cell(c))
    assert not straight_continuation(unknown, a, b, c, local(), g.config)


def test_moderate_turn_and_small_height_drift_can_flow_with_real_clearance():
    g, snapshot = grid(), local()
    a, b = np.array([0., 0., -1.465]), np.array([1., 0., -1.5])
    following = b+np.array([np.cos(np.deg2rad(22.)), np.sin(np.deg2rad(22.)), 0.])
    assert straight_continuation(g, a, b, following, snapshot, g.config)
    sharp = b+np.array([np.cos(np.deg2rad(30.)), np.sin(np.deg2rad(30.)), 0.])
    assert not straight_continuation(g, a, b, sharp, snapshot, g.config)
    mark(snapshot, [1.5, .2, -1.5], 1)
    assert not straight_continuation(g, a, b, following, snapshot, g.config)


def test_reuse_does_not_search_again_and_rejects_changed_geometry():
    m, g, current, choices = prepared()
    key, goal = choices[0]
    chain, points = m.path_chains[key], m.paths[key]
    stable = f'nav:{key[0]}'
    with patch.object(m, 'routes', side_effect=AssertionError('unexpected solve')):
        result = reusable_route(m, g, current, goal, stable, points, chain)
    assert result is not None
    blocked = grid(occupied=[g.cell(goal)])
    assert reusable_route(m, blocked, current, goal, stable, points, chain) is None
    graph = copy.deepcopy(m.graph)
    m.graph['nodes'] = [node for node in m.graph['nodes'] if node['stable_id'] != stable]
    assert reusable_route(m, g, current, goal, stable, points, chain) is None
    m.graph = graph
    m.graph['nodes'][next(i for i, n in enumerate(graph['nodes']) if n['stable_id'] == stable)]['position_ned'][0] += .1
    assert reusable_route(m, g, current, goal, stable, points, chain) is None


def test_background_preparation_owns_private_snapshot_and_is_bounded():
    m, g, current, choices = prepared()
    key, goal = choices[0]
    original = copy.deepcopy(m.graph)
    worker = RoutePreparation()
    started, release = threading.Event(), threading.Event()
    compute = worker._prepare
    def wait_then_compute(*args):
        started.set()
        assert release.wait(2.)
        return compute(*args)
    try:
        with patch.object(worker, '_prepare', side_effect=wait_then_compute):
            assert worker.submit('frame1', m, g, current, goal, f'nav:{key[0]}')
            assert started.wait(2.)
            assert worker.ready('frame1') is None  # never wait on the flight thread
            assert not worker.submit('frame2', m, g, current, goal, f'nav:{key[0]}')
            g.free.clear()  # cannot mutate the worker's grid
            release.set()
            worker.future.result(timeout=2.)
        result = worker.ready('frame1')
        assert result is not None and result[0] is not None
        assert worker.ready('frame2') is None  # late result cannot cross its key
        assert m.graph == original  # background robot attachment is private
    finally:
        release.set()
        worker.close()


def test_explorer_reuses_selected_path_before_held_planning(tmp_path):
    e = make_explorer(tmp_path)
    e.frontiers, g, current, choices = prepared()
    key, goal = choices[0]
    e.frontiers.active_key = key
    e._graph_travel = True
    e._committed_node = f'nav:{key[0]}'
    e._committed_epoch = e.frontiers.epoch_number
    e._committed_revision = 0
    e._refresh = Mock(side_effect=AssertionError('unexpected rebuild'))
    assert e._graph_path(g, current, goal) is not None
    e._hold_for_planning.assert_not_called()
    e._committed_epoch += 1
    assert e._reuse_graph_path(g, current, goal) is None
    e._committed_epoch -= 1
    e.global_map.revision = 1
    assert e._reuse_graph_path(g, current, goal) is None


def guard_setup():
    snapshot, g = local(), grid()
    nav = NS(altitude=-1.5, config=SemanticNavigationConfig(), _check_maps=Mock(),
             vehicle=Mock(), local_map=NS(execution_snapshot=snapshot),
             local_planner=NS(config=NS(emergency_stop_distance=.6, replan_rate=5., cruise_max_speed=.6)))
    nav.vehicle.get_velocity.return_value = np.zeros(3)
    nav.vehicle.config = NS(guided_max_horizontal_acceleration=.3, guided_update_rate=20.)
    objects = []
    raw = NS(revision=7)
    nav.global_map = VehiclePlanningMap(raw, lambda: objects, nav)
    guard = SearchFlightGuard(nav)
    guard._forward_clearance = Mock(return_value=5.)
    current, target = np.array([0., 0., -1.5]), np.array([2., 0., -1.5])
    plan = LocalPlan('route_clear', target, np.vstack((current, target)), .4)
    certificate = (g, nav.global_map.revision, None, {})
    return nav, guard, current, plan, certificate, objects


def test_bbox_refinement_reuses_clear_certificate_but_new_vehicle_vetoes():
    nav, guard, current, plan, cert, objects = guard_setup()
    objects.append(dict(id='vehicle_02', bbox_3d={'min': [4., 4., -3.], 'max': [5., 5., 0.]}))
    assert guard.revalidate_plan(plan, current, certificate=cert).can_move
    assert guard.certificate_reuses == 1
    assert guard.retarget_clear_plan(plan, current, [3., 0., -1.5], cert) is not None
    objects[0]['bbox_3d'] = {'min': [.7, -.2, -3.], 'max': [1.3, .2, 0.]}
    assert guard.revalidate_plan(plan, current, certificate=cert).status == 'semantic_vehicle_blocked'
    assert cert[1] == (7, ())  # never mutate a published certificate


def test_small_drift_still_checks_full_body_and_height_hysteresis():
    nav, guard, current, plan, cert, _ = guard_setup()
    current[2] += .04
    assert guard.revalidate_plan(plan, current, certificate=cert).status == 'route_clear'
    mark(nav.local_map.execution_snapshot, [1., 0., -1.5], -1)
    assert not guard.revalidate_plan(plan, current, certificate=cert).can_move
    guard._recovering_height = True
    assert guard._height_needs_recovery(current, cert[0])
    current[2] = nav.altitude+.025
    assert not guard._height_needs_recovery(current, cert[0])
    fine = NS(altitude=nav.altitude, resolution=.1)
    guard._recovering_height = False
    current[2] = nav.altitude+.04
    assert guard._height_needs_recovery(current, fine)


@pytest.mark.parametrize('failure', ['frame', 'hit', 'unknown', 'height', 'front_depth'])
def test_certificate_reuse_keeps_all_existing_stop_conditions(failure):
    nav, guard, current, plan, cert, objects = guard_setup()
    objects.append(dict(id='far', bbox_3d={'min': [4., 4., -3.], 'max': [5., 5., 0.]}))
    if failure == 'frame':
        nav.global_map.source.revision += 1
    elif failure in ('hit', 'unknown'):
        mark(nav.local_map.execution_snapshot, [1., 0., -1.5], 1 if failure == 'hit' else -1)
    elif failure == 'height':
        current[2] += .07
    else:
        guard._forward_clearance.return_value = .2
    result = guard.revalidate_plan(plan, current, certificate=cert)
    if failure == 'height':
        assert result.status == 'height_recovery'
        np.testing.assert_array_equal(result.local_target_ned[:2], current[:2])
    else:
        assert not result.can_move


def test_new_obstacle_in_braking_extension_stops_before_short_waypoint():
    nav, guard, current, plan, cert, _ = guard_setup()
    nav.vehicle.get_velocity.return_value = np.array([.6, 0., 0.])
    plan = LocalPlan('route_clear', np.array([.1, 0., -1.5]),
                     np.vstack((current, [.1, 0., -1.5])), .4)
    mark(nav.local_map.execution_snapshot, [.8, 0., -1.5], 1)
    result = guard.revalidate_plan(plan, current, certificate=cert)
    assert result.status == 'braking_corridor_blocked'


def target_nav(tmp_path, points):
    nav = object.__new__(GraphTargetNavigator)
    nav.vehicle = Mock()
    current = points[0].copy()
    nav.vehicle.get_position.side_effect = lambda: current.copy()
    nav.vehicle.get_velocity.return_value = np.zeros(3)
    nav._event = Mock()
    nav.clock = lambda: 1.
    nav._check_health = Mock()
    nav._navigation_grid = Mock(return_value=grid())
    nav.global_map = NS(source=NS(revision=0))
    nav.config = SemanticNavigationConfig()
    nav.local_map = NS(execution_snapshot=local())
    nav._navigation_state = {}
    nav._publish_navigation = Mock()
    nav._guard = NS(certificate_reuses=0)
    nav.output_path = tmp_path/'target.json'
    def move(path, **kwargs):
        current[:] = path[-1]
        return False
    nav._move_segment = Mock(side_effect=move)
    return nav


def test_target_flows_straight_node_but_stops_at_corner_and_final(tmp_path):
    points = np.array([[0., 0., -1.5], [1., 0., -1.5], [2., 0., -1.5], [2., 1., -1.5]])
    nav = target_nav(tmp_path, points)
    nav._move(points)
    assert [c.kwargs['flowing'] for c in nav._move_segment.call_args_list] == [True, False, False]


def test_target_frame_change_or_new_obstacle_hovers_before_next_leg(tmp_path):
    points = np.array([[0., 0., -1.5], [1., 0., -1.5], [2., 0., -1.5]])
    nav = target_nav(tmp_path, points)
    def move(path, **kwargs):
        nav.global_map.source.revision += 1
        return False
    nav._move_segment.side_effect = move
    nav._move(points)
    assert nav._move_segment.call_count == 1
    nav.vehicle.hover.assert_called_once()
    nav = target_nav(tmp_path, points)
    nav._navigation_grid.return_value = grid(occupied=[(1, 0)])
    nav._move(points)
    nav._move_segment.assert_not_called()
    nav.vehicle.hover.assert_called_once()
