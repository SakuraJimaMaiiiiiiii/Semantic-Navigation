"""Offline task coordination: no flight SDK or simulator commands."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from config.semantic_navigation_config import SemanticNavigationConfig
from exploration_wildos.target_search import TargetSearchTask, localized_records
from navigation.target import SemanticTargetRequest


def record(**changes):
    return dict(runtime_instance_id='car_1', class_name='car', confidence=.9,
                observation_count=3, last_seen=10., position_world=[2., 0., -1.5],
                bbox_3d={'min': [1., -1., -2.], 'max': [3., 1., -1.]}, **changes)


def setup_task(tmp_path, records=(), confirmed=False):
    config = SemanticNavigationConfig()
    frame = SimpleNamespace(records=records, timestamp=10., object_inspection_candidates=())
    explorer = SimpleNamespace(config=config, clock=lambda: 50., started=0., deadline=100.,
        altitude=-1.5, trajectory=[], current_place='place_0000', memory=Mock(places={}),
        frontiers=SimpleNamespace(active_key=None),
        perception=Mock(semantic_snapshot=Mock(return_value=frame)),
        vehicle=Mock(get_position=Mock(return_value=np.array([0., 0., -1.5]))),
        _frame=Mock(return_value=frame), _hold_for_planning=Mock(), _check_health=Mock(),
        _stop_moving_graph=Mock(), _refresh=Mock(), _grid=Mock(),
        _checkpoint=Mock(), _motion_progress=None)
    navigator = SimpleNamespace(trajectory=[], run=Mock(),
        _navigation_grid=Mock(return_value=SimpleNamespace(approach=Mock(return_value=(0,None,[])))),
        result=dict(success=confirmed,
        visual_confirmed=confirmed, navigation_arrived=True,
        reason='visually_confirmed' if confirmed else 'verification_attempts_exhausted'))
    session = SimpleNamespace(directory=tmp_path, annotate=Mock(),
        _arguments=Mock(return_value={'config': config}), navigator_type=Mock(return_value=navigator))
    return TargetSearchTask(session, SemanticTargetRequest(class_name='vehicle')), explorer, navigator


def test_geometry_requires_finite_ordered_box():
    valid = record()
    assert localized_records([valid]) == [valid]
    for bad in ({**valid, 'position_world': [float('nan'), 0, 0]},
                {**valid, 'bbox_3d': {'min': [0, 0, 0], 'max': [0, 0, 0]}},
                {'class_name': 'car'}):
        assert localized_records([bad]) == []


def test_absence_and_image_candidate_never_navigate(tmp_path):
    task, explorer, nav = setup_task(tmp_path)
    assert task.step(explorer) is None
    assert task.state == 'not_seen'
    explorer._frame.return_value.object_inspection_candidates = ({'class_name': 'car'},)
    assert task.step(explorer) is None
    assert task.state == 'candidate'
    nav.run.assert_not_called()


def test_same_loop_handoff_shares_deadline_and_keeps_visual_result_separate(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),), True)
    assert task.step(explorer) == 'target_visually_confirmed'
    assert nav.task_deadline == explorer.deadline == 100.
    assert not nav.require_visual_confirmation
    kwargs = task.session.navigator_type.call_args.kwargs
    assert kwargs['config'].mission_timeout == 50.
    assert kwargs['config'].verification_frames >= 3
    assert kwargs['config'].max_target_attempts == 1
    assert explorer._hold_for_planning.call_count == 2
    assert task.report()['success']


def test_failed_confirmation_requires_new_evidence_and_bounded_retries(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),))
    explorer.config = replace(explorer.config, max_target_attempts=2)
    assert task.step(explorer) is None
    assert task.arrived and not task.confirmed
    explorer.clock = lambda: 80.
    assert task.step(explorer) is None
    assert nav.run.call_count == 1  # repeated frame cannot authorize another attempt
    explorer._frame.return_value.timestamp = 11.
    assert task.step(explorer) is None  # cached target in a new frame is insufficient
    explorer._frame.return_value.records[0]['last_seen'] = 11.
    assert task.step(explorer) == 'target_search_attempts_exhausted'
    assert nav.run.call_count == 2
    assert not task.report()['success']


def test_unconfirmed_arrival_is_never_success(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),))
    nav.result.update(success=True, reason='arrived_visual_unconfirmed')
    task.step(explorer)
    assert not task.confirmed


def test_invalid_and_null_target_cli(tmp_path):
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos.search_explore import parse_config
    path = tmp_path/'target.json'
    path.write_text('{"target": null}', encoding='utf-8')
    with pytest.raises(SystemExit):
        parse_config(['--target', str(path)], include_perception=True)
    path.write_text('{"target": {"class_name": "vehicle", "color": "red"}}', encoding='utf-8')
    assert parse_config(['--target', str(path)], include_perception=True)[1].target_request.color == 'red'
    path.write_text('{"target": {"color": "red"}}', encoding='utf-8')
    with pytest.raises(ValueError):
        parse_config(['--target', str(path)])


def test_scoring_expiry_duplicate_frames_and_failed_aliases():
    from exploration_wildos.task_scoring import ObservationScorer
    scorer = ObservationScorer(weight=.5, ttl=10., cooldown=10.)
    clue = record(merged_from=['car_old'])
    scorer.observe([clue], 10., 0.)
    score = scorer.score(2., [2., 0., -1.5], 0.)
    assert score['base_score'] == 2. and score['score'] == 3.
    scorer.observe([clue], 10., 9.)  # repeated publication does not renew TTL
    assert scorer.score(2., [2., 0., -1.5], 10.)['score'] == 2.
    scorer.reject(clue, 10., 10.)
    scorer.observe([{**clue, 'runtime_instance_id': 'car_old', 'last_seen': 11.}], 11., 11.)
    assert not scorer.clues
    scorer.observe([clue], 10., 21.)
    assert not scorer.clues  # cooldown expiry still requires fresh evidence
    scorer.observe([{**clue, 'last_seen': 12.}], 12., 21.)
    assert scorer.clues


def test_bonus_preserves_certified_candidate_set_and_zero_baseline():
    from test_search_entry_isolation import prepared
    from exploration_wildos.task_scoring import ObservationScorer
    manager, grid, current, choices = prepared()
    baseline = dict(manager.scores)
    manager.task_scorer = ObservationScorer(weight=0.)
    manager.task_clock = lambda: 0.
    manager.task_scorer.observe([record()], 10., 0.)
    repeated, _, _ = manager.update(grid, current, current, 0., set())
    assert [key for key, _ in repeated] == [key for key, _ in choices]
    assert all(manager.scores[k]['score'] == baseline[k]['score'] for k in baseline)
    manager.task_scorer.weight = .5
    ranked, _, _ = manager.update(grid, current, current, 0., set())
    assert {key for key, _ in ranked} == set(baseline)
    assert all(baseline[k]['score'] <= manager.scores[k]['score'] <= 1.5*baseline[k]['score']
               for k in baseline)


def test_health_failure_never_starts_approach(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),))
    explorer._check_health.side_effect = RuntimeError('map_frame_invalid')
    with pytest.raises(RuntimeError, match='map_frame_invalid'):
        task.step(explorer)
    nav.run.assert_not_called()


def test_expired_budget_never_starts_approach(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),))
    explorer.deadline = 49.
    assert task.step(explorer) == 'time_budget_exhausted'
    nav.run.assert_not_called()


def test_real_exploration_loop_completes_task_before_selecting_frontier(tmp_path):
    from test_wildos_live_explore import grid
    from test_search_entry_isolation import make_explorer
    e = make_explorer(tmp_path)
    e._initial_observation = Mock()
    e._grid = grid
    e._checkpoint = Mock()
    e._guard = Mock()
    e._choices = Mock(side_effect=AssertionError('Confirmed target must stop frontier selection'))
    task, _, nav = setup_task(tmp_path, (record(),), True)
    e.target_search = task
    e._frame = Mock(return_value=SimpleNamespace(records=(record(),), timestamp=10.,
                                                object_inspection_candidates=()))
    e.perception.semantic_snapshot.return_value = e._frame.return_value
    e.memory.observe = Mock()
    e._refresh = Mock()
    home = e.memory.home.copy()
    assert e.run()
    assert e.result['target_search']['success']
    assert not e.result['frontiers_exhausted']
    assert e.result['reason'] == 'target_visually_confirmed'
    assert nav.task_deadline == e.started + e.config.mission_timeout - e.return_time_reserve
    np.testing.assert_equal(e.memory.home, home)
    e._guard.capture_failure.assert_not_called()
    e._choices.assert_not_called()


def test_failed_approach_resumes_from_measured_position(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),))
    end = np.array([1., 0., -1.5])
    nav.run.side_effect = lambda: setattr(explorer.vehicle.get_position, 'return_value', end)
    explorer.memory.places = {'place_0000': {'position': [0, 0, -1.5]}}
    explorer.active_route = ['old route']
    explorer.frontiers.active_key = ('old frontier',)
    task.step(explorer)
    assert explorer.current_place == 'place_0001'
    args = explorer.memory.add_place.call_args.args
    assert args[0] == 'place_0001' and args[2] == 'place_0000'
    np.testing.assert_array_equal(args[1], end)
    assert explorer.active_route is None and explorer.frontiers.active_key is None


def test_next_instance_gets_chance_after_nearest_unreachable(tmp_path):
    other = {**record(), 'runtime_instance_id': 'car_2', 'position_world': [4., 0., -1.5]}
    task, explorer, nav = setup_task(tmp_path, (record(), other))
    nav.result.update(navigation_arrived=False, reason='no_reachable_saved_target')
    task.step(explorer)
    assert task.session._arguments.call_args.args[0].instance_id == 'car_1'
    explorer.clock = lambda: 80.
    explorer._frame.return_value.timestamp = 11.
    for r in explorer._frame.return_value.records:
        r['last_seen'] = 11.
    task.step(explorer)
    assert task.session._arguments.call_args.args[0].instance_id == 'car_2'


def test_live_query_drops_lost_or_invalid_geometry_but_keeps_merged_identity():
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos.search_target_navigation import GraphTargetNavigator
    nav = object.__new__(GraphTargetNavigator)
    nav.live_target_search = True
    nav.request = SemanticTargetRequest(instance_id='car_1', max_age=1.)
    nav.records = [record()]
    frame = SimpleNamespace(timestamp=10., records=(record(),))
    assert nav._query(frame, np.zeros(3))
    frame.timestamp = 12.
    assert not nav._query(frame, np.zeros(3))
    frame.records = ({**record(), 'runtime_instance_id': 'car_2', 'merged_from': ['car_1'],
                      'last_seen': 12.},)
    assert nav._query(frame, np.zeros(3))[0]['runtime_instance_id'] == 'car_2'
    frame.records = ({**frame.records[0], 'bbox_3d': None},)
    assert not nav._query(frame, np.zeros(3))
    frame.records = ()
    assert not nav._query(frame, np.zeros(3))


@pytest.mark.parametrize('mode', ['confirmed', 'frozen', 'lost', 'deadline'])
def test_real_graph_navigation_and_visual_verification_share_budget(tmp_path, mode):
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos.search_target_navigation import GraphTargetNavigator
    now = [0.]
    current = np.array([0., 0., -1.5])
    target = {**record(), 'position_world': [2., 0., -1.5],
              'bbox_3d': {'min': [1.2, -.5, -2.], 'max': [3., .5, -1.]}}
    def frame(**kwargs):
        stamp = 10. if mode == 'frozen' else 10.+int(now[0]+1e-8)
        return SimpleNamespace(timestamp=stamp, completed_at=now[0], inference_seconds=1.,
            records=() if mode == 'lost' else ({**target, 'last_seen': stamp},))
    vehicle = Mock(get_position=Mock(return_value=current))
    vehicle.wait.side_effect = lambda seconds: now.__setitem__(0, now[0]+seconds)
    world = Mock(snapshot=Mock(return_value=SimpleNamespace(timestamp=10.)))
    nav = GraphTargetNavigator(vehicle=vehicle, perception=Mock(semantic_snapshot=frame),
        local_map=world, global_map=world, local_planner=Mock(),
        config=SemanticNavigationConfig(max_target_attempts=1),
        request=SemanticTargetRequest(class_name='vehicle'), output_path=tmp_path/'nav.json',
        clock=lambda: now[0], records=[target], annotate=Mock(), graph_provider=lambda: {},
        objects_provider=lambda: [], frame_validator=Mock())
    nav.live_target_search = nav.require_visual_confirmation = True
    nav.task_deadline = 2. if mode == 'deadline' else 20.
    nav._frame = frame
    nav._align = Mock()
    nav._check_health = Mock()
    nav._navigation_grid = Mock(return_value=SimpleNamespace(
        approach=lambda r,c: (0., current, [current])))
    nav._on_choice = Mock()
    nav._publish_navigation = Mock()
    assert nav.run() == (mode == 'confirmed')
    assert nav.result['visual_confirmed'] == (mode == 'confirmed')
    assert nav.deadline == nav.task_deadline
    assert now[0] <= nav.task_deadline+.001
    if mode == 'confirmed':
        assert now[0] >= 3.  # baseline frame plus three independent new frames
    if mode == 'lost':
        assert not nav.result['navigation_arrived']
        nav._on_choice.assert_not_called()


@pytest.mark.parametrize('age', [0., 6.])
def test_live_vehicle_memory_refresh_precedes_navigation_guards(age):
    import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
    from exploration_wildos.search_target_navigation import GraphTargetNavigator
    from navigation.exploration_session import SavedMapNavigator
    from unittest.mock import patch
    nav = object.__new__(GraphTargetNavigator)
    nav.arrival_review = None
    nav.config = SemanticNavigationConfig(perception_timeout=5.)
    nav.clock = lambda: 10.
    frame = SimpleNamespace(completed_at=10.-age)
    nav.perception = Mock(semantic_snapshot=Mock(return_value=frame))
    events = []
    nav.search_memory = Mock(observe=Mock(side_effect=lambda f: events.append('live_objects')))
    nav._validated_graph = Mock(side_effect=lambda: events.append('graph_frame'))
    with patch.object(SavedMapNavigator, '_check_health', side_effect=lambda: events.append('guards')):
        nav._check_health()
    assert events == (['live_objects', 'guards', 'graph_frame'] if age == 0.
                      else ['guards', 'graph_frame'])


def test_failed_verification_frames_cannot_be_reused_for_retry(tmp_path):
    task, explorer, nav = setup_task(tmp_path, (record(),))
    def run():
        explorer._frame.return_value.timestamp = 15.
        explorer._frame.return_value.records[0]['last_seen'] = 15.
    nav.run.side_effect = run
    task.step(explorer)
    explorer.clock = lambda: 80.
    assert task.step(explorer) is None
    assert nav.run.call_count == 1
    assert task.last_attempt_stamp == 15.
