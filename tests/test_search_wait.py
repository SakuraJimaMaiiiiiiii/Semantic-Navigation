from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from test_target_driven_search import setup_task, record


def interactive_task(tmp_path, commands):
    task,e,nav=setup_task(tmp_path,(record(),))
    now=[50.]
    e.clock=lambda:now[0]
    e.vehicle.wait.side_effect=lambda seconds:now.__setitem__(0,now[0]+seconds)
    e._motion_progress=(np.zeros(3),0.)
    task.session.wait_for_commands=True
    task.session.search_commands=NS(poll=Mock(side_effect=commands))
    return task,e,nav,now


def test_found_target_automatically_approaches_then_holds(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[None,None,'home'])
    nav.result.update(success=True,visual_confirmed=True,reason='visually_confirmed')
    assert task.step(e)=='operator_return_home'
    assert now[0]>50.
    nav.run.assert_called_once()
    e._refresh.assert_called_once()
    assert task.localized and task.confirmed
    task.session.annotate.assert_called_with('car_1',state='视觉已确认：悬停等待命令')


def test_continue_explicitly_skips_current_instance(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,['continue'])
    assert task.step(e) is None
    assert 'car_1' in task.ignored
    assert task.step(e) is None
    assert task.session.search_commands.poll.call_count==1
    nav.run.assert_called_once()


def test_failed_approach_waits_instead_of_resuming_exploration(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[None,'home'])
    e._check_health.side_effect=None
    assert task.step(e)=='operator_return_home'
    nav.run.assert_called_once()
    assert not task.confirmed
    assert task.session.search_commands.poll.call_count==2


def test_new_target_uses_same_flight_and_original_deadline(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,['red vehicle'])
    detector=NS()
    task.session.runtime=NS(detection_worker=NS(detector=detector))
    deadline=e.deadline
    assert task.step(e) is None
    assert task.request.color=='red'
    assert detector.pending_request==task.request
    assert e.deadline==deadline
    assert e.frontiers.task_scorer is task.scorer
    nav.run.assert_called_once()


def test_wait_budget_keeps_return_reserve(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[])
    task.session.search_commands.poll=Mock(return_value=None)
    e.deadline=50.3
    assert task.step(e)=='time_budget_exhausted'
    assert now[0]<=50.401
    nav.run.assert_called_once()


def test_health_failure_during_wait_propagates_to_existing_recovery(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[None])
    def fail_during_wait():
        e._check_health.side_effect=RuntimeError('semantic_local_map_stale')
    nav.run.side_effect=fail_during_wait
    with pytest.raises(RuntimeError,match='semantic_local_map_stale'):
        task.step(e)
    nav.run.assert_called_once()
    assert not task.waiting_for_command


def test_command_reader_only_queues_and_does_not_fly():
    from exploration_wildos.search_wait import SearchCommands
    lines=iter(['approach','home'])
    commands=SearchCommands(reader=lambda prompt:next(lines))
    commands._read()
    assert commands.commands.get_nowait()=='approach'
    assert commands.commands.get_nowait()=='home'


def test_real_explorer_does_not_select_frontier_after_match(tmp_path):
    from test_search_entry_isolation import make_explorer
    from test_wildos_live_explore import grid
    e=make_explorer(tmp_path)
    e._initial_observation=Mock()
    e._grid=grid
    e._checkpoint=Mock()
    e._guard=Mock()
    e._refresh=Mock()
    e._choices=Mock(side_effect=AssertionError('No exploration while waiting'))
    task,_,nav=setup_task(tmp_path,(record(),))
    task.session.wait_for_commands=True
    task.session.search_commands=NS(poll=Mock(side_effect=[None,'home']))
    e.target_search=task
    frame=NS(records=(record(),),timestamp=10.,object_inspection_candidates=())
    e._frame=Mock(return_value=frame)
    e.perception.semantic_snapshot.return_value=frame
    e.memory.observe=Mock()
    e.run()
    assert e.result['reason']=='operator_return_home'
    assert e.result['target_search']['localized']
    assert not e.result['target_search']['visual_confirmed']
    e._choices.assert_not_called()
    nav.run.assert_called_once()


def test_image_only_detection_does_not_start_uncertified_approach(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[])
    e._frame.return_value=NS(records=(),timestamp=11.,object_inspection_candidates=({'class_name':'car'},))
    assert task.step(e) is None
    task.session.search_commands.poll.assert_not_called()
    nav.run.assert_not_called()


def test_wait_disables_exploration_no_motion_watchdog(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[])
    def poll():
        assert e._motion_progress is None
        return 'home'
    task.session.search_commands.poll=Mock(side_effect=poll)
    assert task.step(e)=='operator_return_home'
