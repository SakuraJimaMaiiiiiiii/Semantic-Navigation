"""A partial vehicle model must not add W006/W007 before target arrival."""
import copy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_search_entry_isolation import make_explorer
from test_target_driven_search import setup_task, record
from navigation.target import SemanticTargetRequest


@pytest.mark.parametrize('reachable', [True, False])
def test_frontier_arrival_hands_back_to_search_without_model_detours(tmp_path, reachable):
    e=make_explorer(tmp_path)
    target=record(color='red', color_confidence=.875, position_status='partial_surface',
                  position_covariance=np.eye(3).tolist(), connection_targets=[])
    task,_,nav=setup_task(tmp_path,(target,))
    task.request=SemanticTargetRequest(class_name='vehicle', color='red')
    e.target_search=task
    frame=NS(timestamp=10.,records=[target],object_inspection_candidates=[target])
    e._frame=Mock(return_value=frame)
    e.perception.semantic_snapshot.return_value=frame
    e._record_coverage,e._checkpoint,e._refresh=Mock(),Mock(),Mock()
    e._stop_moving_graph=Mock()
    e._grid=Mock()
    e.started,e.deadline,e.altitude=0.,100.,-1.5
    e.memory.add_place('place_0000',[0.,0.,-1.5])
    e.current_place='place_0000'
    e.memory.observe=Mock()
    e.exploration_waypoints=[dict(number=5,source='wildos_frontier_node',status='arrived')]
    before=copy.deepcopy(target)
    nav.result.update(success=True, navigation_arrived=True,
                      reason='arrived_visual_unconfirmed',visual_confirmed=False)
    if not reachable:
        nav._navigation_grid.return_value.approach.return_value=None

    with patch('navigation.vehicle_inspection.observation_route',
               side_effect=AssertionError('model completion must not own search motion')):
        e._observe_arrival()  # Real W005 arrival path, including inspection selection.
        reason=e._task_step()  # The following owning-loop task decision.

    assert target==before  # Partial model and its uncertainty have not been erased.
    assert frame.object_inspection_candidates==[target]
    assert [w['number'] for w in e.exploration_waypoints]==[5]
    assert not e._inspected_vehicle_ids
    if reachable:
        assert reason=='target_arrived'
        nav.run.assert_called_once_with()
        e.memory.observe.assert_called_once_with(frame)
        assert task.arrival_success
    else:
        assert reason is None
        nav.run.assert_not_called()
        assert task.expansion.active
        assert e.frontiers.target_expansion is task.expansion
    assert task.report()['model_completion_policy']=='passive_mapping_defer_active_inspection'


def test_deferred_model_views_do_not_resume_automatically_after_arrival(tmp_path):
    e=make_explorer(tmp_path)
    e.target_search=NS(arrival_success=True, waiting_for_command=True)
    assert not e._inspection_relevant(record(color='red'))
    e.target_search=None
    assert e._inspection_relevant(record(color='red'))
