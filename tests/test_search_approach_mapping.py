from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
from exploration_wildos.search_explore import GraphExplorer as SearchExplorer
from exploration_wildos.search_target_navigation import GraphTargetNavigator
from navigation.exploration_session import SavedMapNavigator


def test_mapping_tick_records_travel_and_updates_graph_without_motion():
    e=NS(clock=lambda:5.,deadline=10.,frontiers=NS(travel_memory=Mock()),
         vehicle=Mock(),_moving_graph_tick=Mock())
    SearchExplorer._target_mapping_tick(e)
    e.frontiers.travel_memory.record_position.assert_called_once()
    e._moving_graph_tick.assert_called_once()
    e.vehicle.move_waypoint_guided.assert_not_called()
    e.deadline=4.
    SearchExplorer._target_mapping_tick(e)
    assert e._moving_graph_tick.call_count==1


def test_target_health_ticks_mapping_after_safety_and_frame_validation():
    nav=object.__new__(GraphTargetNavigator)
    nav.arrival_review=None
    events=[]
    nav._validated_graph=Mock(side_effect=lambda:events.append('frame'))
    nav.search_graph_tick=lambda:events.append('map_update')
    with patch.object(SavedMapNavigator,'_check_health',side_effect=lambda:events.append('safety')):
        nav._check_health()
    assert events==['safety','frame','map_update']
    nav._validated_graph.side_effect=RuntimeError('frame changed')
    import pytest
    with patch.object(SavedMapNavigator,'_check_health'):
        with pytest.raises(RuntimeError,match='frame changed'):
            nav._check_health()
    assert events.count('map_update')==1


def test_automatic_approach_installs_graph_update_hook_and_saves_before_wait(tmp_path):
    from test_search_wait import interactive_task
    task,e,nav,now=interactive_task(tmp_path,['home'])
    e._target_mapping_tick=Mock()
    e._checkpoint=Mock()
    def move():
        nav.search_graph_tick()
        assert task.session.search_commands.poll.call_count==0  # no prompt before approach
    nav.run.side_effect=move
    assert task.step(e)=='operator_return_home'
    e._target_mapping_tick.assert_called_once()
    e._checkpoint.assert_called_once()
    assert e._stop_moving_graph.call_count==2  # old exploration worker, then target worker
