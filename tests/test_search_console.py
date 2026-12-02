from types import SimpleNamespace as NS
import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
from exploration_wildos.search_target_navigation import GraphTargetNavigator
from exploration_wildos.search_explore import GraphExplorer as SearchExplorer


def test_search_route_and_approach_are_saved_without_console_dictionaries(capsys):
    nav=NS(state=None, events=[], clock=lambda:2., started=0.)
    route=dict(node_path=['nav:168','nav:121'], length_m=9.64,
        points_ned=[[1,2,-1.5],[3,4,-1.5]],target_id='vehicle_01')
    for state,details in [('WILDOS_TARGET_GRAPH_ROUTE',route),
                          ('APPROACH',dict(target_id='vehicle_01',goal_ned=[3,4,-1.5])),
                          ('VERIFY',dict(target_id='vehicle_01')),
                          ('SUCCEEDED',dict(target_id='vehicle_01'))]:
        GraphTargetNavigator._event(nav,state,**details)
    assert capsys.readouterr().out==''
    assert nav.events[0]['node_path']==route['node_path']
    assert nav.events[0]['points_ned']==route['points_ned']
    assert nav.events[1]['goal_ned']==[3,4,-1.5]
    assert nav.state=='SUCCEEDED'


def test_search_failure_prints_short_reason_and_keeps_details(capsys):
    nav=NS(state=None,events=[],clock=lambda:2.,started=0.)
    GraphTargetNavigator._event(nav,'FAILED',reason='verification_attempts_exhausted',
                               exception_type='RuntimeError',points_ned=[[1,2,3]])
    output=capsys.readouterr().out
    assert 'verification_attempts_exhausted' in output
    assert 'points_ned' not in output and '{' not in output
    assert nav.events[0]['exception_type']=='RuntimeError'


def test_search_graph_updates_stay_in_report_only(capsys):
    nav=NS(state=None,events=[],clock=lambda:5.,started=1.)
    details=dict(update=87,nodes=155,retired_nodes=1,archived_regions=38,
                 preparation_seconds=1.563)
    states=('WILDOS_GRAPH_UPDATED_IN_MOTION','WILDOS_GRAPH_UPDATED','WILDOS_DEPARTURE_TURN',
            'WILDOS_GRAPH_BUILD_STARTED','WILDOS_GRAPH_BUILD_FINISHED',
            'WILDOS_REACHED_CONNECTOR_SKIPPED')
    for event in states:
        SearchExplorer._event(nav,event,**details)
    assert capsys.readouterr().out==''
    assert len(nav.events)==len(states)
    assert nav.events[0]==dict(elapsed=4.,state='WILDOS_GRAPH_UPDATED_IN_MOTION',**details)


def test_search_revision_messages_hidden_without_hiding_safety_errors(capsys):
    from exploration_wildos.search_console import filter_revision_messages
    import sys
    original=sys.stdout
    with filter_revision_messages():
        print('--- 位置航点控制：map_revision_changed；目标NED=[1,2,3] ----')
        print('--- 位置航点控制：map_revision_changed；目标NED=[2,3,4] ----')
        print('--- 位置航点控制：blocked；目标NED=[1,2,3] ----')
        print('视觉已确认：悬停等待命令')
        print('map_revision_changed remains in the report')
        print('safety error',file=sys.stderr)
    assert sys.stdout is original
    output=capsys.readouterr()
    assert '位置航点控制：map_revision_changed' not in output.out
    assert '位置航点控制：blocked' in output.out
    assert '视觉已确认' in output.out
    assert 'map_revision_changed remains in the report' in output.out
    assert output.err=='safety error\n'


def test_revision_filter_restores_console_after_exception():
    import sys
    import pytest
    from exploration_wildos.search_console import filter_revision_messages
    original=sys.stdout
    with pytest.raises(RuntimeError):
        with filter_revision_messages():
            raise RuntimeError('failed')
    assert sys.stdout is original


def test_search_progress_shows_phases_instead_of_repeated_planner_details():
    import io
    from exploration_wildos.search_console import SearchProgress
    stream=io.StringIO()
    progress=SearchProgress(stream)
    progress.set_phase('寻找中')
    for status in ('position_waypoint','map_revision_changed','waiting_for_plan','route_clear'):
        progress.update(status)
        progress.finish()
    progress.set_phase('正在接近：vehicle_04')
    progress.update('map_revision_changed')
    progress.set_phase('已经到达，正在视觉确认')
    progress.set_phase('已经到达：vehicle_04（视觉已确认），等待命令')
    progress.update('route_clear')
    assert stream.getvalue().splitlines()==['寻找中','正在接近：vehicle_04',
        '已经到达，正在视觉确认','已经到达：vehicle_04（视觉已确认），等待命令']


def test_failed_approach_does_not_display_arrived(tmp_path,capsys):
    from test_search_wait import interactive_task
    task,e,nav,now=interactive_task(tmp_path,['home'])
    nav.result.update(navigation_arrived=False)
    task.step(e)
    output=capsys.readouterr().out
    assert '未能到达：car_1，等待命令' in output
    assert '已经到达' not in output


def test_arrival_label_does_not_claim_visual_confirmation(tmp_path,capsys):
    from test_search_wait import interactive_task
    task,e,nav,now=interactive_task(tmp_path,['home'])
    task.step(e)
    output=capsys.readouterr().out
    assert '已经到达：car_1（视觉未确认），等待命令' in output
