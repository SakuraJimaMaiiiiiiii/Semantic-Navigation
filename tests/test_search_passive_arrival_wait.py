"""Arrival returns control immediately; slow fresh images never block commands."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import json

import numpy as np

from test_search_wait import interactive_task
from test_search_approach_smoothness import run_setup
from test_search_arrival_visual import packet, target
from exploration_wildos.search_arrival_visual import ArrivalVisualReview
from exploration_wildos.search_target_navigation import GraphTargetNavigator
from navigation.target import SemanticTargetRequest


def test_live_navigator_schedules_passive_review_without_eight_second_wait(tmp_path):
    nav,_=run_setup(tmp_path,True)
    review=ArrivalVisualReview(NS(review_snapshots=lambda *args:[]),
        SemanticTargetRequest(class_name='vehicle',color='red'),target())
    nav.arrival_review=review
    nav.live_target_search=True
    nav.require_visual_confirmation=False
    nav._verify=GraphTargetNavigator._verify.__get__(nav)
    nav.vehicle.wait=Mock(side_effect=AssertionError('must return directly to command loop'))
    with patch('exploration_wildos.search_target_navigation.time.time',return_value=100.):
        assert nav.run()
    assert review.arrival_stamp==100.
    assert nav.result['navigation_arrived'] and nav.result['visual_review_pending']
    assert not nav.result['visual_confirmed'] and not nav.result['identity_confirmed']


def setup_passive(tmp_path):
    task,e,nav,now=interactive_task(tmp_path,[])
    task.request=SemanticTargetRequest(class_name='vehicle',color='red')
    selected=target();selected['last_seen']=50.
    frame=NS(records=[selected],timestamp=50.,object_inspection_candidates=[])
    e._frame.return_value=frame
    e.perception.semantic_snapshot.return_value=frame
    e.vehicle.get_velocity.return_value=np.zeros(3)
    position=e.vehicle.get_position.return_value.copy()
    packets=[]
    task.session.visual_candidates=NS(review_enabled=True,recent_snapshots=lambda:packets[:],
        review_snapshots=lambda after, not_before:[
            p for p in packets if p['timestamp']>after and p['timestamp']>=not_before])
    nav.result.update(success=True,navigation_arrived=True,visual_confirmed=False,
                      reason='arrived_visual_unconfirmed')
    nav.run.side_effect=lambda:nav.arrival_review.arrive(position,50.)
    return task,e,nav,now,packets,position


def test_slow_images_review_after_eight_seconds_without_motion_or_command_block(tmp_path,capsys):
    task,e,nav,now,packets,position=setup_passive(tmp_path)
    nav.output_path=tmp_path/'approach.json'
    nav._navigation_state={}
    nav._publish_navigation=Mock()
    schedule=[51.,56.,61.]
    def wait(seconds):
        now[0]+=seconds
        while schedule and now[0]>=schedule[0]:
            stamp=schedule.pop(0)
            packets.append(packet(stamp,mapped=None))
    e.vehicle.wait.side_effect=wait
    task.session.search_commands.poll=Mock(side_effect=lambda:'home' if now[0]>=62. else None)
    assert task.step(e)=='operator_return_home'
    assert task.arrival_success and task.confirmed
    assert not task.arrival_review.identity_confirmed
    assert nav.result['visual_confirmed'] and not nav.result['identity_confirmed']
    assert nav.result['reason']=='arrived_visual_reviewed'
    assert len(nav.result['arrival_visual_review']['observations'])==3
    saved=json.loads(nav.output_path.read_text(encoding='utf-8'))
    state=json.loads(nav.output_path.with_suffix('.navigation.json').read_text(encoding='utf-8'))
    assert saved['visual_confirmed'] and not saved['identity_confirmed']
    assert state['phase']=='已到达，目标视觉复核通过；身份未核验'
    assert 'descriptors' not in nav.output_path.read_text(encoding='utf-8')
    assert now[0]<62.2
    e.vehicle.move_waypoint_guided.assert_not_called()
    assert '目标视觉复核通过' in capsys.readouterr().out


def test_home_is_handled_before_any_frame_orb_processing(tmp_path):
    task,e,nav,now,packets,position=setup_passive(tmp_path)
    def arrived():
        nav.arrival_review.arrive(position,50.)
        nav.arrival_review.poll=Mock(side_effect=AssertionError('home must win before review'))
    nav.run.side_effect=arrived
    task.session.search_commands.poll=Mock(return_value='home')
    assert task.step(e)=='operator_return_home'
    assert now[0]==50.
    task.arrival_review.poll.assert_not_called()


def test_query_change_disposes_previous_review_without_another_movement(tmp_path):
    task,e,nav,now,packets,position=setup_passive(tmp_path)
    task.session.runtime=NS(detection_worker=NS(detector=NS()))
    task.session.search_commands.poll=Mock(return_value='blue vehicle')
    assert task.step(e) is None
    assert task.request.color=='blue'
    assert task.arrival_review is None and task.arrival_navigator is None
    assert not task.confirmed
    nav.run.assert_called_once()
    e.vehicle.move_waypoint_guided.assert_not_called()
