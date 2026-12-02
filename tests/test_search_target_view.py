"""A localized search target keeps its camera view through final approach."""
from unittest.mock import Mock

import numpy as np

from test_saved_visual_verification import setup as visual_setup
from test_search_motion import target_nav, grid, mark
from navigation.search_visual_verification import verify_saved_target


def test_online_search_with_missing_new_evidence_holds_view_without_false_confirmation():
    nav, record, goal, now = visual_setup(period=1., matches=False)
    nav.live_target_search = True
    frame = nav._frame
    def absent(**kwargs):
        result = frame(**kwargs)
        result.records = []
        return result
    nav._frame = absent
    assert verify_saved_target(nav, record, goal) is None
    assert nav._align.call_count == 1  # initial target bearing only
    events = [call.args[0] for call in nav._event.call_args_list]
    assert events.count('VERIFICATION_HOLD_VIEW') == 1
    assert 'VERIFICATION_VIEW' not in events
    assert nav._event.call_args.kwargs['accepted_frames'] == 0
    assert nav._event.call_args.kwargs['views'] == 1
    assert now[0] <= 45.


def test_online_search_still_requires_three_independent_image_matches():
    nav, record, goal, now = visual_setup(period=1.)
    nav.live_target_search = True
    nav.image_identity_required = True
    nav._appearance_match = Mock(return_value=True)
    assert verify_saved_target(nav, record, goal) is not None
    assert nav._appearance_match.call_count == 3
    assert nav._align.call_count == 1
    nav, record, goal, now = visual_setup(period=1.)
    nav.live_target_search, nav.image_identity_required = True, True
    nav._appearance_match = Mock(return_value=False)
    assert verify_saved_target(nav, record, goal) is None
    assert nav._align.call_count == 1
    assert nav._event.call_args.kwargs['reason'] == 'image_identity_not_confirmed'


def test_near_final_leg_faces_target_and_ignores_small_position_jitter(tmp_path):
    points = np.array([[0., 0., -1.5], [2., 0., -1.5]])
    nav = target_nav(tmp_path, points)
    nav.live_target_search = True
    nav._target_view_position = np.array([2., 2., -1.5])
    nav._focus_approach_view(points[0], points[1], grid(), final_segment=True)
    assert nav._target_view_locked
    assert abs(nav._graph_segment_heading-np.pi/2) < 1e-8
    nav._target_view_position += [.1, -.1, 0.]
    nav._focus_approach_view(points[0]+[.5, 0., 0.], points[1], grid(), final_segment=True)
    assert abs(nav._graph_segment_heading-np.pi/2) < 1e-8
    assert nav._event.call_count == 1


def test_target_view_lock_needs_final_near_and_fully_observed_safe_chord(tmp_path):
    points = np.array([[0., 0., -1.5], [2., 0., -1.5]])
    for failure in ['distant', 'intermediate', 'hit', 'unknown']:
        nav = target_nav(tmp_path, points)
        nav.live_target_search = True
        nav._target_view_position = np.array([2., 2., -1.5])
        goal = points[1] if failure != 'distant' else np.array([4., 0., -1.5])
        if failure in ('hit', 'unknown'):
            mark(nav.local_map.execution_snapshot, [1., 0., -1.5], 1 if failure == 'hit' else -1)
        nav._focus_approach_view(points[0], goal, grid(), final_segment=failure != 'intermediate')
        assert not getattr(nav, '_target_view_locked', False)
        nav._event.assert_not_called()


def test_final_focus_is_sent_to_existing_guarded_motion_controller(tmp_path):
    points = np.array([[0., 0., -1.5], [2., 0., -1.5]])
    nav = target_nav(tmp_path, points)
    nav.live_target_search = True
    nav._target_view_position = np.array([2., 2., -1.5])
    headings = []
    move = nav._move_segment.side_effect
    def capture(path, **kwargs):
        headings.append(nav._graph_segment_heading)
        return move(path, **kwargs)
    nav._move_segment.side_effect = capture
    assert nav._move(points)
    assert headings == [np.pi/2]
    assert nav._navigation_state['view_policy'] == 'hold_locked_target'
