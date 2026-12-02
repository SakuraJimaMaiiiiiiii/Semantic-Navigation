"""Safe arrival and far-to-near image similarity are separate outcomes."""
from unittest.mock import Mock

from test_saved_visual_verification import setup as visual_setup
from test_search_approach_smoothness import run_setup
from test_target_driven_search import setup_task, record
from navigation.search_visual_verification import verify_saved_target


def test_optional_orb_review_is_bounded_stationary_and_does_not_forge_confirmation():
    nav, target, goal, now=visual_setup(period=1.)
    nav.live_target_search=True
    nav.require_visual_confirmation=False
    nav.image_identity_required=True
    nav._appearance_match=Mock(return_value=False)
    assert verify_saved_target(nav,target,goal) is None
    assert now[0]<=8.01
    nav._align.assert_not_called()
    nav._appearance_match.assert_called()
    details=nav._event.call_args.kwargs
    assert details['accepted_frames']==0 and details['image_matched_frames']==0


def test_optional_review_missing_target_does_not_sweep_or_reposition():
    nav, target, goal, now=visual_setup(period=1.,matches=False)
    nav.live_target_search=True
    nav.require_visual_confirmation=False
    assert verify_saved_target(nav,target,goal) is None
    nav._align.assert_not_called()
    assert now[0]<=8.01


def test_measured_arrival_remains_success_when_auxiliary_image_review_cannot_confirm(tmp_path):
    nav, approach=run_setup(tmp_path,True)
    nav.live_target_search=True
    nav.require_visual_confirmation=False
    nav._verify.return_value=None
    assert nav.run()
    assert nav.result['navigation_arrived']
    assert nav.result['success']
    assert not nav.result['visual_confirmed']
    assert nav.result['reason']=='arrived_visual_unconfirmed'
    assert nav.result['success_criterion']=='safe_arrival_at_identified_target'
    assert not nav.result['visual_review_required']
    nav.vehicle.hover.assert_called()
    approach.assert_called_once()


def test_failed_motion_cannot_be_promoted_to_arrival_success(tmp_path):
    nav, approach=run_setup(tmp_path,False)
    nav.live_target_search=True
    nav.require_visual_confirmation=False
    assert not nav.run()
    assert not nav.result['navigation_arrived']
    nav._verify.assert_not_called()


def test_task_does_not_reject_reliable_target_after_auxiliary_review_failure(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    nav.result.update(success=True,navigation_arrived=True,visual_confirmed=False,
                      reason='arrived_visual_unconfirmed')
    task.scorer.reject=Mock()
    assert task.step(e)=='target_arrived'
    report=task.report()
    assert report['success'] and report['arrival_success']
    assert not report['visual_confirmed']
    assert report['conclusion']=='arrived_at_identified_target'
    assert not nav.require_visual_confirmation
    task.scorer.reject.assert_not_called()


def test_legacy_failed_verification_result_is_not_silently_relabelled_success(tmp_path):
    task,e,nav=setup_task(tmp_path,(record(),))
    assert task.step(e) is None
    assert not task.report()['success']
    assert task.arrived and not task.confirmed
