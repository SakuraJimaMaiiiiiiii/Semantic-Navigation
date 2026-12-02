"""Only real target observations count; misses differ from contradictory evidence."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_search_arrival_visual import setup, packet
from exploration_wildos.search_visual import direction_snapshots
from exploration_wildos.task_scoring import ObservationScorer
from navigation.target import SemanticTargetRequest


def feed(review, packets, p):
    packets.append(p)
    return review.poll(p['timestamp'],current=np.zeros(3),stopped=True,epoch=0)


def test_three_real_detections_in_five_frames_tolerate_two_brief_misses():
    review,packets=setup();review.arrive(np.zeros(3),10.)
    for stamp,empty in [(11.,False),(12.,True),(13.,False),(14.,True),(15.,False)]:
        feed(review,packets,packet(stamp,empty=empty))
    assert review.visual_confirmed and not review.identity_confirmed
    assert review.report()['accepted_frames']==3
    assert review.report()['review_window_frames']==5


@pytest.mark.parametrize('conflict',['color','identity','projection','pose'])
def test_conflicts_immediately_reset_window_and_require_three_new_detections(conflict):
    review,packets=setup();review.arrive(np.zeros(3),10.)
    feed(review,packets,packet(11.));feed(review,packets,packet(12.))
    p=packet(13.)
    if conflict=='color':p['candidates'][0]['color']='blue'
    if conflict=='identity':p['candidates'][0]['mapped_identity']='vehicle_06'
    if conflict=='projection':p['camera_pose_world'][2][3]=20.
    if conflict=='pose':
        packets.append(p)
        review.poll(13.,current=np.ones(3),stopped=True,epoch=0)
    else:feed(review,packets,p)
    assert not review.visual_confirmed and not review.review_window
    feed(review,packets,packet(14.));feed(review,packets,packet(15.))
    assert not review.visual_confirmed
    feed(review,packets,packet(16.))
    assert review.visual_confirmed


def test_prediction_frames_never_fill_review_or_pheromone_evidence():
    review,packets=setup();review.arrive(np.zeros(3),10.)
    for stamp in [11.,12.,13.,14.,15.]:
        p=packet(stamp);p['evidence_kind']='prediction'
        assert not feed(review,packets,p)
    assert not review.review_window and not review.visual_confirmed
    scorer=ObservationScorer()
    request=SemanticTargetRequest(class_name='vehicle',color='red')
    assert not scorer.observe_bearings(p,request,15.)
    assert not scorer.observe_appearance(p,request,15.)
    assert not scorer.bearings and not scorer.appearances
    assert direction_snapshots(NS(recent_snapshots=lambda:packets))==[]


def test_negative_image_evidence_not_displayed_as_target_can_pause_review():
    review,packets=setup();review.arrive(np.zeros(3),10.)
    feed(review,packets,packet(11.));feed(review,packets,packet(12.))
    p=packet(13.)
    p['conflicts']=[dict(p['candidates'][0],color='blue',review_conflict_only=True)]
    p['candidates']=[]
    feed(review,packets,p)
    assert not review.review_window and review.latest_reason=='target_color_conflict'


def test_detections_outside_window_cannot_accumulate_forever():
    review,packets=setup();review.arrive(np.zeros(3),10.)
    for stamp in range(11,19):
        feed(review,packets,packet(float(stamp),empty=stamp not in {11,12,18}))
    assert not review.visual_confirmed
    assert review.report()['accepted_frames']==1


def test_instance_only_request_can_recheck_the_pinned_vehicle_class():
    review,packets=setup();review.request=SemanticTargetRequest(instance_id='vehicle_05')
    review.arrive(np.zeros(3),10.)
    for stamp in [11.,12.,13.]:feed(review,packets,packet(stamp))
    assert review.visual_confirmed
