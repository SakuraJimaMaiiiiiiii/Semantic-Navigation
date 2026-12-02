"""Exact cross-model inputs, separate score scales and safe joint decisions."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_search_clip_memory import Encoder, packet, until, record
from test_search_perception import Config
from exploration_wildos.search_alignment import (target_concepts, query_concepts, image_region,
    compare_evidence, AlignmentHistory, alignment_conflict)
from exploration_wildos.search_clip_memory import SearchCLIPMemory
from exploration_wildos.search_color_probe import compare_vehicle_colors
from exploration_wildos.search_vehicle_types import compare_vehicle_types, select_targets
from exploration_wildos.search_terminal import parse_target
from exploration_wildos.search_perception import target_prompts


def evidence(region=None, *, sam=(.92,.2), attribute='color', concepts=('red car','blue car'), values=('red','blue')):
    if region is None:
        image,detections,masks,*_=packet()
        region=image_region(image,detections[0].box,masks[0])
    return dict(attribute=attribute,concepts=list(concepts),values=list(values),
                sam3_scores=list(sam),region=region.metadata())


def summary(stamp=10., *, sam=(.92,.2), clip=(.2,.4)):
    history=AlignmentHistory();history.add('vehicle_01',stamp,compare_evidence(evidence(sam=sam),clip))
    request=parse_target('red car')
    return dict(history.decision('vehicle_01',request),target_concepts=list(target_concepts(request)))


@pytest.mark.parametrize('text',['红色SUV','white sedan','vehicle','blue truck','fire extinguisher'])
def test_target_concepts_are_exactly_shared_by_sam3_and_clip(text):
    request=parse_target(text)
    assert target_prompts(request)==target_concepts(request)
    assert query_concepts(request)[:len(target_prompts(request))]==target_prompts(request)


def test_region_is_bounded_masked_and_fingerprinted_without_mutating_source():
    image,detections,masks,*_=packet();original=image.copy()
    region=image_region(image,detections[0].box,masks[0])
    assert region.pixels.shape==(50,50,3)
    assert (region.pixels[0,0]==127).all()
    assert (region.pixels[10,10]==[0,0,220]).all()
    assert region.region_id==image_region(image,detections[0].box,masks[0]).region_id
    altered=image.copy();altered[20,20]=[0,200,0]
    assert region.region_id!=image_region(altered,detections[0].box,masks[0]).region_id
    np.testing.assert_array_equal(original,image)


def test_shared_roi_is_the_actual_sam3_attribute_input_with_all_competitors():
    from detections.object_detect import Detection
    image,detections,masks,*_=packet();region=image_region(image,detections[0].box,masks[0])
    seen=[];detector=NS(config=Config())
    def predict(crop):
        seen.append((crop.copy(),detector.config.class_prompts))
        h,w=crop.shape[:2]
        return [Detection((0,0,w,h),.93,label) for label in detector.config.class_prompts[:1]]
    detector.detect=predict
    color=compare_vehicle_colors(detector,image,detections[0],{'red':.4,'blue':.6},'red',region=region)
    style=compare_vehicle_types(detector,image,detections[0],region=region)
    for crop,_ in seen:np.testing.assert_array_equal(crop,region.pixels)
    assert color['alignment']['concepts']==list(seen[0][1])
    assert style['alignment']['concepts']==list(seen[1][1])
    assert color['alignment']['region']==style['alignment']['region']==region.metadata()
    assert style['alignment']['values'][:2]==['sedan','suv']
    assert detector.config==Config()


@pytest.mark.parametrize('sam,clip,status',[
    ((.9,.1),(.4,.2),'agreed'), ((.9,.1),(.2,.4),'conflict'),
    ((.5,.4),(.4,.2),'uncertain'), ((.9,.1),(.201,.2),'uncertain'),
    ((.9,.88),(.4,.2),'uncertain')])
def test_score_scales_stay_separate_and_neither_model_forces_the_other(sam,clip,status):
    result=compare_evidence(evidence(sam=sam),clip)
    assert result['status']==status
    assert result['sam3']['score']==max(sam) and result['clip']['score']==max(clip)
    assert 'confidence' not in result and 'score_policy' in result


def test_joint_history_needs_new_frames_and_conflicts_reset_support():
    history=AlignmentHistory();request=parse_target('red car')
    agreed=compare_evidence(evidence(),[.4,.2]);conflict=compare_evidence(evidence(),[.2,.4])
    for _ in range(3):history.add('vehicle_01',1.,agreed)
    assert history.decision('vehicle_01',request)['status']=='uncertain'
    for stamp in (2.,3.):history.add('vehicle_01',stamp,agreed)
    assert history.decision('vehicle_01',request)['status']=='supported'
    history.add('vehicle_01',4.,conflict)
    assert history.decision('vehicle_01',request)['status']=='conflict'
    history.add('vehicle_01',5.,agreed)
    assert history.decision('vehicle_01',request)['status']=='uncertain'
    for stamp in (6.,7.):history.add('vehicle_01',stamp,agreed)
    assert history.decision('vehicle_01',request)['status']=='supported'


def test_alias_merge_preserves_alignment_and_same_frame_opposition_cannot_double_vote():
    history=AlignmentHistory();a=compare_evidence(evidence(),[.4,.2]);b=compare_evidence(evidence(),[.2,.4])
    history.add('vehicle_01',1.,a);history.add('vehicle_02',1.,b)
    history.reconcile({'vehicle_01':'vehicle_03','vehicle_02':'vehicle_03','vehicle_03':'vehicle_03'})
    assert len(history.frames[('vehicle_03','color')])==1
    assert history.decision('vehicle_03',parse_target('red car'))['status']=='conflict'


def test_worker_encodes_exact_probe_pixels_and_counts_stationary_independent_frames():
    encoder=Encoder();worker=SearchCLIPMemory(parse_target('red car'),encoder=encoder);worker.start()
    try:
        for stamp in (10.,11.,12.):
            values=packet(stamp=stamp);region=image_region(values[0],values[1][0].box,values[2][0])
            aligned=[dict(identity='vehicle_01',timestamp=stamp,query=('car','red',None,None,3.),
                          evidence=evidence(region),region=region)]
            # Use the public request key; category/colour and ID scopes stay distinct.
            from exploration_wildos.search_vehicle_types import target_key
            aligned[0]['query']=target_key(worker.request)
            worker.submit(*values,aligned=aligned)
            until(lambda: worker.processed==int(stamp-9))
            until(lambda: worker.alignment_snapshot().get('vehicle_01',{}).get('attributes',{}).get('color',{}).get('timestamp')==stamp)
            np.testing.assert_array_equal(encoder.images[-1],region.pixels)
        assert worker.alignment_snapshot()['vehicle_01']['status']=='supported'
        assert len(worker.memory.views['vehicle_01'])==1  # Three votes, one stationary view prototype.
        worker.set_request(parse_target('blue car'))
        assert not worker.alignment_snapshot()
        assert worker.memory.views
    finally:worker.close()


def test_wrong_frame_query_or_region_cannot_create_aligned_evidence():
    from exploration_wildos.search_vehicle_types import target_key
    encoder=Encoder();worker=SearchCLIPMemory(parse_target('red car'),encoder=encoder)
    values=packet();region=image_region(values[0],values[1][0].box,values[2][0])
    original=dict(identity='vehicle_01',timestamp=10.,query=target_key(worker.request),evidence=evidence(region),region=region)
    for field,value in [('timestamp',9.),('query',('old',)),('evidence',dict(evidence(region),region={}))]:
        observation=dict(original);observation[field]=value
        worker.submit(*values,aligned=[observation])
        assert all(row[-1] is None for row in worker.pending)


def test_all_positive_vehicle_subclasses_are_not_treated_as_negative_competitors():
    from test_search_clip_memory import memory
    store=memory()
    # Four valid vehicle descriptions, followed by an actual contrary colour.
    rows=np.array([[1,0,0],[.9,0,0],[.8,0,0],[.7,0,0],[0,1,0]],float)
    assert store.query(parse_target('red vehicle'),rows)[0]['record']['runtime_instance_id']=='vehicle_01'


def test_current_joint_conflict_blocks_approach_but_stale_or_other_query_does_not():
    request=parse_target('red car')
    r=record(color='red',color_confidence=.9,cross_modal_alignment=summary())
    assert alignment_conflict(r,request,10.)
    assert not select_targets([r],request,np.zeros(3),10.)
    assert select_targets([r],request,np.zeros(3),30.)  # An old result is not a permanent veto.
    assert not alignment_conflict(r,parse_target('red suv'),10.)
    r['cross_modal_alignment']=summary(sam=(.9,.1),clip=(.4,.2))
    assert select_targets([r],request,np.zeros(3),10.)


def test_joint_support_alone_cannot_relabel_unknown_map_attributes():
    r=record(cross_modal_alignment=summary(sam=(.9,.1),clip=(.4,.2)))
    before=deepcopy(r)
    assert not select_targets([r],parse_target('red car'),np.zeros(3),10.)
    assert r==before and r['color']=='unknown'


def test_joint_conflict_resets_latched_arrival_visual_review():
    from test_search_arrival_visual import setup,packet as review_packet
    review,packets=setup();review.arrive([0.,0.,0.],10.)
    for stamp in (11.,12.,13.):
        packets.append(review_packet(stamp));review.poll(stamp,records=(),current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed
    new=review_packet(14.)
    # Review uses the coarse vehicle category, so generate that exact concept scope.
    value=summary(14.);value['target_concepts']=list(target_concepts(review.request))
    new['candidates'][0]['cross_modal_alignment']=value
    packets.append(new);review.poll(14.,records=(),current=np.zeros(3),stopped=True,epoch=0)
    assert not review.visual_confirmed and not review.review_frames
    assert review.latest_reason=='sam3_clip_alignment_conflict'


def test_pure_color_gets_competing_sam3_evidence_in_online_alignment_mode():
    from test_search_perception import setup
    detector,inner,image=setup();detector.input_alignment_enabled=True
    detections=detector.detect(image)
    assert detector.semantic_candidates
    d,e=detector.semantic_candidates[0]
    assert len(e['alignment']['concepts'])==3
    assert e['alignment']['concepts'][0]=='red car'
    region=detector.alignment_regions[e['alignment']['region']['region_id']]
    assert region.pixels.flags.writeable is False
    from exploration_wildos.search_colors import SearchColors
    policy=SearchColors();policy.observe(1,1.,{'red':1.})
    mapper=NS(search_colors=policy,_vehicles=NS(canonical_id=lambda i:i),
              last_observation_batch=(['column','car'],[],[],1.,[None,1]))
    detector.refine_colors(mapper,detections)
    assert detector.alignment_observations[0]['identity']=='vehicle_01'
    assert detector.alignment_observations[0]['evidence']['region']==region.metadata()


def test_color_and_type_alignment_share_one_auxiliary_query_budget():
    from test_search_vehicle_types import pipeline
    detector,_,frame=pipeline('suv','红色SUV');detector.input_alignment_enabled=True
    for stamp in range(1,7):
        frame(stamp)
        assert len(detector.semantic_candidates)+len(detector.type_candidates)==1
        if detector.semantic_candidates:
            # The subtype-only fixture has no colour mapper; supply the real
            # same-frame colour policy/association that the online runtime owns.
            from exploration_wildos.search_colors import SearchColors
            policy=SearchColors();policy.observe(1,stamp,{'red':1.})
            d=detector.semantic_candidates[0][0]
            mapper=NS(search_colors=policy,_vehicles=NS(canonical_id=lambda i:i),
                      last_observation_batch=(['car'],[],[],stamp,[1]))
            detector.refine_colors(mapper,[d])
        assert len(detector.alignment_observations)==1
        assert detector.alignment_observations[0]['identity']=='vehicle_01'


@pytest.mark.parametrize('text,label',[('car','car'),('fire extinguisher','fire extinguisher')])
def test_class_only_search_uses_same_roi_and_same_class_concepts_for_both_models(text,label):
    from detections.object_detect import Detection
    from exploration_wildos.search_perception import SearchDetector
    image=np.full((80,80,3),[30,60,200],np.uint8)
    detection=Detection((10,10,70,70),.9,label)
    inner=NS(config=Config(),masks=[],calls=[])
    def detect(picture):
        inner.calls.append((picture.copy(),inner.config.class_prompts))
        h,w=picture.shape[:2]
        # The original image has the mapped box; the ROI result fills its own coordinates.
        box=detection.box if picture.shape[:2]==(80,80) else (0,0,w,h)
        result=[Detection(box,.9,label)]
        inner.masks=[np.ones(picture.shape[:2],bool)]
        return result
    inner.detect=detect
    detector=SearchDetector(inner,parse_target(text));detector.input_alignment_enabled=True
    detections=detector.detect(image)
    assert len(detector.class_alignment_candidates)==1
    assert not detector.type_candidates
    mapper=NS(last_observation_batch=([label],[.9],[],10.,[1]),_vehicles=NS(canonical_id=lambda i:i))
    detector.refine_class_alignment(mapper,detections)
    observation=detector.alignment_observations[0]
    assert observation['evidence']['attribute']=='class'
    assert observation['evidence']['concepts']==list(inner.calls[-1][1])
    np.testing.assert_array_equal(inner.calls[-1][0],observation['region'].pixels)
    identity='vehicle_01' if label=='car' else 'fire extinguisher_01'
    assert observation['identity']==identity
    clip=[.4 if c==label else .1 for c in observation['evidence']['concepts']]
    history=AlignmentHistory()
    for stamp in (1.,2.,3.):history.add(identity,stamp,compare_evidence(observation['evidence'],clip))
    assert history.decision(identity,detector.request)['status']=='supported'


def test_queued_old_command_comparison_is_not_relabelled_as_new_command_evidence():
    from exploration_wildos.search_vehicle_types import target_key
    worker=SearchCLIPMemory(parse_target('red car'),encoder=Encoder())
    values=packet();region=image_region(values[0],values[1][0].box,values[2][0])
    observation=dict(identity='vehicle_01',timestamp=10.,query=target_key(worker.request),
                     evidence=evidence(region),region=region)
    worker.submit(*values,aligned=[observation])
    assert worker.pending[0][-1] is not None
    worker.set_request(parse_target('blue car'))
    assert all(row[-1] is None for row in worker.pending)
    worker.start()
    try:
        until(lambda: worker.completed_generation==1)
        assert worker.memory.views and not worker.alignment_snapshot()
    finally:worker.close()


def test_another_vehicles_joint_conflict_does_not_reset_the_selected_target_review():
    from test_search_arrival_visual import setup,packet as review_packet
    review,packets=setup();review.arrive([0.,0.,0.],10.)
    for stamp in (11.,12.,13.):
        p=review_packet(stamp)
        other=deepcopy(p['candidates'][0]);other.update(mapped_identity='vehicle_99',box=[0,0,10,10])
        value=summary(stamp);value['target_concepts']=list(target_concepts(review.request))
        other['cross_modal_alignment']=value
        p['candidates'].append(other);packets.append(p)
        review.poll(stamp,records=(),current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed


@pytest.mark.parametrize('shape',[(80,400),(400,80)])
def test_square_shared_region_keeps_long_object_ends_and_maps_boxes_correctly(shape):
    from detections.object_detect import Detection
    h,w=shape
    image=np.full((h+20,w+20,3),100,np.uint8)
    image[10:10+h,10:20]=[0,0,220]
    image[10:10+h,w:10+w]=[220,0,0]
    image[10:20,10:10+w]=[0,0,220]
    image[h:10+h,10:10+w]=[220,0,0]
    mask=np.ones(image.shape[:2],bool)
    box=(10,10,w+10,h+10)
    region=image_region(image,box,mask)
    assert region.pixels.shape==(384,384,3)
    assert (region.pixels==[0,0,220]).all(axis=-1).any()
    assert (region.pixels==[220,0,0]).all(axis=-1).any()
    left,top,_,_=region.padding
    np.testing.assert_allclose(region.object_box,np.array([left,top,left+w,top+h])*region.scale)
    detector=NS(config=Config())
    detector.detect=lambda _: [Detection(tuple(region.object_box),.9,'red car')]
    result=compare_vehicle_colors(detector,image,Detection(box,.9,'car'),{'red':.5,'blue':.5},'red',region=region)
    assert result['alignment']['sam3_scores'][0]==.9
