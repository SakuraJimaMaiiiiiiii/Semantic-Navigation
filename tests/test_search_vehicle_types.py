"""Independent body-style evidence across input, mapping and live search."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
from detections.object_detect import Detection, canonical_class_name
from exploration_wildos.search_perception import SearchDetector, target_prompts
from exploration_wildos.search_terminal import parse_target
from exploration_wildos.search_vehicle_types import (VehicleSearchRequest, SearchVehicleTypes,
    TYPE_PROMPTS, compare_vehicle_types, type_fields, select_targets, target_key)
from exploration_wildos.search_visual import SearchVisualCandidates
from exploration_wildos.target_search import matches_clue
from exploration_wildos.task_scoring import ObservationScorer
from test_search_perception import Config
from test_target_driven_search import record, setup_task


def evidence(style='suv',score=.9):
    scores=dict(sedan=.1,suv=.1,other=.1)
    if style is not None:scores[style]=score
    return dict(source='sam3_vehicle_type_roi',scores=scores,evidence_kind='detection')


def confirmed(style='suv',stamp=10.):
    return type_fields(dict(vehicle_type=style,status='confirmed',confidence=.9,
                           last_seen=stamp,source='sam3_vehicle_type_consensus'))


@pytest.mark.parametrize('text,style,color',[('红色SUV','suv','red'),('白色轿车','sedan','white'),
    ('red suv','suv','red'),('sedan blue','sedan','blue'),('SUV','suv',None),
    ('普通轿车','sedan',None),('sport utility vehicle','suv',None)])
def test_terminal_keeps_coarse_car_category_and_separate_type(text,style,color):
    request=parse_target(text)
    assert request.class_name=='car' and request.vehicle_type==style and request.color==color
    assert getattr(parse_target('red car'),'vehicle_type',None) is None
    assert getattr(parse_target('红色车辆'),'vehicle_type',None) is None


@pytest.mark.parametrize('style',['truck','',12])
def test_invalid_vehicle_type_is_rejected(style):
    with pytest.raises(ValueError):VehicleSearchRequest(class_name='car',vehicle_type=style)


def test_prompts_preserve_subtype_in_the_existing_client_but_mapping_stays_car():
    assert canonical_class_name('suv')==canonical_class_name('sedan')=='car'
    assert canonical_class_name('sedan car')=='sedan car'
    assert canonical_class_name('sport utility vehicle')=='sport utility vehicle'
    assert target_prompts(parse_target('红色SUV'))==('red sport utility vehicle',)
    assert target_prompts(parse_target('白色轿车'))==('white sedan car',)
    assert target_key(parse_target('红色SUV'))!=target_key(parse_target('红色轿车'))


def probe_detector(results=None, failure=None):
    detector=NS(config=Config(),calls=[])
    def detect(image):
        detector.calls.append(detector.config.class_prompts)
        if failure:raise failure
        h,w=image.shape[:2]
        return [Detection((0,0,w,h),score,label) for label,score in (results or [])]
    detector.detect=detect
    return detector


@pytest.mark.parametrize('results,winner',[
    ([('sedan car',.93),('sport utility vehicle',.2)],'sedan'),
    ([('sedan car',.2),('sport utility vehicle',.93)],'suv'),
    ([('sedan car',.9),('sport utility vehicle',.88)],None),
    ([('sedan car',.4),('sport utility vehicle',.3)],None),
    ([('sedan car',.7),('sport utility vehicle',.2),('hatchback car',.94)],'other'),
    ([],None)])
def test_roi_compares_all_styles_without_requested_label_votes(results,winner):
    d=probe_detector(results)
    result=compare_vehicle_types(d,np.zeros((120,200,3),np.uint8),Detection((40,30,140,100),.9,'car'))
    assert result['winner']==winner
    assert d.calls==[TYPE_PROMPTS] and d.config==Config()


def test_small_roi_no_query_and_failure_restores_config():
    d=probe_detector(failure=RuntimeError('transport'))
    image=np.zeros((120,200,3),np.uint8)
    assert compare_vehicle_types(d,image,Detection((0,0,20,20),.9,'car')) is None
    assert not d.calls
    with pytest.raises(RuntimeError,match='transport'):
        compare_vehicle_types(d,image,Detection((40,30,140,100),.9,'car'))
    assert d.config==Config()


def test_three_independent_frames_confirm_duplicates_and_predictions_do_not():
    policy=SearchVehicleTypes()
    for stamp in (1.,1.,1.):policy.observe(1,stamp,evidence())
    assert policy.decision(1,1.)['status']=='candidate'
    assert policy.decision(1,1.)['supporting_frames']==1
    policy.observe(1,2.,dict(evidence(),evidence_kind='prediction'))
    assert len(policy.frames[1])==1
    policy.observe(1,2.,evidence());policy.observe(1,3.,evidence())
    assert policy.decision(1,3.)['vehicle_type']=='suv'
    assert policy.decision(1,20.)['vehicle_type']=='unknown'


def test_conflicting_body_style_revokes_immediately_and_needs_new_consensus():
    policy=SearchVehicleTypes()
    for stamp in (1.,2.,3.):policy.observe(1,stamp,evidence())
    assert policy.decision(1,3.)['status']=='confirmed'
    policy.observe(1,4.,evidence('sedan'))
    assert policy.decision(1,4.)['vehicle_type']=='unknown'
    for stamp in (5.,6.):policy.observe(1,stamp,evidence('sedan'))
    assert policy.decision(1,6.)['vehicle_type']=='sedan'
    policy.observe(1,7.,evidence('other'))
    assert policy.decision(1,7.)['reason']=='other_vehicle_body_style'


def test_ambiguous_frames_get_only_a_bounded_hold_and_alias_merge_never_doubles_votes():
    policy=SearchVehicleTypes()
    for stamp in (1.,2.,3.):policy.observe(1,stamp,evidence())
    for stamp in (4.,5.):policy.observe(1,stamp,evidence(None))
    assert policy.decision(1,5.)['retained']
    policy.observe(1,6.,evidence(None))
    assert policy.decision(1,6.)['vehicle_type']=='unknown'
    other=SearchVehicleTypes()
    other.observe(1,1.,evidence());other.observe(2,1.,evidence())
    other.reconcile(NS(_vehicles=NS(canonical_id=lambda i:2)))
    assert len(other.frames[2])==1
    assert other.decision(2,1.)['supporting_frames']==1


def pipeline(style='suv',text='红色SUV'):
    request=parse_target(text)
    image=np.zeros((120,200,3),np.uint8)
    image[:]=[220,220,220] if request.color=='white' else [0,0,200]
    car=Detection((50,30,140,100),.94,'car')
    column=Detection((5,5,20,110),.9,'column')
    inner=NS(config=Config(),masks=[],calls=[])
    def detect(picture):
        prompts=inner.config.class_prompts
        inner.calls.append(prompts)
        h,w=picture.shape[:2]
        if prompts==TYPE_PROMPTS:
            items=[Detection((0,0,w,h),.94 if style=='sedan' else .15,'sedan car'),
                   Detection((0,0,w,h),.94 if style=='suv' else .15,'sport utility vehicle')]
        elif prompts==Config().class_prompts:items=[car,column]
        else:items=[Detection(car.box,.95,prompts[0])]
        inner.masks=[np.ones(picture.shape[:2],bool) for _ in items]
        return items
    inner.detect=detect
    detector=SearchDetector(inner,request)
    base=dict(record(color=request.color,color_confidence=.9),runtime_instance_id='vehicle_01')
    mapper=NS(_vehicles=NS(canonical_id=lambda i:i),last_observation_batch=None,
              semantic_map_records=lambda:[deepcopy(base)])
    policy=SearchVehicleTypes();policy.attach(mapper)
    def segment(image,detections,**kwargs):
        stamp=kwargs['timestamp'];base['last_seen']=stamp
        mapper.last_observation_batch=([],[],[],stamp,[1,None])
        return image,len(detections)
    worker=NS(detector=detector,segmenter=NS(mapper=mapper,segment=segment))
    provider=SearchVisualCandidates(clock=lambda:3.)
    provider.directional_store=SearchVisualCandidates(clock=lambda:3.)
    provider.attach(worker)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    def frame(stamp):
        detections=detector.detect(image)
        original_masks=list(detector.masks)
        worker.segmenter.segment(image,detections,masks=original_masks,timestamp=stamp,
            camera_intrinsics=np.array([[100,0,100],[0,100,60],[0,0,1]],float),camera_pose_world=pose)
        assert [d.class_name for d in detections]==['car','column']
        assert len(original_masks)==2  # ROI predictions never replace mapping masks.
        return mapper.semantic_map_records()[0]
    return detector,provider,frame


@pytest.mark.parametrize('text,actual,matched',[('红色SUV','suv',True),('红色SUV','sedan',False),
    ('白色轿车','sedan',True),('白色轿车','suv',False)])
def test_full_mapping_capture_requires_actual_type_not_target_prompt(text,actual,matched):
    detector,provider,frame=pipeline(actual,text)
    for stamp in (1.,2.):
        result=frame(stamp)
        assert result['vehicle_type']=='unknown'
        assert not provider.snapshot()['candidates']
    result=frame(3.)
    assert result['vehicle_type']==actual and result['runtime_instance_id']=='vehicle_01'
    assert bool(provider.snapshot()['candidates'])==matched
    assert bool(select_targets([result],detector.request,np.zeros(3),3.))==matched
    scorer=ObservationScorer()
    raw=provider.directional_store.snapshot()
    assert scorer.observe_bearings(raw,detector.request,3.,30.)==matched
    # Both map type and image bearings come from the same independently measured evidence.
    assert raw['candidates'][0]['vehicle_type']==actual


def test_live_navigation_and_verification_both_keep_vehicle_type_filter():
    from exploration_wildos.search_target_navigation import GraphTargetNavigator
    nav=object.__new__(GraphTargetNavigator)
    nav.live_target_search=True;nav.request=parse_target('红色SUV')
    wrong=dict(record(color='red',color_confidence=.9),**confirmed('sedan'))
    right=dict(wrong,runtime_instance_id='car_2',**confirmed('suv'))
    frame=NS(records=[wrong,right],timestamp=10.)
    assert nav._query(frame,np.zeros(3))==[right]
    assert nav._verification_candidates(frame,np.zeros(3))==[right]


def test_ambiguous_map_association_cannot_accumulate_vehicle_type():
    detector,_,_=pipeline()
    d=Detection((40,30,140,100),.9,'car')
    detector.type_candidates=[(d,evidence())]
    policy=SearchVehicleTypes()
    mapper=NS(search_vehicle_types=policy,_vehicles=NS(canonical_id=lambda i:i),
        last_observation_batch=([],[],[],1.,[1,2]))
    detector.refine_vehicle_types(mapper,[d,d])
    assert not policy.frames and not detector.visual_detections


def test_type_probing_prioritizes_current_target_roi_without_changing_background_mapping():
    image=np.full((100,240,3),[0,0,200],np.uint8)
    cars=[Detection((x,20,x+40,80),.9,'car') for x in (10,90,170)]
    inner=NS(config=Config(),masks=[])
    def detect(picture):
        prompts=inner.config.class_prompts
        if prompts==Config().class_prompts:items=cars
        elif prompts==TYPE_PROMPTS:
            h,w=picture.shape[:2];items=[Detection((0,0,w,h),.9,'sport utility vehicle')]
        else:items=[Detection(cars[1].box,.9,prompts[0])]
        inner.masks=[np.ones(picture.shape[:2],bool) for _ in items]
        return items
    inner.detect=detect
    detector=SearchDetector(inner,parse_target('红色SUV'))
    for _ in range(3):
        assert detector.detect(image)==cars
        assert detector.type_candidates[0][0].box==cars[1].box
        assert len(detector.masks)==3


@pytest.mark.parametrize('style,status,expected',[('suv','confirmed',True),
    ('sedan','confirmed',False),('unknown','uncertain',False),('suv','candidate',False)])
def test_target_selection_and_handoff_keep_the_type_constraint(tmp_path,style,status,expected):
    target=dict(record(color='red',color_confidence=.9),**confirmed(style))
    target['vehicle_type_status']=status
    task,e,nav=setup_task(tmp_path,[target])
    task.request=parse_target('红色SUV')
    assert matches_clue(target,task.request)==expected
    task.step(e)
    assert nav.run.called==expected
    if expected:
        assert task.session._arguments.call_args.args[0].vehicle_type=='suv'


def test_arrival_review_needs_new_type_observations_and_revokes_wrong_type():
    from test_search_arrival_visual import setup,packet
    review,packets=setup()
    review.request=VehicleSearchRequest(class_name='car',color='red',vehicle_type='suv',instance_id='vehicle_05')
    review.arrive([0.,0.,0.],10.)
    for stamp in (11.,12.,13.):
        p=packet(stamp);p['candidates'][0].update(confirmed(stamp=1.))
        packets.append(p);review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert not review.visual_confirmed  # Old type metadata isn't three new type measurements.
    for stamp in (14.,15.,16.):
        p=packet(stamp);p['candidates'][0].update(confirmed(stamp=stamp))
        packets.append(p);review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed
    p=packet(17.);p['candidates'][0].update(confirmed('sedan',17.))
    packets.append(p);review.poll(17.,current=np.zeros(3),stopped=True,epoch=0)
    assert not review.visual_confirmed
    assert review.trace[-1]['reason']=='target_vehicle_type_conflict'


def test_requested_type_tracking_and_http_video_roundtrip(tmp_path,monkeypatch):
    from test_search_tracking import detection,scene,observation,seed
    from test_search_video_online import Video,service,wait_for
    from exploration_wildos.search_tracking import TargetTracking
    from exploration_wildos.search_video_worker import VideoTrackingWorker
    monkeypatch.chdir(tmp_path)
    video=Video()
    tracking=TargetTracking(parse_target('红色SUV'),clock=lambda:1.,video=video)
    p=detection(1.);p['candidates'][0].update(confirmed(stamp=1.))
    p['candidates'].append(dict(p['candidates'][0],mapped_identity='vehicle_06',**confirmed('sedan',1.)))
    seed(tracking,packet=p)
    assert len(tracking.tracks)==1
    tracking.process_observation(observation(1.1,2));tracking.process_observation(observation(1.2,4))
    assert len(video.jobs)==1
    job=video.jobs[0]
    with service() as url:
        worker=VideoTrackingWorker(url)
        try:
            worker.submit(job);worker.start()
            wait_for(lambda:worker.completed==1 or worker.state=='failed')
            assert worker.completed==1,worker.snapshot()
            _,result=worker.poll()
            assert all(p['query'][-1]=='suv' and p['evidence_kind']=='prediction' for p in result)
        finally:worker.close()
    assert not list(tmp_path.iterdir())
    tracking.reset(replace(tracking.request,vehicle_type='sedan'))
    tracking.submit_detection(scene(),p,job['request'])
    assert tracking.pending.empty()  # Previous SUV query cannot seed the sedan task.


def test_a_fresh_opposing_type_probe_revokes_site_confirmation_before_three_opposing_frames():
    from test_search_arrival_visual import setup,packet
    review,packets=setup()
    review.request=VehicleSearchRequest(class_name='car',color='red',vehicle_type='suv')
    review.arrive([0.,0.,0.],10.)
    policy=SearchVehicleTypes()
    for stamp in (11.,12.,13.):
        policy.observe(1,stamp,evidence())
        p=packet(stamp);p['candidates'][0].update(confirmed(stamp=stamp))
        packets.append(p);review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed
    policy.observe(1,14.,evidence('sedan'))
    p=packet(14.);conflict=p['candidates'].pop()
    conflict.update(type_fields(policy.decision(1,14.)),review_conflict_only=True)
    p['conflicts']=[conflict]
    packets.append(p);review.poll(14.,current=np.zeros(3),stopped=True,epoch=0)
    assert not review.visual_confirmed
    assert review.trace[-1]['reason']=='target_vehicle_type_conflict'
