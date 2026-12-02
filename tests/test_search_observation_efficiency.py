"""Regression coverage for the stalled white-SUV search and idle frontiers."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
import torch

from test_search_entry_isolation import prepared
from test_search_perception import Config
from test_search_vehicle_types import evidence
from test_target_driven_search import setup_task
from detections.object_detect import Detection
from exploration_wildos.search_perception import SearchDetector
from exploration_wildos.search_vehicle_types import SearchVehicleTypes
from exploration_wildos.search_terminal import parse_target
from exploration_wildos.search_observation import observation_hints
from exploration_wildos.search_frame_cache import SearchFrameRecords
from exploration_wildos.search_guidance import reliable_bearing
from exploration_wildos.task_scoring import ObservationScorer
from tools.sam3_image_cache import ImageEmbeddingCache


def observer(image=None,fields=None,text=.4):
    if image is None:image=np.full((100,100,3),[220,220,220],np.uint8)
    h,w=image.shape[:2];d=Detection((0,0,w,h),.95,'car')
    detector=NS(request=parse_target('white suv'),vehicle_type_fields=lambda _:fields or {},
        text_candidates=[d] if text is None else [Detection(d.box,text,'car')],semantic_candidates=[])
    hints=observation_hints(detector,image,[d],[np.ones((h,w),bool)])
    return detector,hints


def hint_packet(stamp=1.,completed=50.,identity='vehicle_01',origin=None):
    detector,hints=observer()
    return dict(timestamp=stamp,completed_at=completed,evidence_kind='detection',candidates=[dict(
        class_name='car',confidence=.95,color='white',color_confidence=.9,vehicle_type='unknown',
        camera_position=origin or [0.,0.,-1.5],bearing_world=0.,mapped_identity=identity,
        observation_hint=hints[0][2])])


def test_pending_type_is_observation_evidence_without_becoming_a_target(tmp_path):
    task,e,nav=setup_task(tmp_path)
    task.request=parse_target('white suv')
    task.session.visual_candidates=NS(recent_snapshots=lambda:[hint_packet(10.),hint_packet(11.)])
    assert task.step(e) is None
    clue=next(iter(task.scorer.bearings.values()))
    assert clue['observation_only'] and reliable_bearing(clue,50.,task.scorer.ttl)
    assert task.discovered and not task.localized and not task.arrived
    assert not task.attempts and not task.scorer.clues
    nav.run.assert_not_called()
    task.session.navigator_type.assert_not_called()


def test_text_label_cannot_make_strong_blue_pixels_a_white_candidate():
    detector,hints=observer(np.full((100,100,3),[200,0,0],np.uint8),text=.99)
    assert not hints


@pytest.mark.parametrize('neutral,pixel',[('black',[20,20,20]),('white',[220,220,220])])
def test_neutral_windows_or_highlights_with_real_paint_support_remain_weak_clues(neutral,pixel):
    image=np.full((100,100,3),pixel,np.uint8);image[40:60]=[0,0,200]
    d=Detection((0,0,100,100),.95,'car');request=parse_target('red suv')
    detector=NS(request=request,vehicle_type_fields=lambda _: {},text_candidates=[d],semantic_candidates=[])
    hints=observation_hints(detector,image,[d],[np.ones((100,100),bool)])
    assert hints
    packet=hint_packet();packet['candidates'][0].update(color=neutral,color_confidence=.8,
        observation_hint=hints[0][2])
    scorer=ObservationScorer()
    assert scorer.observe_bearings(packet,request,50.,30.)
    assert next(iter(scorer.bearings.values()))['observation_only']


def test_partial_white_paint_and_real_text_can_guide_a_better_view():
    image=np.full((100,100,3),[200,0,0],np.uint8)
    image[:25]=[220,220,220];image[70:]=[20,20,20]
    _,hints=observer(image,text=.4)
    assert len(hints)==1 and hints[0][2]['purpose']=='safe_observation_only'
    assert hints[0][2]['requested_color_share']>=.12
    _,absent=observer(image,text=.1)
    assert not absent  # A vague coloured region alone is not a target sighting.


def test_measured_type_and_partial_paint_can_guide_observation_without_a_target_text_hit():
    image=np.full((100,100,3),[200,0,0],np.uint8)
    image[:25]=[220,220,220];image[70:]=[20,20,20]
    _,hints=observer(image,text=.1,fields={'vehicle_type_evidence':{'candidate':'suv'}})
    assert len(hints)==1 and hints[0][2]['strength']==.35


def test_matching_but_low_confidence_colour_is_not_mistaken_for_strict_evidence():
    image=np.full((100,100,3),[200,0,0],np.uint8)
    image[:45]=[220,220,220];image[65:]=[20,20,20]
    _,hints=observer(image,text=.4,fields={'vehicle_type':'suv','vehicle_type_status':'confirmed',
        'vehicle_type_confidence':.9,'vehicle_type_evidence':{'candidate':'suv'}})
    assert len(hints)==1 and hints[0][2]['purpose']=='safe_observation_only'


def test_strong_opposing_type_cannot_contribute_a_weak_target_hint():
    _,hints=observer(fields={'vehicle_type':'unknown','vehicle_type_evidence':{'latest_winner':'sedan'}},text=.99)
    assert not hints


def test_weak_direction_needs_two_independent_real_frames_and_same_query():
    scorer=ObservationScorer();request=parse_target('white suv')
    assert scorer.observe_bearings(hint_packet(),request,50.,30.)
    clue=next(iter(scorer.bearings.values()))
    assert not reliable_bearing(clue,50.,30.)
    assert not scorer.observe_bearings(hint_packet(),request,50.,30.)
    # Camera movement does not break accumulation for a uniquely mapped car.
    assert scorer.observe_bearings(hint_packet(2.,origin=[3.,0.,-1.5]),request,50.,30.)
    assert len(scorer.bearings)==1
    assert reliable_bearing(next(iter(scorer.bearings.values())),50.,30.)
    assert not reliable_bearing(next(iter(scorer.bearings.values())),61.,30.)
    wrong=ObservationScorer()
    assert not wrong.observe_bearings(hint_packet(),parse_target('white sedan'),50.,30.)
    packet=hint_packet();packet['evidence_kind']='prediction'
    assert not wrong.observe_bearings(packet,request,50.,30.)


def test_different_mapped_vehicles_never_supply_each_others_confirmation_frames():
    scorer=ObservationScorer();request=parse_target('white suv')
    scorer.observe_bearings(hint_packet(identity='vehicle_01'),request,50.,30.)
    scorer.observe_bearings(hint_packet(2.,identity='vehicle_02'),request,50.,30.)
    assert all(c['supporting_frames']==1 for c in scorer.bearings.values())


@pytest.mark.parametrize('attribute',['color','type'])
def test_opposing_real_attributes_revoke_only_the_matching_weak_instance(attribute):
    scorer=ObservationScorer();request=parse_target('white suv')
    for stamp,identity in [(1.,'vehicle_01'),(2.,'vehicle_01'),(3.,'vehicle_02'),(4.,'vehicle_02')]:
        scorer.observe_bearings(hint_packet(stamp,identity=identity),request,50.,30.)
    packet=hint_packet(5.)
    if attribute=='color':packet['candidates'][0].update(color='blue',color_confidence=.9)
    else:packet['candidates'][0]['vehicle_type_evidence']={'latest_winner':'sedan'}
    # A positive and a conflicting view in the same frame cannot resurrect it.
    packet['candidates'].insert(0,hint_packet(5.)['candidates'][0])
    assert not scorer.observe_bearings(packet,request,50.,30.)
    assert ('observation','vehicle_01') not in scorer.bearings
    assert ('observation','vehicle_02') in scorer.bearings


def test_metadata_does_not_allow_wrong_categories_to_supply_observation_hints():
    scorer=ObservationScorer();packet=hint_packet();packet['candidates'][0]['class_name']='column'
    assert not scorer.observe_bearings(packet,parse_target('white suv'),50.,30.)


def test_raw_bearings_keep_map_identity_without_extracting_orb_features():
    from exploration_wildos.search_visual import SearchVisualCandidates,direction_snapshots
    _,hints=observer();d,mask,hint=hints[0]
    provider=SearchVisualCandidates(clock=lambda:50.)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    provider.publish(np.full((100,100,3),220,np.uint8),[d],masks=[mask],timestamp=1.,
        camera_intrinsics=np.array([[100,0,50],[0,100,50],[0,0,1]],float),camera_pose_world=pose,
        mapping_associations=[dict(box=d.box,identity='vehicle_01',aliases=['vehicle_01'])],
        observation_annotations=[(d,hint)])
    candidate=direction_snapshots(provider)[0]['candidates'][0]
    assert candidate['mapped_identity']=='vehicle_01' and candidate['observation_hint']==hint
    assert 'features' not in candidate and 'mask_grid' not in candidate


def test_weak_observation_selects_only_real_safe_frontiers_and_no_zero_motion_goal():
    manager,g,current,_=prepared()
    scorer=manager.task_scorer=ObservationScorer();manager.task_clock=lambda:50.
    request=parse_target('white suv')
    for stamp in (1.,2.):scorer.observe_bearings(hint_packet(stamp),request,50.,30.)
    choices,_,_=manager.update(g,current,current,0.,set())
    assert choices and manager.diagnostics['direction_filter']['active']
    assert manager.diagnostics['direction_filter']['observation_only']
    for key,point in choices:
        assert np.linalg.norm(point[:2]-current[:2])>g.config.arrival_tolerance
        assert all(g.segment_free(a,b) for a,b in zip(manager.paths[key],manager.paths[key][1:]))
    g.free.clear()
    assert not manager.update(g,current,current,0.,set())[0]


@pytest.mark.parametrize('offset',[0.,.023,.05])
def test_already_reached_graph_node_is_filtered_without_marking_it_visited(offset):
    manager,g,current,choices=prepared()
    key,point=choices[0]
    visited=deepcopy(manager.visited)
    again,_,_=manager.update(g,point+np.array([offset,0.,0.]),current,0.,set())
    assert key not in dict(again)
    assert manager.diagnostics['zero_motion_candidates_skipped']>0
    assert manager.visited==visited
    assert manager.regions  # Unobserved space wasn't falsely declared covered.


def probing_scene(tiny=False):
    image=np.full((120,300,3),[220,220,220],np.uint8)
    cars=[Detection((x,20,x+60,90),.95,'car') for x in (10,110,210)]
    if tiny:cars[0]=Detection((10,20,60,40),.95,'car')
    inner=NS(config=Config(),masks=[])
    from exploration_wildos.search_vehicle_types import TYPE_PROMPTS
    def detect(picture):
        if inner.config.class_prompts==Config().class_prompts:items=cars
        elif inner.config.class_prompts==TYPE_PROMPTS:
            h,w=picture.shape[:2];items=[Detection((0,0,w,h),.92,'sport utility vehicle')]
        else:items=[]
        inner.masks=[np.ones(picture.shape[:2],bool) for _ in items]
        return items
    inner.detect=detect
    detector=SearchDetector(inner,parse_target('white suv'))
    policy=SearchVehicleTypes()
    mapper=NS(search_vehicle_types=policy,_vehicles=NS(canonical_id=lambda i:i),last_observation_batch=None)
    def frame(stamp,identities=None):
        detections=detector.detect(image)
        chosen=detector.type_candidates[0][0]
        mapper.last_observation_batch=([],[],[],stamp,identities or [1,2,3])
        detector.refine_vehicle_types(mapper,detections)
        return chosen
    return detector,policy,cars,frame


def test_three_vehicle_scene_finishes_one_consensus_before_rotating():
    detector,policy,cars,frame=probing_scene()
    assert [frame(t).box for t in (1.,2.,3.,4.)]==[cars[i].box for i in (0,0,0,1)]
    assert policy.decision(1,4.)['vehicle_type']=='suv'
    assert detector.perception_metrics['type_probe']['identity']=='vehicle_02'


def test_tiny_vehicle_does_not_waste_the_only_type_probe():
    _,_,cars,frame=probing_scene(tiny=True)
    assert frame(1.).box==cars[1].box


def test_ambiguous_colour_and_requested_type_share_one_auxiliary_roi_per_image():
    from test_search_perception import colored_scene
    detector,inner,image,_=colored_scene()
    detector.pending_request=parse_target('white suv')
    for expected in ('color_probe','type_probe'):
        detector.detect(image)
        stages=detector.perception_metrics['stages_ms']
        assert expected in stages
        assert not {'color_probe','type_probe'}<=stages.keys()
        assert len(detector.masks)==3


def test_probe_continuity_does_not_transfer_votes_when_map_identity_changes():
    _,policy,_,frame=probing_scene()
    frame(1.);frame(2.,[4,2,3])
    assert len(policy.frames[1])==len(policy.frames[4])==1
    assert policy.decision(4,2.)['vehicle_type']=='unknown'


def test_pinned_instance_gets_new_type_probes_without_rotating_to_other_same_colour_cars():
    detector,_,cars,frame=probing_scene()
    detector.target_tracking=NS(should_detect=lambda:True,queried=lambda _:None,
        snapshot=lambda:{'target_id':'vehicle_03'})
    frame(1.)  # The first real association supplies the pinned instance's box.
    assert frame(2.).box==cars[2].box
    assert frame(3.).box==cars[2].box


def test_ambiguous_map_association_breaks_the_probe_focus():
    detector,_,_,frame=probing_scene()
    frame(1.);assert detector._type_focus is not None
    detector.type_candidates=[(Detection((10,20,70,90),.9,'car'),evidence())]
    mapper=NS(search_vehicle_types=SearchVehicleTypes(),_vehicles=NS(canonical_id=lambda i:i),
              last_observation_batch=([],[],[],2.,[1,2]))
    same=Detection((10,20,70,90),.9,'car')
    detector.refine_vehicle_types(mapper,[same,same])
    assert detector._type_focus is None


def test_slow_real_probe_cadence_can_confirm_without_lowering_score_or_frame_threshold():
    policy=SearchVehicleTypes()
    for stamp in (0.,20.,40.):policy.observe(1,stamp,evidence())
    assert policy.decision(1,40.)['vehicle_type']=='suv'
    assert policy.decision(1,40.)['supporting_frames']==3
    assert policy.decision(1,71.)['vehicle_type']=='unknown'
    policy.observe(1,41.,evidence('sedan'))
    assert policy.decision(1,41.)['vehicle_type']=='unknown'


class Processor:
    def __init__(self):self.calls=0;self.decodes=0
    def set_image(self,image):
        self.calls+=1
        return {'embedding':image.size}
    def reset_all_prompts(self,state):
        for key in list(state):
            if key!='embedding':del state[key]
    def set_confidence_threshold(self,value):pass
    def set_text_prompt(self,*,prompt,state):
        self.decodes+=1;w,h=state['embedding']
        state.update(boxes=torch.tensor([[0.,0.,float(w),float(h)]]),
            scores=torch.tensor([.9-self.decodes*.01]),masks=torch.ones((1,h,w),dtype=torch.bool))
        return state


def test_image_cache_reuses_only_exact_image_features_and_discards_prompt_outputs():
    processor=Processor();cache=ImageEmbeddingCache(processor)
    image=Image.fromarray(np.zeros((8,10,3),np.uint8))
    first=processor.set_image(image);first['scores']=[.99]
    cache.release_prompts()
    second=processor.set_image(image.copy())
    assert first is second and 'scores' not in second and processor.calls==1
    image.putpixel((0,0),(1,0,0));processor.set_image(image)
    assert processor.calls==2 and cache.report()['retained_images']==1
    processor.set_image(Image.fromarray(np.zeros((10,8,3),np.uint8)))
    assert processor.calls==3
    cache.clear();assert cache.state is None


def test_cached_search_service_still_decodes_every_real_request_and_clears_on_failure():
    from tools.sam3_search_service import SearchSAM3,InferenceGate
    engine=object.__new__(SearchSAM3)
    engine.torch=torch;engine.device='cpu';engine.gate=InferenceGate();engine.metadata={}
    engine.processor=Processor();engine.image_cache=ImageEmbeddingCache(engine.processor)
    image=np.zeros((8,10,3),np.uint8)
    a=engine.predict(image,['car'],.25);b=engine.predict(image,['suv'],.25)
    assert engine.processor.calls==1 and engine.processor.decodes==2
    assert a['scores'][0]!=b['scores'][0] and b['labels'].tolist()==['suv']
    assert set(engine.image_cache.state)=={'embedding'}
    encode=engine.processor.set_text_prompt
    engine.processor.set_text_prompt=Mock(side_effect=RuntimeError('model error'))
    with pytest.raises(RuntimeError):engine.predict(image,['car'],.25)
    assert engine.image_cache.state is None and not engine.gate.busy
    engine.processor.set_text_prompt=encode;engine.predict(image,['car'],.25)
    assert engine.processor.calls==2


def test_geometry_exports_reuse_one_update_and_cannot_be_mutated_by_callers():
    state={'position':1};build=Mock(side_effect=lambda n=1:[{'position':[state['position']],'last_seen':3.}])
    mapper=NS(update=lambda **kwargs:state.update(**kwargs),semantic_map_records=build)
    cache=SearchFrameRecords();cache.attach(mapper)
    first=mapper.semantic_map_records();first[0]['position'][0]=99
    assert mapper.semantic_map_records()[0]['position']==[1] and build.call_count==1
    mapper.semantic_map_records(3);assert build.call_count==2
    mapper.update(position=2)
    assert mapper.semantic_map_records()[0]['position']==[2] and build.call_count==3
    assert cache.report()['hits']>=1


def test_type_attributes_stay_live_while_geometry_is_cached():
    base=dict(runtime_instance_id='vehicle_01',position_world=[1,2,3],last_seen=3.,color='unknown')
    build=Mock(return_value=[base])
    mapper=NS(update=lambda:None,semantic_map_records=build,_vehicles=NS(canonical_id=lambda i:i))
    cache=SearchFrameRecords();cache.attach(mapper)
    policy=SearchVehicleTypes();policy.attach(mapper)
    assert mapper.semantic_map_records()[0]['vehicle_type']=='unknown'
    for stamp in (1.,2.,3.):policy.observe(1,stamp,evidence())
    assert mapper.semantic_map_records()[0]['vehicle_type']=='suv'
    assert build.call_count==1


def test_colour_attributes_stay_live_while_geometry_is_cached():
    from exploration_wildos.search_colors import SearchColors
    base=dict(runtime_instance_id='vehicle_01',position_world=[1,2,3],last_seen=3.,
              color='unknown',color_confidence=0.)
    build=Mock(return_value=[base])
    mapper=NS(update=lambda:None,semantic_map_records=build,_vehicles=NS(canonical_id=lambda i:i))
    cache=SearchFrameRecords();cache.attach(mapper)
    policy=SearchColors();policy.attach(mapper)
    assert mapper.semantic_map_records()[0]['color']=='unknown'
    for stamp in (1.,2.,3.):policy.observe(1,stamp,{'red':.9,'black':.1})
    assert mapper.semantic_map_records()[0]['color']=='red'
    assert build.call_count==1
