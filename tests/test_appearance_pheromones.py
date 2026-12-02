"""ORB supplies optional positive exploration hints, never target coordinates."""
from types import SimpleNamespace as NS

import numpy as np

from test_search_image_identity import image, capture
from navigation.target import SemanticTargetRequest
from exploration_wildos.search_image_identity import ImageIdentityStore
from exploration_wildos.task_scoring import ObservationScorer


def record(stamp=11.,identity=1):
    return dict(runtime_instance_id=f'vehicle_{identity:02d}',class_name='car',confidence=.9,
                observation_count=4,last_seen=stamp,color='red',color_confidence=.9,
                position_world=[2.,0.,-1.5],bbox_3d={'min':[1.,-.5,-2.], 'max':[3.,.5,0.]})


def request():
    return SemanticTargetRequest(class_name='vehicle',color='red')


def hint(stamp=11.,quality=.8):
    r=request()
    return dict(passed=True,source='orb_appearance_bearing',target_id='vehicle_01',
        aliases=['vehicle_01'],quality=quality,score=.2,inliers=30,timestamp=stamp,
        reference_timestamps=[stamp-1.],
        query=[r.class_name,r.color,r.instance_id,r.near_instance_id,r.near_distance])


def snapshot(stamp=11.,completed=0.,appearance=True):
    return dict(timestamp=stamp,completed_at=completed,candidates=[dict(class_name='car',
        confidence=.9,color='red',color_confidence=.9,camera_position=[0.,0.,-1.5],
        bearing_world=0.,appearance=hint(stamp) if appearance else None)])


def test_positive_appearance_increases_only_matching_direction_with_small_cap():
    scorer=ObservationScorer()
    assert scorer.observe_appearance(snapshot(),request(),0.)
    ahead=scorer.score(2.,[5.,0.,-1.5],0.)
    assert 2.<ahead['score']<=2.2
    assert 0.<ahead['appearance_bonus']<=.1
    assert ahead['scoring_reason']=='target_appearance_pheromone'
    assert scorer.score(2.,[-5.,0.,-1.5],0.)['score']==2.
    assert scorer.score(2.,[0.,5.,-1.5],0.)['score']==2.
    assert not scorer.clues and not scorer.bearings  # no 3D target or primary bearing invented


def test_no_match_has_no_penalty_and_cannot_refresh_previous_deposit():
    scorer=ObservationScorer()
    assert scorer.observe_appearance(snapshot(),request(),0.)
    original=scorer.score(1.,[5.,0.,-1.5],0.)['score']
    assert not scorer.observe_appearance(snapshot(),request(),2.)
    assert not scorer.observe_appearance(snapshot(12.,completed=2.,appearance=False),request(),2.)
    assert 1.<scorer.score(1.,[5.,0.,-1.5],2.)['score']<original
    assert scorer.score(1.,[5.,0.,-1.5],12.)['score']==1.


def test_wrong_query_color_ignored_target_and_old_snapshot_cannot_reinforce():
    assert not ObservationScorer().observe_appearance(snapshot(),
        SemanticTargetRequest(class_name='vehicle',color='blue'),0.)
    assert not ObservationScorer().observe_appearance(snapshot(),request(),13.,30.)
    scorer=ObservationScorer()
    scorer.observe_appearance(snapshot(),request(),0.)
    assert not scorer.observe_appearance(snapshot(),request(),1.,ignored={'vehicle_01'})
    assert not scorer.appearances
    scorer=ObservationScorer()
    scorer.observe_appearance(snapshot(),request(),0.)
    scorer.reject(record(),11.,0.)
    assert not scorer.appearances
    assert not scorer.observe_appearance(snapshot(12.,completed=1.),request(),1.)


def test_zero_bonus_and_combined_semantic_bonus_remain_bounded():
    scorer=ObservationScorer(weight=0.)
    scorer.observe_appearance(snapshot(),request(),0.)
    result=scorer.score(3.,[1.,0.,-1.5],0.)
    assert result['score']==3. and result['appearance_support']==0.
    scorer=ObservationScorer()
    scorer.observe([record()],11.,0.)
    scorer.observe_appearance(snapshot(),request(),0.)
    assert scorer.score(3.,[2.,0.,-1.5],0.)['score']<=4.5


def test_current_frame_cannot_match_itself_and_mismatch_cannot_emit_pheromone():
    store=ImageIdentityStore()
    capture(store,10.,image())
    assert not store.guidance([record(10.)],request(),10.,np.zeros(3))
    capture(store,11.,image())
    result=store.guidance([record()],request(),11.,np.zeros(3))
    assert result['vehicle_01']['passed']
    assert all(stamp<11. for stamp in result['vehicle_01']['reference_timestamps'])
    capture(store,12.,image(9))
    assert not store.guidance([record(12.)],request(),12.,np.zeros(3))


def test_ambiguous_identical_vehicles_do_not_emit_identity_hint():
    store=ImageIdentityStore()
    records=[record(10.,1),record(10.,2)]
    mapper=NS(last_observation_batch=(['car','car'],[.9,.9],[None,None],10.,[1,2]),
              navigation_records=lambda:records)
    detections=[NS(class_name='car',box=[0,0,320,240]),NS(class_name='car',box=[0,0,320,240])]
    masks=[np.ones((240,320)),np.ones((240,320))]
    store.capture(image(),detections,masks,mapper,10.)
    records[:]=[record(11.,1),record(11.,2)]
    mapper.last_observation_batch=(['car','car'],[.9,.9],[None,None],11.,[1,2])
    store.capture(image(),detections,masks,mapper,11.)
    assert not store.guidance(records,request(),11.,np.zeros(3))


def test_features_are_bounded_to_vehicle_box_even_with_oversized_model_mask():
    store=ImageIdentityStore()
    mapper=NS(last_observation_batch=(['car'],[.9],[None],10.,[1]),navigation_records=lambda:[record(10.)])
    store.capture(image(),[NS(class_name='car',box=[80,60,240,180])],
                  [np.ones((240,320))],mapper,10.)
    points=store.reference(record(),10.)[0]['features']['points']
    assert np.max(points[:,0])<160 and np.max(points[:,1])<120


def test_positive_hint_does_not_activate_primary_direction_filter_alone():
    from exploration_wildos.search_guidance import direction_first
    scorer=ObservationScorer()
    scorer.observe_appearance(snapshot(),request(),0.)
    details=scorer.score(1.,[5.,0.,-1.5],0.)
    details.update(novel_frontier_cells=2,selection_cost_m=5.)
    manager=NS(task_scorer=scorer,_priority_cell_area=1.,scores={'safe':details})
    choices,state=direction_first(manager,['safe'],0.)
    assert choices==['safe'] and not state['active']


def test_appearance_is_only_a_tiebreaker_inside_primary_progress_group():
    from test_target_progress_scoring import direction_manager
    from exploration_wildos.search_guidance import direction_first
    manager=direction_manager({'plain':[8.,0.,-1.5],'matched':[8.,0.,-1.5],'near':[1.,0.,-1.5]})
    manager.scores['matched']['appearance_support']=.8
    choices,state=direction_first(manager,list(manager.candidates),0.)
    assert choices[0]=='matched' and 'near' not in choices
    assert state['mode']=='forward_progress'


def test_self_frame_or_insufficient_match_metadata_cannot_deposit():
    for invalid in ['self','few_inliers','missing_reference']:
        packet=snapshot()
        evidence=packet['candidates'][0]['appearance']
        if invalid=='self':evidence['reference_timestamps']=[packet['timestamp']]
        elif invalid=='few_inliers':evidence['inliers']=2
        else:evidence['reference_timestamps']=[]
        assert not ObservationScorer().observe_appearance(packet,request(),0.)


def test_capture_publish_and_task_consume_appearance_without_navigating_from_it(tmp_path):
    from exploration_wildos.search_visual import SearchVisualCandidates
    from test_target_driven_search import setup_task
    texture=image()[:,:,0]
    picture=np.stack((texture//4,texture//4,np.minimum(texture.astype(int)+70,255).astype(np.uint8)),axis=-1)
    detection=NS(class_name='car',box=[0,0,320,240],confidence=.9)
    rows=[record(10.)]
    mapper=NS(last_observation_batch=(['car'],[.9],[None],10.,[1]),
              navigation_records=lambda:rows,_vehicles=NS(canonical_id=lambda i:i))
    identity=ImageIdentityStore()
    identity.capture(picture,[detection],[np.ones((240,320))],mapper,10.)
    def segment(image,detections,**kwargs):
        rows[:]=[record(kwargs['timestamp'])]
        mapper.last_observation_batch=(['car'],[.9],[None],kwargs['timestamp'],[1])
        return image,1
    detector=NS(request=request(),visual_detections=[detection],visual_masks=[np.ones((240,320))],
                visual_color_evidence=[],color_candidates=[],draw=lambda image,ds:image,
                refine_colors=lambda *args:None,refine_vehicle_types=lambda *args:None,
                vehicle_type_annotations=[],vehicle_type_fields=lambda d:{},perception_metrics={},target_tracking=None)
    worker=NS(detector=detector,segmenter=NS(segment=segment,mapper=mapper))
    store=SearchVisualCandidates(clock=lambda:50.)
    store.image_identity=identity
    store.attach(worker)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    worker.segmenter.segment(picture,[detection],masks=[np.ones((240,320))],timestamp=11.,
        camera_pose_world=pose,camera_intrinsics=np.array([[100,0,160],[0,100,120],[0,0,1]]))
    assert store.snapshot()['candidates'][0]['appearance']['passed']
    task,e,nav=setup_task(tmp_path)
    task.request=request()
    task.session.visual_candidates=store
    assert task.step(e) is None
    assert task.scorer.appearances and task.discovered
    assert not task.localized
    nav.run.assert_not_called()
