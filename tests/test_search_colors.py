from types import SimpleNamespace as NS
from exploration_wildos.search_colors import SearchColors


def test_consistent_red_below_sixty_percent_is_supported_by_multiple_frames():
    policy=SearchColors()
    for stamp in range(3):
        policy.observe(6,stamp,{'red':.58,'blue':.22,'black':.2})
    result=policy.decision(6)
    assert result['color']=='red' and result['confidence']>=.6
    assert result['dominant_share']<.6 and result['margin']>.2


def test_repeated_frame_does_not_create_consensus():
    policy=SearchColors()
    for _ in range(10):policy.observe(1,10.,{'red':.59,'blue':.21,'black':.2})
    assert policy.decision(1)['color']=='unknown'
    assert policy.decision(1)['frames']==1


def test_conflicting_or_close_colors_stay_unknown():
    policy=SearchColors()
    for stamp in range(8):
        policy.observe(1,stamp,{'red':.51,'blue':.49})
        policy.observe(2,stamp,{'red':.8,'blue':.2} if stamp%2 else {'blue':.8,'red':.2})
        policy.observe(3,stamp,{})
    assert all(policy.decision(i)['color']=='unknown' for i in (1,2,3))


def test_all_colors_use_same_rule_and_latest_conflict_revokes_old_color():
    policy=SearchColors()
    for stamp in range(8):
        policy.observe(1,stamp,{'blue':.59,'red':.21,'black':.2})
        policy.observe(2,stamp,{'black':.59,'red':.21,'blue':.2})
    assert policy.decision(1)['color']=='blue'
    assert policy.decision(2)['color']=='black'
    policy.observe(1,8.,{'red':.8,'blue':.1,'black':.1})
    assert policy.decision(1)['color']=='unknown'


def test_mapper_integration_uses_existing_ids_and_publishes_color_evidence():
    policy=SearchColors()
    tracker=NS(canonical_id=lambda i:i)
    mapper=NS(_vehicles=tracker,last_observation_batch=None)
    def update(stamp):
        mapper.last_observation_batch=(['car'],[.9],
            [NS(color_scores={'red':.58,'blue':.22,'black':.2})],stamp,[6])
        return [6]
    mapper.update=update
    mapper.semantic_map_records=lambda:[{'runtime_instance_id':'vehicle_06',
        'color':mapper.vehicle_color(6)[0],'color_confidence':mapper.vehicle_color(6)[1]}]
    policy.attach(mapper)
    for stamp in range(3):assert mapper.update(stamp)==[6]
    record=mapper.semantic_map_records()[0]
    assert record['color']=='red'
    assert record['color_evidence']['basis']=='multi_frame_dominance'


def test_mask_preview_can_accept_consensus_but_reject_another_color():
    from test_search_perception import setup
    wrapper,inner,image=setup()
    # Muted red with blue/black patches: a red majority below 60%.
    image[10:40,20:50]=(0,0,200)
    image[10:40,37:44]=(200,0,0)
    image[10:40,44:50]=(35,35,35)
    records=wrapper.detect(image)
    policy=SearchColors()
    for stamp in range(3):policy.observe(6,stamp,{'red':.58,'blue':.22,'black':.2})
    mapper=NS(search_colors=policy,_vehicles=NS(canonical_id=lambda i:i),
        last_observation_batch=([],[],[],2.,[None,6]))
    wrapper.refine_colors(mapper,records)
    assert wrapper.target_labels==['red car']
    for stamp in range(3,11):policy.observe(6,stamp,{'blue':.8,'red':.1,'black':.1})
    wrapper.refine_colors(mapper,records)
    assert not wrapper.visual_detections


def test_alias_merge_combines_only_independent_frames():
    policy=SearchColors()
    policy.observe(6,1.,{'red':.58,'blue':.22,'black':.2})
    policy.observe(6,2.,{'red':.58,'blue':.22,'black':.2})
    mapper=NS(_vehicles=NS(canonical_id=lambda i:2 if i==6 else i),
        last_observation_batch=None,update=lambda:None,
        semantic_map_records=lambda:[])
    policy.attach(mapper)
    mapper.last_observation_batch=(['car'],[.9],
        [NS(color_scores={'red':.58,'blue':.22,'black':.2})],3.,[2])
    mapper.update()
    assert 6 not in policy.frames
    assert policy.decision(2)['frames']==3 and policy.decision(2)['color']=='red'


def test_directional_candidate_uses_consensus_without_falsifying_pixel_share():
    import numpy as np
    from exploration_wildos.search_visual import SearchVisualCandidates
    from test_search_perception import setup
    wrapper,inner,image=setup()
    # Real pixels: 57% red, the rest blue/black.
    image[:]=(0,0,200)
    image[:,46:64]=(200,0,0)
    image[:,64:]=(35,35,35)
    policy=SearchColors()
    for stamp in range(3):policy.observe(1,stamp,{'red':.575,'blue':.225,'black':.2})
    evidence=policy.decision(1)
    store=SearchVisualCandidates(clock=lambda:1.)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    store.publish(image,[NS(box=[0,0,80,60],class_name='car',confidence=.9)],
        masks=[np.ones(image.shape[:2])],timestamp=3.,camera_pose_world=pose,
        camera_intrinsics=np.array([[100,0,40],[0,100,30],[0,0,1]]),
        color_evidence=[evidence])
    candidate=store.snapshot()['candidates'][0]
    assert candidate['color']=='red' and candidate['color_confidence']>=.6
    assert candidate['color_evidence']['dominant_share']<.6
