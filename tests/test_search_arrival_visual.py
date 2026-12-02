"""Independent arrival review, spatial association and bounded reference chains."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from test_search_image_identity import image
from exploration_wildos.search_arrival_visual import ArrivalVisualReview, project_box
from exploration_wildos.search_image_identity import extract_features
from exploration_wildos.search_image_identity import ImageIdentityStore
from exploration_wildos.search_visual import SearchVisualCandidates
from navigation.target import SemanticTargetRequest


def target(identity='vehicle_05', x=0.):
    return dict(runtime_instance_id=identity,class_name='car',color='red',color_confidence=.9,
        confidence=.9,observation_count=8,last_seen=1.,position_world=[x,0.,8.],
        bbox_3d=dict(min=[x-1.,-.6,7.],max=[x+1.,.6,9.]))


def packet(stamp, *, z=0., mapped='vehicle_05', features=None, color='red', empty=False):
    pose=np.eye(4);pose[2,3]=z
    p=dict(timestamp=stamp,completed_at=stamp,image_size=[200,120],
        camera_intrinsics=[[100.,0.,100.],[0.,100.,60.],[0.,0.,1.]],
        camera_pose_world=pose.tolist(),candidates=[])
    box=project_box(target(),p)
    xs=(np.arange(72)+.5)*200/72;ys=(np.arange(40)+.5)*120/40
    mask=((xs[None,:]>=box[0])&(xs[None,:]<=box[2])&
          (ys[:,None]>=box[1])&(ys[:,None]<=box[3]))
    if not empty:
        p['candidates']=[dict(class_name='car',color=color,color_confidence=.9,confidence=.9,
            mapped_identity=mapped,box=box,mask_grid=mask.tolist(),features=features)]
    return p


def setup(required=3, store=None):
    packets=[]
    provider=NS(review_snapshots=lambda after, not_before:deepcopy([
        p for p in packets if p['timestamp']>after and p['timestamp']>=not_before]))
    review=ArrivalVisualReview(provider,SemanticTargetRequest(class_name='vehicle',color='red',
        instance_id='vehicle_05'),target(),identity_store=store,required=required)
    return review,packets


def test_image_only_site_review_passes_without_orb_or_new_depth_localization():
    review,packets=setup()
    review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        packets.append(packet(stamp,mapped=None))
        assert review.poll(stamp,records=(),current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed
    assert not review.identity_confirmed
    assert review.report()['accepted_frames']==3
    assert not review.gallery  # No geometry identity invented from image-only evidence.
    assert review.trace[-1]['mapped_identity'] is None


def test_pinned_target_after_first_four_detections_is_still_reviewed():
    review,packets=setup();review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        p=packet(stamp)
        actual=p['candidates'][0]
        others=[dict(actual,mapped_identity=f'vehicle_{i:02d}',box=[0,0,10,10]) for i in [1,2,3,4,6]]
        p['candidates']=others+[actual]
        packets.append(p)
        review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed


def test_instance_only_request_still_requires_pinned_objects_class():
    review,packets=setup()
    review.request=SemanticTargetRequest(instance_id='vehicle_05')
    review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        p=packet(stamp,mapped=None)
        p['candidates'][0]['class_name']='column'
        packets.append(p)
        review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert not review.visual_confirmed


@pytest.mark.parametrize('mode',['wrong_color','wrong_id','mask','rival','duplicate_box','moving','offset'])
def test_wrong_or_ambiguous_evidence_cannot_pass_site_review(mode):
    review,packets=setup();review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        p=packet(stamp)
        records=[]
        if mode=='wrong_color':p['candidates'][0]['color']='blue'
        if mode=='wrong_id':p['candidates'][0]['mapped_identity']='vehicle_06'
        if mode=='mask':p['candidates'][0]['mask_grid']=np.zeros((40,72)).tolist()
        if mode=='rival':records=[target('vehicle_06',x=.05)]
        if mode=='duplicate_box':p['candidates'].append(deepcopy(p['candidates'][0]))
        packets.append(p)
        review.poll(stamp,records=records,current=[1.,0.,0.] if mode=='offset' else np.zeros(3),
                    stopped=mode!='moving',epoch=0)
    assert not review.visual_confirmed and not review.identity_confirmed
    assert not review.review_frames


def test_repeated_old_empty_and_frame_changed_packets_do_not_forge_three_views():
    review,packets=setup();review.arrive([0.,0.,0.],10.)
    packets.append(packet(9.))
    review.poll(9.,current=np.zeros(3),stopped=True,epoch=0)
    assert not review.review_frames
    packets.append(packet(11.))
    review.poll(11.,current=np.zeros(3),stopped=True,epoch=0)
    for _ in range(5):assert not review.poll(11.,current=np.zeros(3),stopped=True,epoch=0)
    assert len(review.review_frames)==1
    packets.append(packet(12.,empty=True))
    review.poll(12.,current=np.zeros(3),stopped=True,epoch=0)
    assert len(review.review_frames)==1  # A brief miss occupies a window slot, not a reset.
    packets.append(packet(13.))
    review.poll(40.,current=np.zeros(3),stopped=True,epoch=0)
    assert review.latest_reason=='stale_image' and not review.visual_confirmed
    assert review.poll(41.,current=np.zeros(3),stopped=True,epoch=1)
    assert review.latest_reason=='map_frame_changed'


def test_far_middle_near_reference_chain_and_identity_use_independent_frames():
    features=extract_features(image(),np.ones((240,320)))
    review,packets=setup()
    for stamp,z in [(1.,0.),(2.,2.),(3.,4.5),(4.,5.)]:
        packets.append(packet(stamp,z=z,features=features))
        review.poll(stamp,epoch=0)
    assert {s['distance_band'] for s in review.gallery}=={'far','middle','near'}
    review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        packets.append(packet(stamp,z=5.,mapped=None,features=features))
        review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed and review.identity_confirmed
    assert review.report()['identity_frames']==3
    assert len(review.gallery)<=12
    assert all('features' not in s for s in review.report()['reference_gallery'])


def test_matching_local_views_without_far_identity_link_do_not_confirm_identity():
    far=extract_features(image(1),np.ones((240,320)))
    near=extract_features(image(9),np.ones((240,320)))
    review,packets=setup()
    packets.append(packet(1.,features=far));review.poll(1.,epoch=0)
    packets.append(packet(2.,z=2.,features=near));review.poll(2.,epoch=0)
    review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        packets.append(packet(stamp,z=2.,features=near))
        review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed and not review.identity_confirmed
    assert any(not s['rooted'] for s in review.gallery)
    assert review.identity_reason=='local_appearance_only'


def test_rival_identical_appearance_blocks_identity_but_not_unique_spatial_review():
    features=extract_features(image(),np.ones((240,320)))
    review,packets=setup(store=NS(competitor_references=lambda identities:[features]))
    packets.append(packet(1.,features=features));review.poll(1.,epoch=0)
    review.arrive([0.,0.,0.],10.)
    for stamp in [11.,12.,13.]:
        packets.append(packet(stamp,features=features))
        review.poll(stamp,current=np.zeros(3),stopped=True,epoch=0)
    assert review.visual_confirmed and not review.identity_confirmed


def test_publish_preserves_image_evidence_when_no_mapped_instance_or_depth_exists():
    p=SearchVisualCandidates(clock=lambda:20.)
    p.review_enabled=p.keep_history=True
    rgb=np.zeros((120,200,3),np.uint8);rgb[:,:,2]=200
    k=np.array([[100,0,100],[0,100,60],[0,0,1]],float)
    p.publish(rgb,[NS(class_name='car',confidence=.9,box=[80,48,120,72])],
        timestamp=11.,camera_intrinsics=k,
        camera_pose_world=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float),
        masks=[np.ones((120,200))])
    snapshot=p.snapshot();candidate=snapshot['candidates'][0]
    assert candidate['mapped_identity'] is None
    assert candidate['box']==[80.,48.,120.,72.]
    assert np.count_nonzero(candidate['mask_grid'])>0
    assert snapshot['image_size']==[200,120]
    assert p.review_snapshots(10.,10.)[0]['timestamp']==11.
    assert not p.review_snapshots(11.,10.)
    p.publish(rgb,[],timestamp=12.,camera_intrinsics=k,camera_pose_world=np.eye(4))
    assert p.review_snapshots(11.,10.)[0]['candidates']==[]


def test_projection_rejects_behind_camera_and_invalid_calibration():
    p=packet(1.)
    p['camera_pose_world'][2][3]=10.
    assert project_box(target(),p) is None


def test_capture_keeps_all_mapping_objects_and_publishes_unlocalized_target_image():
    p=SearchVisualCandidates(clock=lambda:20.)
    p.review_enabled=p.keep_history=True
    p.image_identity=ImageIdentityStore()
    rgb=np.zeros((120,200,3),np.uint8);rgb[:,:,2]=200
    vehicle=NS(class_name='car',confidence=.9,box=[80,48,120,72])
    column=NS(class_name='column',confidence=.9,box=[10,5,40,110])
    segment=Mock(return_value=(rgb,None))
    mapper=NS(last_observation_batch=([],[],[],11.,[None,None]),navigation_records=lambda:[])
    worker=NS(segmenter=NS(segment=segment,mapper=mapper),detector=NS(
        refine_colors=Mock(),refine_vehicle_types=Mock(),vehicle_type_annotations=[],perception_metrics={},
        vehicle_type_fields=lambda d:{},request=SemanticTargetRequest(class_name='vehicle',color='red'),
        visual_detections=[vehicle],visual_masks=[np.ones((120,200))],draw=lambda *args:rgb,
        color_candidates=[],visual_color_evidence=[],target_tracking=None))
    p.attach(worker)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    worker.segmenter.segment(rgb,[vehicle,column],timestamp=11.,masks=[np.ones((120,200))]*2,
        camera_intrinsics=np.array([[100,0,100],[0,100,60],[0,0,1]],float),camera_pose_world=pose)
    assert segment.call_args.args[1]==[vehicle,column]
    candidate=p.snapshot()['candidates'][0]
    assert candidate['mapped_identity'] is None and candidate['color']=='red'
    assert candidate['box']==[80.,48.,120.,72.]
    p=packet(1.);p['camera_intrinsics'][0][0]=float('nan')
    assert project_box(target(),p) is None
