"""Contrastive SAM3 evidence helps uncertain paint pixels without prompt copying."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_search_perception import Config
from detections.object_detect import Detection
from exploration_wildos.search_colors import SearchColors
from exploration_wildos.search_perception import SearchDetector, observed_color_scores
from exploration_wildos.search_visual import SearchVisualCandidates
from navigation.target import SemanticTargetRequest


def text(color='red', **scores):
    values={color:.92, 'gray':.2} if color!='gray' else {'gray':.92,'black':.2}
    values.update(scores)
    return dict(source='sam3_contrastive_roi',queried_colors=list(values),scores=values,
                detected_colors=list(values))


def test_three_text_comparisons_rescue_muted_red_instead_of_pixel_majority():
    p=SearchColors()
    for stamp in range(3):
        p.observe(5,stamp,{'gray':.55,'red':.3,'black':.15})
        p.observe_text(5,stamp,text())
        result=p.decision(5)
        assert (result['color']=='red') == (stamp==2)
    assert result['basis']=='semantic_pixel_temporal_fusion'
    assert result['reason']=='sam3_contrastive_multi_frame'
    assert result['sam3_support_frames']==3
    assert result['pixel_distribution']['red']==.3
    assert result['sam3_latest_evidence']['scores']['red']==.92


@pytest.mark.parametrize('color',['red','blue','green','yellow','orange','purple','brown','black','white','gray'])
def test_fusion_rule_applies_to_any_requested_color(color):
    p=SearchColors()
    other='gray' if color not in ('gray','black') else 'white'
    pixels={color:.3,other:.5,('black' if color not in ('black',other) else 'gray'):.2}
    evidence=dict(source='sam3_contrastive_roi',queried_colors=[color,other],
                  scores={color:.92,other:.2},detected_colors=[color,other])
    for stamp in range(3):
        p.observe(1,stamp,pixels)
        p.observe_text(1,stamp,evidence)
    assert p.decision(1)['color']==color


def test_requested_label_without_contrast_or_with_equal_competitors_cannot_force_red():
    for evidence in [dict(source='requested_prompt',color='red',confidence=.99),
                     dict(source='sam3_contrastive_roi',queried_colors=['red'],scores={'red':.99},detected_colors=['red']),
                     text(gray=.9)]:
        p=SearchColors()
        for stamp in range(4):
            p.observe(1,stamp,{'red':.3,'gray':.55,'black':.15})
            p.observe_text(1,stamp,evidence)
        assert p.decision(1)['color']!='red'


def test_strong_blue_or_black_pixels_cannot_be_falsely_forced_red():
    for pixels in [{'blue':.9,'red':.1},{'black':1.}]:
        p=SearchColors()
        for stamp in range(8):
            p.observe(1,stamp,pixels)
            p.observe_text(1,stamp,text())
        assert p.decision(1)['color']!='red'


def test_brief_neutral_uncertainty_preserves_color_but_does_not_extend_forever():
    p=SearchColors()
    for stamp in range(3):
        p.observe(1,stamp,{'red':.8,'black':.2})
        assert p.decision(1)['color']==('red' if stamp==2 else 'unknown')
    for stamp in (3,4):
        p.observe(1,stamp,{'black':.85,'gray':.15})
        result=p.decision(1)
        assert result['color']=='red' and result['retained']
    p.observe(1,5.,{'black':.85,'gray':.15})
    assert p.decision(1)['color']=='unknown'
    for stamp in range(6,15):
        p.observe(1,stamp,{'black':.85,'gray':.15})
        assert p.decision(1)['color']=='unknown'


def test_semantic_support_keeps_known_red_when_windows_dominate_pixels():
    p=SearchColors()
    for stamp in range(3):
        p.observe(1,stamp,{'red':.8,'black':.2})
        p.decision(1)
    for stamp in range(3,15):
        p.observe(1,stamp,{'black':.8,'gray':.2})
        p.observe_text(1,stamp,text(black=.2))
        result=p.decision(1)
    assert result['color']=='red'
    assert result['reason']=='sam3_contrastive_multi_frame'
    assert result['pixel_distribution'].get('red',0.)==0.


def test_clear_conflict_revokes_history_and_old_semantic_votes_cannot_restore_it():
    p=SearchColors()
    for stamp in range(3):
        p.observe(1,stamp,{'red':.3,'gray':.55,'black':.15})
        p.observe_text(1,stamp,text())
        p.decision(1)
    p.observe(1,3.,{'blue':.9,'red':.1})
    assert p.decision(1)['color']=='unknown'
    p.observe(1,4.,{'gray':.5,'red':.3,'black':.2})
    assert p.decision(1)['color']=='unknown'


def test_duplicated_or_wrong_timestamp_text_does_not_create_independent_evidence():
    p=SearchColors()
    p.observe(1,1.,{'red':.3,'gray':.55,'black':.15})
    for _ in range(10):
        p.observe_text(1,1.,text())
        p.observe_text(1,2.,text())
        assert p.decision(1)['color']=='unknown'
    assert len(p.text_frames[1])==1


def fused_setup(equal=False, fail=False, tiny=False):
    inner=NS(config=Config(),masks=[],calls=[])
    image=np.full((60,80,3),100,np.uint8)
    image[10:40,20:30]=(0,0,200)
    box=(20,10,50,40)
    def detect(picture):
        prompts=inner.config.class_prompts
        inner.calls.append((prompts,picture.shape))
        if prompts==Config().class_prompts:
            records=[Detection((0,0,10,50),.8,'column'),Detection(box,.8,'car')]
        elif len(prompts)==4:
            records=[Detection(box,.9,prompts[0])]
        else:
            if fail:raise RuntimeError('contrastive transport failure')
            height,width=picture.shape[:2]
            roi=(0,0,3,3) if tiny else (0,0,width,height)
            records=[Detection(roi,.9 if equal else (.92 if label.startswith('red ') else .2),label)
                     for label in prompts]
        inner.masks=[np.ones(picture.shape[:2],bool) for _ in records]
        return records
    inner.detect=detect
    wrapper=SearchDetector(inner,SemanticTargetRequest(class_name='vehicle',color='red'))
    mapper=NS(search_colors=SearchColors(),_vehicles=NS(canonical_id=lambda i:i))
    return wrapper,inner,image,mapper,box


def run_frame(wrapper,image,mapper,stamp,box):
    records=wrapper.detect(image)
    pixels=observed_color_scores(image,np.ones(image.shape[:2],bool),box)
    mapper.search_colors.observe(5,stamp,pixels)
    mapper.last_observation_batch=(['column','car'],[.8,.8],[],stamp,[None,5])
    wrapper.refine_colors(mapper,records)
    return records


def test_real_pixels_and_model_scores_reach_mapper_preview_and_direction_candidate():
    wrapper,inner,image,mapper,box=fused_setup()
    for stamp in range(3):records=run_frame(wrapper,image,mapper,stamp,box)
    assert mapper.search_colors.decision(5)['color']=='red'
    assert wrapper.target_labels==['red car']
    assert all(mask.shape==image.shape[:2] for mask in wrapper.masks)
    assert len(records)==len(wrapper.masks)==2
    assert inner.config==Config()
    assert len(inner.calls)==9  # background + target + at most one local comparison
    assert all(len(prompts)<=3 for prompts,shape in inner.calls if shape!=image.shape)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    store=SearchVisualCandidates(clock=lambda:3.)
    store.publish(image,wrapper.visual_detections,masks=wrapper.visual_masks,
        color_evidence=wrapper.visual_color_evidence,camera_pose_world=pose,timestamp=2.,
        camera_intrinsics=np.array([[100,0,40],[0,100,30],[0,0,1]]))
    candidate=store.snapshot()['candidates'][0]
    assert candidate['color']=='red' and candidate['pixel_color']=='gray'
    assert candidate['color_evidence']['pixel_distribution']['red']<.5


@pytest.mark.parametrize('equal,tiny',[(True,False),(False,True)])
def test_ambiguous_or_small_unrelated_model_detection_cannot_validate_color(equal,tiny):
    wrapper,inner,image,mapper,box=fused_setup(equal=equal,tiny=tiny)
    for stamp in range(3):run_frame(wrapper,image,mapper,stamp,box)
    assert mapper.search_colors.decision(5)['color']!='red'
    assert not wrapper.visual_detections


def test_probe_failure_restores_config_and_fails_frame_instead_of_publishing_partial_evidence():
    wrapper,inner,image,mapper,box=fused_setup(fail=True)
    with pytest.raises(RuntimeError,match='contrastive transport failure'):
        wrapper.detect(image)
    assert inner.config==Config()
    assert not wrapper.semantic_candidates


def test_overlapping_different_map_instances_do_not_share_semantic_color_evidence():
    wrapper,inner,image,mapper,box=fused_setup()
    for stamp in range(3):
        wrapper.detect(image)
        for identity in (5,6):mapper.search_colors.observe(identity,stamp,{'red':.3,'gray':.55,'black':.15})
        mapper.last_observation_batch=([],[],[],stamp,[5,6])
        wrapper.refine_colors(mapper,[Detection(box,.8,'car'),Detection(box,.8,'car')])
    assert not mapper.search_colors.text_frames
    assert mapper.search_colors.decision(5)['color']!='red'


def test_completed_color_fusion_is_available_before_image_identity_reads_mapper():
    wrapper,inner,image,mapper,box=fused_setup()
    pixels=observed_color_scores(image,np.ones(image.shape[:2],bool),box)
    observed=[]
    stamp=[0.]
    def segment(image,detections,**kwargs):
        mapper.search_colors.observe(5,kwargs['timestamp'],pixels)
        mapper.last_observation_batch=([],[],[],kwargs['timestamp'],[None,5])
        return image,2
    worker=NS(detector=wrapper,segmenter=NS(segment=segment,mapper=mapper))
    store=SearchVisualCandidates()
    store.image_identity=NS(capture=lambda *args:observed.append(mapper.search_colors.decision(5)['color']))
    store.attach(worker)
    for stamp in range(3):
        records=wrapper.detect(image)
        worker.segmenter.segment(image,records,masks=wrapper.masks,timestamp=float(stamp))
    assert observed[-1]=='red'


def test_alias_merge_deduplicates_text_timestamps_and_preserves_canonical_evidence():
    p=SearchColors()
    for identity in (5,6):
        for stamp in range(2):
            p.observe(identity,stamp,{'red':.3,'gray':.55,'black':.15})
            p.observe_text(identity,stamp,text())
    mapper=NS(_vehicles=NS(canonical_id=lambda i:5 if i==6 else i),
        last_observation_batch=None,update=lambda:None,semantic_map_records=lambda:[])
    p.attach(mapper)
    mapper.last_observation_batch=(['car'],[.9],[NS(color_scores={'red':.3,'gray':.55,'black':.15})],2.,[5])
    mapper.update()
    p.observe_text(5,2.,text())
    assert 6 not in p.frames and 6 not in p.text_frames
    assert len(p.text_frames[5])==3
    assert p.decision(5)['color']=='red'


def test_changing_requested_color_does_not_relabel_the_same_red_vehicle():
    wrapper,inner,image,mapper,box=fused_setup()
    for stamp in range(3):run_frame(wrapper,image,mapper,stamp,box)
    assert wrapper.target_labels==['red car']
    wrapper.pending_request=SemanticTargetRequest(class_name='vehicle',color='blue')
    run_frame(wrapper,image,mapper,3.,box)
    assert not wrapper.visual_detections
    assert mapper.search_colors.decision(5)['color']!='blue'
    assert all('blue' not in record.class_name for record in wrapper.visual_detections)
