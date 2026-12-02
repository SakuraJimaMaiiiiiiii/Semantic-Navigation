from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
import test_wildos_live_explore  # noqa: F401 -- installs offline SDK stubs
from detections.object_detect import Detection
from exploration_wildos.search_perception import SearchDetector, target_prompts
from exploration_wildos.search_visual import SearchVisualCandidates
from navigation.target import SemanticTargetRequest


@dataclass(frozen=True)
class Config:
    backend: str = 'sam3'
    class_prompts: tuple = ('car','truck','parking garage structural column')


def setup():
    inner=NS(config=Config(), masks=[], calls=[])
    image=np.zeros((60,80,3),np.uint8)
    image[:,:,2]=200
    column=Detection((0,0,10,50),.8,'column')
    car=Detection((20,10,50,40),.8,'car')
    target=Detection((20,10,50,40),.9,'red car')
    def detect(image):
        inner.calls.append(inner.config.class_prompts)
        records=[column,car] if inner.config.class_prompts==Config().class_prompts else [target]
        inner.masks=[np.ones(image.shape[:2],dtype=bool) for r in records]
        return records
    inner.detect=detect
    wrapper=SearchDetector(inner,SemanticTargetRequest(class_name='vehicle',color='red'))
    return wrapper,inner,image


def test_target_text_is_sent_and_background_prompts_are_preserved():
    wrapper,inner,image=setup()
    records=wrapper.detect(image)
    assert inner.calls==[Config().class_prompts,('red car','red truck','red bus','red van')]
    assert [r.class_name for r in records]==['column','car']
    assert len(wrapper.masks)==len(records)==2  # overlapping target does not duplicate mapping input
    assert [r.class_name for r in wrapper.visual_detections]==['car']
    assert inner.config==Config()


def test_target_only_masks_can_enter_existing_mapper_without_phrase_category():
    wrapper,inner,image=setup()
    def detect(image):
        target=inner.config.class_prompts!=Config().class_prompts
        inner.masks=[np.ones(image.shape[:2],dtype=bool)]
        return [Detection((20,10,50,40),.9,'red car') if target else Detection((0,0,10,50),.8,'column')]
    inner.detect=detect
    records=wrapper.detect(image)
    assert [r.class_name for r in records]==['column','car']
    assert len(wrapper.masks)==2


def test_preview_draws_target_boxes_only():
    wrapper,inner,image=setup()
    records=wrapper.detect(image)
    output=wrapper.draw(image,records)
    np.testing.assert_array_equal(output[:,:12],image[:,:12])  # column region remains raw
    assert not np.array_equal(output[10:41,20:51],image[10:41,20:51])
    np.testing.assert_array_equal(image[:,:,2],200)


def test_capture_keeps_full_mapping_inputs_but_publishes_only_targets():
    wrapper,inner,image=setup()
    records=wrapper.detect(image)
    segment=Mock(return_value=(np.zeros_like(image),2))
    worker=NS(detector=wrapper,segmenter=NS(segment=segment))
    store=SearchVisualCandidates(clock=lambda:1.)
    store.attach(worker)
    pose=np.array([[0,0,1,0],[1,0,0,0],[0,1,0,-1.5],[0,0,0,1]],float)
    preview,count=worker.segmenter.segment(image,records,masks=wrapper.masks,
        timestamp=10.,camera_intrinsics=np.array([[100,0,40],[0,100,30],[0,0,1]],float),
        camera_pose_world=pose)
    assert segment.call_args.args[1] is records
    assert len(segment.call_args.kwargs['masks'])==2
    assert count==2
    assert [r['class_name'] for r in store.snapshot()['candidates']]==['car']
    assert store.snapshot()['candidates'][0]['color']=='red'
    np.testing.assert_array_equal(preview,wrapper.draw(image,records))


def test_transport_failure_restores_background_config_and_does_not_return_partial_frame():
    wrapper,inner,image=setup()
    detect=inner.detect
    def fail(image):
        if inner.config.class_prompts!=Config().class_prompts:
            raise RuntimeError('transport failure')
        return detect(image)
    inner.detect=fail
    with pytest.raises(RuntimeError,match='transport failure'):
        wrapper.detect(image)
    assert inner.config==Config()
    assert not wrapper.visual_detections


def test_instance_number_never_sent_as_sam3_concept():
    assert target_prompts(SemanticTargetRequest(instance_id='vehicle_03'))==('car','truck','bus','van')


def test_new_operator_target_is_applied_at_next_frame_boundary():
    wrapper,inner,image=setup()
    wrapper.pending_request=SemanticTargetRequest(class_name='vehicle',color='black')
    wrapper.detect(image)
    assert inner.calls[-1]==('black car','black truck','black bus','black van')
    assert inner.config==Config()
    assert wrapper.pending_request is None
    assert not wrapper.visual_detections  # red pixels cannot become black by changing the prompt


def colored_scene():
    wrapper,inner,_=setup()
    picture=np.full((80,160,3),100,np.uint8)
    boxes=[(10,10,50,70),(60,10,100,70),(110,10,150,70)]
    for box,color in zip(boxes,[(0,0,200),(200,0,0),(35,35,35)]):
        x1,y1,x2,y2=box
        picture[y1:y2,x1:x2]=color
    def detect(image):
        # Simulate SAM3 returning the requested label for every vehicle.
        label='car' if inner.config.class_prompts==Config().class_prompts else inner.config.class_prompts[0]
        inner.masks=[np.ones(image.shape[:2],dtype=bool) for box in boxes]
        return [Detection(box,.9,label) for box in boxes]
    inner.detect=detect
    return wrapper,inner,picture,boxes


def test_prompt_labels_cannot_turn_blue_and_black_vehicles_red():
    wrapper,inner,picture,boxes=colored_scene()
    records=wrapper.detect(picture)
    assert len(records)==3 and all(r.class_name=='car' for r in records)
    assert [r.box for r in wrapper.visual_detections]==[boxes[0]]
    assert wrapper.target_labels==['red car']
    assert len(wrapper.visual_masks)==1 and len(wrapper.masks)==3


def test_switching_color_red_blue_black_drops_previous_results():
    wrapper,inner,picture,boxes=colored_scene()
    for color,box in zip(('red','blue','black'),boxes):
        wrapper.pending_request=SemanticTargetRequest(class_name='vehicle',color=color)
        records=wrapper.detect(picture)
        assert len(records)==3
        assert [r.box for r in wrapper.visual_detections]==[box]
        assert wrapper.target_labels==[color+' car']
        assert inner.config==Config()


def test_background_red_outside_blue_vehicle_mask_cannot_validate_red():
    wrapper,inner,picture,boxes=colored_scene()
    picture[:]=(0,0,200)
    # The model mask incorrectly covers the whole image, but its box is blue.
    box=boxes[1]
    picture[10:70,60:100]=(200,0,0)
    def detect(image):
        inner.masks=[np.ones(image.shape[:2],dtype=bool)]
        label='car' if inner.config.class_prompts==Config().class_prompts else 'red car'
        return [Detection(box,.9,label)]
    inner.detect=detect
    assert len(wrapper.detect(picture))==1
    assert not wrapper.visual_detections and not wrapper.target_labels


def test_missing_color_evidence_and_no_target_do_not_draw_requested_color():
    wrapper,inner,picture,boxes=colored_scene()
    picture[:]=(100,100,100)
    assert len(wrapper.detect(picture))==3
    assert not wrapper.visual_detections
    def empty(image):
        inner.masks=[]
        return []
    inner.detect=empty
    assert wrapper.detect(picture)==[]
    assert not wrapper.visual_detections and not wrapper.target_labels


def test_mixed_color_below_threshold_is_not_accepted_as_red():
    wrapper,inner,picture,boxes=colored_scene()
    # Half red and half blue in the first mask cannot support a red label.
    picture[10:70,30:50]=(200,0,0)
    wrapper.detect(picture)
    assert not wrapper.visual_detections


def test_clearing_color_condition_restores_all_vehicle_candidates():
    wrapper,inner,picture,boxes=colored_scene()
    wrapper.detect(picture)
    assert len(wrapper.visual_detections)==1
    wrapper.pending_request=SemanticTargetRequest(class_name='vehicle')
    wrapper.detect(picture)
    assert [r.box for r in wrapper.visual_detections]==boxes
    assert wrapper.target_labels==['red car','blue car','black car']
