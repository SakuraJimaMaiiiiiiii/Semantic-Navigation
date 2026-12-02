"""Object language memory, independent real views and asynchronous query changes."""
import json
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from exploration_wildos.search_clip_memory import ObjectLanguageMemory, SearchCLIPMemory, language_query
from exploration_wildos.search_terminal import parse_target


def record(identity='vehicle_01', **fields):
    value = dict(runtime_instance_id=identity, class_name='car', position_world=[7.,0.,-1.5],
        bbox_3d={'min':[6.,-1.,-2.5], 'max':[8.,1.,0.]}, color='unknown',
        observation_count=4, confidence=.9, last_seen=10.)
    value.update(fields)
    return value


def view(stamp=1., angle=0., distance=7., quality=.8):
    return dict(timestamp=stamp, direction=[float(np.cos(angle)),float(np.sin(angle)),0.],
        range=distance, quality=quality, camera_position=[0.,0.,-1.5])


def memory():
    store = ObjectLanguageMemory()
    store.update_records([record(), record('vehicle_02', position_world=[7.,5.,-1.5])])
    store.add('vehicle_01',view(),[1.,0.,0.])
    store.add('vehicle_02',view(),[0.,1.,0.])
    return store


def query_vectors(text):
    # Match the actual shared concept bank, including every positive vehicle subtype.
    return Encoder().encode_texts(language_query(parse_target(text)))


def test_query_changes_reuse_stored_objects_without_relabelling_or_new_images():
    store=memory()
    assert [h['record']['runtime_instance_id'] for h in store.query(parse_target('red vehicle'),
        query_vectors('red vehicle'))] == ['vehicle_01']
    assert [h['record']['runtime_instance_id'] for h in store.query(parse_target('blue vehicle'),
        query_vectors('blue vehicle'))] == ['vehicle_02']
    assert all(r['color']=='unknown' for r in store.records.values())
    assert store.query(parse_target('red vehicle'),[[1.,0.,0.]]*len(language_query(parse_target('red vehicle')))) == []


def test_opposing_measured_color_or_type_vetoes_language_similarity():
    store=memory()
    store.update_records([record(color='blue',color_confidence=.9)])
    assert not store.query(parse_target('red vehicle'),query_vectors('red vehicle'))
    store.update_records([record(vehicle_type='sedan',vehicle_type_status='confirmed')])
    assert not store.query(parse_target('suv'),query_vectors('suv'))


def test_stationary_frames_do_not_fill_gallery_and_better_view_can_replace():
    store=memory()
    assert not store.add('vehicle_01',view(2.,angle=1.),[1.,0.,0.])
    assert not store.add('vehicle_01',view(4.),[1.,0.,0.])
    assert store.add('vehicle_01',view(4.,quality=1.1),[1.,0.,0.])
    assert len(store.views['vehicle_01']) == 1
    assert store.add('vehicle_01',view(7.,distance=3.),[1.,0.,0.])
    assert len(store.views['vehicle_01']) == 2
    for i in range(10):
        store.add('vehicle_01',view(10.+3*i,angle=.8*i),[1.,0.,0.])
    assert len(store.views['vehicle_01']) == 6


def test_alias_merge_keeps_references_but_other_same_color_vehicle_stays_separate():
    store=memory()
    store.update_records([record('vehicle_03',merged_from=['vehicle_01']),record('vehicle_02')])
    assert set(store.views)=={'vehicle_02','vehicle_03'}
    hints=store.query(parse_target('red vehicle'),query_vectors('red vehicle'))
    assert hints[0]['record']['runtime_instance_id']=='vehicle_03'
    assert not store.query(parse_target('red vehicle'),query_vectors('red vehicle'),ignored=['vehicle_01'])


def test_archive_has_feature_rows_and_corresponding_metadata_without_pixels(tmp_path):
    store=memory(); path=tmp_path/'memory.npz'
    store.save(path,{'architecture':'ViT-B/32'})
    with np.load(path,allow_pickle=False) as saved:
        assert set(saved.files)=={'features','metadata'}
        metadata=json.loads(str(saved['metadata']))
        assert saved['features'].shape==(len(metadata['views']),3)
        assert metadata['model']['architecture']=='ViT-B/32'


class Encoder:
    device='cpu'
    def __init__(self):
        self.images=[]; self.threads=[]; self.closed=False
    def load(self): return self
    def close(self): self.closed=True
    def encode_texts(self,texts):
        return np.asarray([[1.,0.,0.] if 'red' in t else [0.,1.,0.] if 'blue' in t
                           else [0.,0.,1.] for t in texts],np.float32)
    def encode_image(self,image):
        self.images.append(image.copy()); self.threads.append(threading.get_ident())
        return np.array([1.,0.,0.])


def until(predicate):
    end=time.monotonic()+8.
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.005)
    pytest.fail('background memory did not finish')


def packet(identity=1, name='car', stamp=10.):
    from detections.object_detect import Detection
    mapped=record(f'vehicle_{identity:02d}' if name=='car' else f'{name}_{identity:02d}',class_name=name)
    mapper=NS(last_observation_batch=([name],[.9],[None],stamp,[identity]),
              navigation_records=lambda:[mapped])
    image=np.full((64,64,3),[255,0,0],np.uint8); image[10:50,10:50]=[0,0,220]
    mask=np.zeros((64,64),bool);mask[10:50,10:50]=True
    pose=np.eye(4);pose[:3,3]=[0.,0.,-1.5]
    return image,[Detection((5,5,55,55),.9,name)],[mask],mapper,stamp,pose


def test_real_mapped_masked_crops_run_in_worker_and_query_switch_needs_no_new_frame():
    encoder=Encoder(); worker=SearchCLIPMemory(parse_target('red vehicle'),encoder=encoder)
    worker.start()
    try:
        worker.submit(*packet())
        until(lambda: bool(worker.snapshot()))
        assert encoder.threads==[worker.thread.ident]
        assert encoder.threads[0]!=threading.get_ident()
        assert (encoder.images[0][0,0]==127).all()  # Outside mask is not blue context.
        worker.set_request(parse_target('blue vehicle'))
        assert worker.snapshot()==[]
        until(lambda: worker.report()['completed_generation']==1)
        assert not worker.snapshot()
        worker.set_request(parse_target('red vehicle'))
        until(lambda: bool(worker.snapshot()))
        assert len(encoder.images)==1
    finally: worker.close()
    assert encoder.closed


def test_background_non_target_objects_are_remembered_without_creating_a_tracker():
    encoder=Encoder();worker=SearchCLIPMemory(parse_target('red vehicle'),encoder=encoder)
    worker.start()
    try:
        worker.submit(*packet(name='fire extinguisher'))
        until(lambda: worker.report()['objects']==1)
        assert worker.snapshot()==[]
        worker.set_request(parse_target('fire extinguisher'))
        # This fake encoder maps generic object text to the third coordinate.
        # Query still ran from stored descriptors, without requesting a new crop.
        until(lambda: worker.report()['completed_generation']==1)
        assert len(encoder.images)==1
        assert 'fire extinguisher_01' in worker.memory.views
    finally: worker.close()


def test_mismatched_mapping_frame_is_never_encoded():
    worker=SearchCLIPMemory(parse_target('vehicle'),encoder=Encoder())
    values=list(packet());values[4]=11.
    worker.submit(*values)
    assert worker.pending is None and not worker.memory.views


def test_model_failure_is_reported_once_and_never_authorizes_observation(capsys):
    encoder=Encoder()
    def fail(): raise RuntimeError('test failure')
    encoder.load=fail
    worker=SearchCLIPMemory(parse_target('vehicle'),encoder=encoder);worker.start()
    until(lambda: worker.status=='unavailable')
    assert worker.snapshot()==[] and 'test failure' in worker.report()['error']
    worker.submit(*packet()); assert worker.pending is None
    worker.close(); assert capsys.readouterr().out.count('CLIP')==1


def test_query_templates_use_competing_colors_and_body_styles():
    texts=language_query(parse_target('red suv'))
    assert texts[0]=='red sport utility vehicle'
    assert 'blue sport utility vehicle' in texts and 'red sedan car' in texts
    from exploration_wildos.search_perception import target_prompts
    assert texts[:1] == target_prompts(parse_target('红色SUV'))
    assert len(texts)==len(set(texts))


def test_latest_packet_replaces_backlog_and_each_packet_has_at_most_three_objects():
    from detections.object_detect import Detection
    worker=SearchCLIPMemory(parse_target('vehicle'),encoder=Encoder())
    image,detections,masks,_,stamp,pose=packet()
    records=[record(f'vehicle_{i:02d}') for i in range(1,8)]
    mapper=NS(last_observation_batch=(['car']*7,[.9]*7,[None]*7,stamp,list(range(1,8))),
              navigation_records=lambda:records)
    worker.submit(image,[Detection(detections[0].box,.9,'car')]*7,masks*7,mapper,stamp,pose)
    assert len(worker.pending)==3
    first=worker.pending
    worker.submit(image,detections,masks,mapper,stamp,pose)
    assert worker.pending is not first and worker.replaced==1
    assert len(worker.pending)==1


def test_late_old_query_results_are_discarded_during_an_inflight_encoding():
    encoder=Encoder(); entered=threading.Event(); release=threading.Event()
    original=encoder.encode_image
    def blocked(image):
        entered.set()
        assert release.wait(8.)
        return original(image)
    encoder.encode_image=blocked
    worker=SearchCLIPMemory(parse_target('red vehicle'),encoder=encoder);worker.start()
    try:
        worker.submit(*packet());assert entered.wait(8.)
        worker.set_request(parse_target('blue vehicle'))
        assert not worker.snapshot()
        release.set();until(lambda: worker.completed_generation==1)
        assert not worker.snapshot()
        assert len(worker.memory.views)==1  # Keep real appearance despite command change.
    finally:
        release.set();worker.close()
