"""Async official-video integration, evidence isolation and shared-GPU admission."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from test_search_tracking import scene, observation, detection, seed
from test_search_sam3_video import Predictor
from exploration_wildos.search_tracking import TargetTracking
from exploration_wildos.search_sam3_video import OfficialVideoClips
from exploration_wildos.search_video_worker import VideoTrackingWorker
from navigation.target import SemanticTargetRequest
from tools.sam3_search_service import InferenceGate, search_handler_for
from tools.sam3_service import SAM3HTTPServer


class Video:
    accepting = True
    def __init__(self):
        self.jobs = []
        self.result = None
    def clear(self):
        self.jobs.clear(); self.result = None
    def submit(self, job):
        self.jobs.append(job)
        return True
    def poll(self):
        value, self.result = self.result, None
        return value
    def snapshot(self):
        return dict(state='ready')
    def start(self): pass
    def close(self): pass


def setup():
    video = Video()
    t = TargetTracking(SemanticTargetRequest(class_name='vehicle', color='red'),
                       clock=lambda: 1., video=video)
    seed(t)
    t.process_observation(observation(1.1, 2))
    t.process_observation(observation(1.2, 4))
    assert len(video.jobs) == 1
    job = video.jobs[0]
    p = Predictor(); p.shift = 2
    result = OfficialVideoClips(p).track_clip(job['images'], job['timestamps'], job['packet'],
        job['request'], generation=job['generation'])
    return t, video, job, result


def test_official_mask_replays_to_latest_image_without_manufacturing_real_detection():
    t, video, job, result = setup()
    identity = next(iter(t.tracks))
    video.result = job, result
    t.process_observation(observation(1.3, 6))
    track = t.snapshot()['tracks'][0]
    assert t.video_applied == 1 and t.video_rejected == 0
    assert track['id'] == identity and track['real_timestamp'] == 1.
    assert track['last_video_timestamp'] == 1.2 and track['timestamp'] == 1.3
    assert abs(track['box'][0]-66) < 3.
    assert t.snapshot()['evidence_kind'] == 'prediction'
    assert t.last_detection_stamp == 1. and t.pending.empty()


@pytest.mark.parametrize('mutation', ['generation', 'query', 'evidence', 'identity', 'box', 'corrupt_box'])
def test_wrong_context_or_malformed_video_prediction_cannot_correct_track(mutation):
    t, video, job, result = setup()
    if mutation == 'generation': result[-1]['generation'] += 1
    if mutation == 'query': result[-1]['query'][1] = 'blue'
    if mutation == 'evidence': result[-1]['evidence_kind'] = 'detection'
    if mutation == 'identity': result[-1]['mapped_identity'] = 'vehicle_06'
    if mutation == 'box': result[-1]['box'] = [float('nan'), 0, 1, 1]
    if mutation == 'corrupt_box': result[-1]['box'] = 'invalid box'
    video.result = job, result
    t.process_observation(observation(1.3, 6))
    assert t.video_applied == 0 and t.video_rejected == 1
    assert 'last_video_timestamp' not in t.snapshot()['tracks'][0]
    assert t.error is None


@pytest.mark.parametrize('action', ['new_target', 'continue', 'newer_positive', 'newer_negative'])
def test_late_clip_cannot_override_operator_command_or_newer_real_evidence(action):
    t, video, job, result = setup()
    if action == 'new_target': t.reset(replace(t.request, color='blue'))
    if action == 'continue': t.exclude({'vehicle_05'})
    if action.startswith('newer'):
        packet = detection(1.25, 5)
        if action == 'newer_negative': packet['candidates'] = []
        t.submit_detection(scene(5), packet, t.request)
        t.process_observation(observation(1.25, 5))
    video.result = job, result  # simulate a request already executing during clear
    t.process_observation(observation(1.3, 6))
    assert t.video_applied == 0 and t.video_rejected == 1
    if action in {'new_target', 'continue'}: assert not t.tracks


def test_only_unambiguous_query_candidate_is_submitted_and_cache_is_bounded():
    video = Video()
    t = TargetTracking(SemanticTargetRequest(class_name='vehicle', color='red'), video=video)
    packet = detection(1.)
    packet['candidates'].append(dict(packet['candidates'][0], mapped_identity='vehicle_06', box=[160, 40, 220, 90]))
    seed(t, packet=packet)
    for i in range(1, 85): t.process_observation(observation(1+i*.1))
    assert not video.jobs and len(t.video_frames) == 80
    assert max(max(f['image'].shape[:2]) for f in t.video_frames) <= 640
    t.reset(replace(t.request, color='blue'))
    assert not t.video_frames
    video.accepting = False
    t.process_observation(observation(10.))
    assert not t.video_frames and t.error is None


def test_no_extra_rgb_history_without_official_video_worker():
    t = TargetTracking(SemanticTargetRequest(class_name='vehicle', color='red'))
    seed(t)
    assert not t.video_frames and 'video_rgb' not in t.frames[-1]


def test_first_delayed_detection_can_anchor_video_to_its_actual_capture_frames():
    video = Video()
    t = TargetTracking(SemanticTargetRequest(class_name='vehicle', color='red'), video=video)
    for i in range(9): t.process_observation(observation(1+i*.1, 2*i))
    t.submit_detection(scene(), detection(1.), t.request)
    t.process_observation(observation(1.9, 18))
    job = video.jobs[0]
    p = Predictor(); p.shift = 2
    result = OfficialVideoClips(p).track_clip(job['images'], job['timestamps'], job['packet'],
        job['request'], generation=job['generation'])
    video.result = job, result
    t.process_observation(observation(2., 20))
    assert t.video_applied == 1 and t.video_rejected == 0
    track = t.snapshot()['tracks'][0]
    assert track['real_timestamp'] == 1. and abs(track['box'][0]-80) < 3.


def test_video_rpc_scales_boxes_and_intrinsics_consistently():
    video = Video()
    t = TargetTracking(SemanticTargetRequest(class_name='vehicle', color='red'), video=video)
    p = detection(1.); p['image_size'] = [1040, 640]
    p['candidates'][0]['box'] = [240, 160, 480, 360]
    p['camera_intrinsics'] = (np.asarray(p['camera_intrinsics'])*np.array([[4], [4], [1]])).tolist()
    big = np.repeat(np.repeat(scene(), 4, axis=0), 4, axis=1)
    t.submit_detection(big, p, t.request)
    for stamp in (1., 1.1, 1.2):
        obs = observation(stamp); obs.sensor_frame.rgb = big
        obs.sensor_frame.camera_intrinsics = p['camera_intrinsics']
        t.process_observation(obs)
    job = video.jobs[0]
    assert job['packet']['image_size'] == [640, 394]
    assert job['source_size'] == [1040, 640]
    np.testing.assert_allclose(job['packet']['candidates'][0]['box'],
        np.array([240, 160, 480, 360])*[640/1040, 394/640, 640/1040, 394/640])


def wait_for(predicate):
    deadline = time.monotonic()+3.
    while not predicate():
        if time.monotonic() >= deadline: raise AssertionError('worker did not reach expected state')
        time.sleep(.01)


@contextmanager
def service(video=None, tracking_api='sam3_mask_clip/v1'):
    engine = NS(metadata=dict(api='Sam3Processor/image', tracking_api=tracking_api),
                video=video or OfficialVideoClips(Predictor()))
    server = SAM3HTTPServer(('127.0.0.1', 0), search_handler_for(engine))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2.)


def test_real_http_roundtrip_worker_keeps_a_single_pending_job_and_no_frame_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t, _, job, _ = setup()
    with service() as url:
        worker = VideoTrackingWorker(url)
        try:
            worker.submit(job); worker.submit(job)
            assert worker.jobs.qsize() == 1
            worker.start()
            wait_for(lambda: worker.completed == 1)
            submitted, result = worker.poll()
            assert submitted is job and all(p['evidence_kind'] == 'prediction' for p in result)
            assert result[-1]['timestamp'] == 1.2
        finally:
            worker.close()
    assert not list(tmp_path.iterdir())


def test_existing_image_only_service_is_reused_without_claiming_video_support():
    with service(tracking_api=None) as url:
        worker = VideoTrackingWorker(url)
        try:
            worker.start(); wait_for(lambda: worker.state == 'unavailable')
            assert not worker.accepting and not worker.submit({})
        finally:
            worker.close()


def test_invalid_small_seed_does_not_disable_video_for_later_real_detection():
    adapter = OfficialVideoClips(Predictor())
    class SmallFirst:
        rejected = False
        def track_clip(self, *args, **kwargs):
            if not self.rejected:
                self.rejected = True
                raise ValueError('seed too small')
            return adapter.track_clip(*args, **kwargs)
    _, _, job, _ = setup()
    with service(SmallFirst()) as url:
        worker = VideoTrackingWorker(url)
        try:
            worker.submit(job); worker.start()
            wait_for(lambda: worker.rejected == 1)
            assert worker.accepting and worker.error is None
            worker.submit(dict(job, created_at=time.monotonic()))
            wait_for(lambda: worker.completed == 1)
            assert worker.failed == 0
        finally:
            worker.close()


def test_inflight_rpc_can_close_promptly_without_waiting_for_gpu_result():
    entered, release = threading.Event(), threading.Event()
    class Slow:
        def track_clip(self, *args, **kwargs):
            entered.set(); release.wait(3.)
            return []
    _, _, job, _ = setup()
    with service(Slow()) as url:
        worker = VideoTrackingWorker(url)
        try:
            worker.submit(job); worker.start()
            assert entered.wait(3.)
            started = time.monotonic(); worker.close()
            assert time.monotonic()-started < 1.
            assert worker.error is None and worker.state == 'closed'
        finally:
            release.set(); worker.close()


def test_busy_video_service_drops_extra_job_without_disabling_real_detection():
    entered, release = threading.Event(), threading.Event()
    adapter = OfficialVideoClips(Predictor())
    class Slow:
        def track_clip(self, *args, **kwargs):
            entered.set(); release.wait(3.)
            return adapter.track_clip(*args, **kwargs)
    _, _, job, _ = setup()
    with service(Slow()) as url:
        first, second = VideoTrackingWorker(url), VideoTrackingWorker(url)
        try:
            first.submit(job); first.start(); assert entered.wait(3.)
            second.submit(job); second.start()
            wait_for(lambda: second.busy == 1 or second.state == 'failed')
            assert second.busy == 1 and second.error is None and second.accepting, second.snapshot()
            release.set(); wait_for(lambda: first.completed == 1)
        finally:
            release.set(); first.close(); second.close()


def test_shared_gpu_gate_admits_waiting_image_before_next_video_frame():
    gate = InferenceGate()
    order = []
    def image():
        with gate.job(image=True): order.append('image')
    def video():
        with gate.video(): order.append('video')
    with gate.video():
        a = threading.Thread(target=image); a.start()
        wait_for(lambda: gate.image_waiters == 1)
        b = threading.Thread(target=video); b.start()
    a.join(timeout=2.); b.join(timeout=2.)
    assert order == ['image', 'video']


def test_official_adapter_releases_admission_between_frames():
    from test_search_sam3_video import setup as clips, run
    p, _, frames, stamps, packet = clips()
    calls = []
    @contextmanager
    def gate():
        calls.append('enter')
        try: yield
        finally: calls.append('exit')
    result = run(OfficialVideoClips(p, inference_gate=gate), frames, stamps, packet)
    assert len(result) == 3
    assert calls == ['enter', 'exit']*7  # seed, 3 frames, exhaustion, generator close, session close


def test_background_thread_enters_its_own_precision_context_for_every_model_operation():
    from test_search_sam3_video import setup as clips, run
    _, _, frames, stamps, packet = clips()
    local = threading.local()
    entered = []
    @contextmanager
    def precision():
        local.enabled = True; entered.append(threading.current_thread().name)
        try: yield
        finally: local.enabled = False
    class Checked(Predictor):
        def handle_request(self, request):
            assert local.enabled
            return super().handle_request(request)
        def handle_stream_request(self, request):
            for response in super().handle_stream_request(request):
                assert local.enabled
                yield response
    adapter = OfficialVideoClips(Checked(), precision=precision)
    errors = []
    def work():
        try: run(adapter, frames, stamps, packet)
        except Exception as error: errors.append(error)
    worker = threading.Thread(target=work, name='HTTP-model-thread')
    worker.start(); worker.join(timeout=2.)
    assert not errors and not worker.is_alive()
    assert entered == ['HTTP-model-thread']*7


def test_image_processor_uses_video_detectors_existing_weights_without_second_model(monkeypatch):
    import sys
    from tools.sam3_search_service import SearchSAM3, OfficialSAM3
    detector = object()
    predictor = NS(model=NS(detector=detector), shutdown=Mock())
    adapter = NS(predictor=predictor)
    monkeypatch.setattr(OfficialVideoClips, 'load', lambda path: adapter)
    processor = Mock(return_value=NS(set_image=Mock(),reset_all_prompts=Mock()))
    monkeypatch.setitem(sys.modules, 'sam3.model.sam3_image_processor', NS(Sam3Processor=processor))
    engine = SearchSAM3('local.pt')
    processor.assert_called_once_with(detector, device='cuda')
    seen = []
    monkeypatch.setattr(OfficialSAM3, 'predict', lambda self, *args: seen.append(self.gate.busy))
    engine.predict(None, [], .25)
    assert seen == [True] and not engine.gate.busy
    assert engine.metadata['tracking_api'] == 'sam3_mask_clip/v1'
    engine.close(); predictor.shutdown.assert_called_once()


def test_search_service_failure_closes_owned_process_then_uses_original_image_backend(monkeypatch):
    from exploration_wildos import search_sam3_process as process
    owner = process.SearchSAM3ServiceProcess('http://127.0.0.1:8878')
    monkeypatch.setattr(owner, 'ready', lambda: False)
    monkeypatch.setattr(process, 'ensure_checkpoint', lambda root: Path('existing.pt'))
    child = Mock(); child.poll.return_value = 1
    monkeypatch.setattr(process.subprocess, 'Popen', Mock(return_value=child))
    fallback = Mock()
    monkeypatch.setattr(process.SAM3ServiceProcess, 'start', fallback)
    owner.start()
    assert owner.process is None and owner.log is None and owner.startup_error
    fallback.assert_called_once_with()


def test_reusing_existing_service_does_not_spawn_or_close_another_owners_model(monkeypatch):
    from exploration_wildos import search_sam3_process as process
    owner = process.SearchSAM3ServiceProcess('http://127.0.0.1:8878')
    monkeypatch.setattr(owner, 'ready', lambda: True)
    spawn = Mock(side_effect=AssertionError('unexpected model startup'))
    monkeypatch.setattr(process.subprocess, 'Popen', spawn)
    owner.start(); owner.close()
    spawn.assert_not_called()
