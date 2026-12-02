"""Official video API contract without constructing or importing a GPU model."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from exploration_wildos.search_sam3_video import OfficialVideoClips
from navigation.target import SemanticTargetRequest


class Predictor:
    def __init__(self):
        self.calls = []
        self.model = NS(add_tracker_new_mask=lambda: None,
                        propagate_in_video=lambda force_tracker_propagation=False: None)
        self.mask = None
        self.frames = None
        self.fail = None
        self.close_fails = False
        self.output_ids = [1]
        self.drop_frame = False
        self.empty = False
        self.prob = .9
        self.shift = 5

    def add_mask(self):
        pass

    def handle_request(self, request):
        self.calls.append(request)
        kind = request['type']
        if kind == 'start_session':
            self.frames = request['resource_path']
        if kind == self.fail:
            raise RuntimeError('primary failure')
        if kind == 'add_mask':
            self.mask = request['mask'].copy()
        if kind == 'close_session' and self.close_fails:
            raise RuntimeError('cleanup failure')
        return {'session_id': request['session_id']}

    def handle_stream_request(self, request):
        self.calls.append(request)
        for i in range(len(self.frames)):
            if self.fail == 'propagate_in_video':
                raise RuntimeError('primary failure')
            if self.drop_frame and i == 1:
                continue
            ids = self.output_ids if not self.empty or i == 0 else []
            mask = np.roll(self.mask, self.shift*i, axis=1)
            yield dict(frame_index=i, outputs=dict(out_obj_ids=np.array(ids),
                out_binary_masks=np.array([mask]*len(ids), dtype=bool).reshape(len(ids), *mask.shape),
                out_probs=np.full(len(ids), self.prob)))


def setup(color='red'):
    frames = [np.full((100, 200, 3), [10, 20, 230], np.uint8) for _ in range(3)]
    grid = np.zeros((40, 72), np.uint8)
    grid[10:30, 18:36] = 1
    seed = dict(timestamp=10., image_size=[200, 100], evidence_kind='detection',
        candidates=[dict(class_name='car', color=color, color_confidence=.9, confidence=.9,
            box=[50., 25., 100., 75.], mask_grid=grid.tolist(), mapped_identity='vehicle_05')])
    predictor = Predictor()
    return predictor, OfficialVideoClips(predictor), frames, [10., 10.2, 10.4], seed


def run(adapter, frames, stamps, seed, request=None, **kwargs):
    request = request or SemanticTargetRequest(class_name='vehicle', color='red')
    return adapter.track_clip(frames, stamps, seed, request, generation=7, **kwargs)


def test_mask_seeded_official_propagation_keeps_real_timestamps_and_prediction_boundary():
    p, a, frames, stamps, seed = setup()
    original = deepcopy(seed)
    output = run(a, frames, stamps, seed, target_id='vehicle_05')
    assert [c['type'] for c in p.calls] == ['start_session', 'add_mask', 'propagate_in_video', 'close_session']
    assert p.calls[2]['force_tracker_propagation'] is True
    assert p.calls[2]['propagation_direction'] == 'forward'
    assert p.calls[1]['obj_id'] == 1
    assert np.array(p.frames[0])[0, 0].tolist() == [230, 20, 10]  # BGR -> PIL RGB
    assert [o['timestamp'] for o in output] == stamps
    assert all(o['evidence_kind'] == 'prediction' and o['generation'] == 7 for o in output)
    assert all(o['mapped_identity'] == 'vehicle_05' and o['seed_timestamp'] == 10. for o in output)
    assert output[2]['box'][0] == output[0]['box'][0]+10
    assert 'color' not in output[2] and 'confidence' not in output[2]
    assert seed == original


@pytest.mark.parametrize('color', ['blue', 'black', 'white', 'yellow'])
def test_requested_color_is_not_hardcoded_and_other_colors_cannot_seed(color):
    p, a, frames, stamps, seed = setup(color)
    with pytest.raises(ValueError, match='query-qualified'):
        run(a, frames, stamps, seed)
    assert not p.calls
    output = run(a, frames, stamps, seed, SemanticTargetRequest(class_name='vehicle', color=color))
    assert output[0]['query'][1] == color


def test_same_color_ambiguity_and_pinned_instance_alias_selection():
    p, a, frames, stamps, seed = setup()
    seed['candidates'].append(dict(seed['candidates'][0], mapped_identity='vehicle_06'))
    with pytest.raises(ValueError, match='exactly one'):
        run(a, frames, stamps, seed)
    assert not p.calls
    output = run(a, frames, stamps, seed, target_id='vehicle_merged', target_aliases=['vehicle_05'])
    assert all(o['mapped_identity'] == 'vehicle_05' for o in output)


def test_instance_and_near_requests_require_existing_mapped_selection():
    p, a, frames, stamps, seed = setup()
    request = SemanticTargetRequest(instance_id='vehicle_07')
    with pytest.raises(ValueError, match='query-qualified'):
        run(a, frames, stamps, seed, request)
    request = SemanticTargetRequest(class_name='vehicle', near_instance_id='column_01')
    with pytest.raises(ValueError, match='already selected'):
        run(a, frames, stamps, seed, request)
    assert not p.calls
    assert run(a, frames, stamps, seed, request, target_id='vehicle_05')


@pytest.mark.parametrize('mutation', ['prediction', 'stale', 'size', 'reverse', 'gap', 'too_many', 'mask_outside'])
def test_invalid_or_predicted_inputs_never_start_a_session(mutation):
    p, a, frames, stamps, seed = setup()
    if mutation == 'prediction': seed['evidence_kind'] = 'prediction'
    if mutation == 'stale': seed['timestamp'] = 9.
    if mutation == 'size': seed['image_size'] = [100, 200]
    if mutation == 'reverse': stamps[2] = 10.1
    if mutation == 'gap': stamps[2] = 12.
    if mutation == 'too_many': frames *= 3; stamps = list(np.arange(9)/10+10.)
    if mutation == 'mask_outside':
        mask = np.zeros((40, 72), np.uint8); mask[:5, :5] = 1
        seed['candidates'][0]['mask_grid'] = mask.tolist()
    with pytest.raises(ValueError):
        run(a, frames, stamps, seed)
    assert not p.calls


@pytest.mark.parametrize('failure', ['start_session', 'add_mask', 'propagate_in_video'])
def test_failure_always_closes_session_and_preserves_primary_error(failure):
    p, a, frames, stamps, seed = setup()
    p.fail = failure
    p.close_fails = True
    with pytest.raises(RuntimeError, match='primary failure'):
        run(a, frames, stamps, seed)
    assert p.calls[-1]['type'] == 'close_session'
    assert len({c['session_id'] for c in p.calls}) == 1


def test_extra_object_or_incomplete_outputs_are_rejected_and_cleaned_up():
    p, a, frames, stamps, seed = setup()
    p.output_ids = [1, 2]
    with pytest.raises(ValueError, match='single-instance'):
        run(a, frames, stamps, seed)
    assert p.calls[-1]['type'] == 'close_session'
    p.output_ids = [1]; p.drop_frame = True
    with pytest.raises(ValueError, match='every requested'):
        run(a, frames, stamps, seed)
    assert p.calls[-1]['type'] == 'close_session'


def test_missing_mask_means_occluded_never_new_semantic_evidence():
    p, a, frames, stamps, seed = setup()
    p.empty = True
    output = run(a, frames, stamps, seed)
    assert output[1]['state'] == 'OCCLUDED' and output[1]['box'] is None
    assert output[1]['evidence_kind'] == 'prediction'


def test_unsupported_api_cannot_silently_run_full_scene_tracking():
    p = Predictor()
    p.model.propagate_in_video = lambda: None
    with pytest.raises(RuntimeError, match='instance-only'):
        OfficialVideoClips(p)
    assert not p.calls


def test_clips_bound_resolution_keep_coordinates_and_do_not_persist_frames(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p, a, _, stamps, seed = setup()
    frames = [np.zeros((200, 1280, 3), np.uint8) for _ in stamps]
    seed['image_size'] = [1280, 200]
    seed['candidates'][0]['box'] = [320., 50., 640., 150.]
    output = run(a, frames, stamps, seed)
    assert p.frames[0].size == (640, 100)
    assert output[2]['box'][0]-output[0]['box'][0] == 20.
    assert not list(tmp_path.iterdir())
    other = run(a, frames, stamps, seed)
    assert other[0]['clip_id'] != output[0]['clip_id']


def test_read_only_probe_reports_real_video_dependency_failure(monkeypatch):
    from tools import check_sam3_video as probe
    def missing(name):
        raise ModuleNotFoundError("No module named 'triton'", name='triton')
    monkeypatch.setattr(probe.importlib, 'import_module', missing)
    report = probe.check()
    assert not report['api_ready'] and report['missing_dependency'] == 'triton'
    assert not report['model_loaded'] and not report['live_session_tested']
    assert report['online_entry_wired']


def test_import_probe_never_builds_predictor_or_claims_weights_or_latency_tested(monkeypatch):
    from tools import check_sam3_video as probe
    built = []
    def build(): built.append(True)
    class Model:
        def add_tracker_new_mask(self): pass
        def propagate_in_video(self, force_tracker_propagation=False): pass
    modules = dict(builder=NS(build_sam3_video_predictor=build, __file__='fake_builder.py'),
        predictor=NS(Sam3VideoPredictor=Predictor),
        inference=NS(Sam3VideoInferenceWithInstanceInteractivity=Model))
    monkeypatch.setattr(probe.importlib, 'import_module', lambda name:
        modules['builder' if name.endswith('model_builder') else
                'predictor' if name.endswith('sam3_video_predictor') else 'inference'])
    report = probe.check()
    assert report['api_ready'] and not built
    assert not report['weights_tested'] and not report['latency_tested']
