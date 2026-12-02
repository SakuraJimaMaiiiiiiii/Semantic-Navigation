"""Official SAM3 clip adapter used by the isolated search perception service.

Only a real, query-qualified seed is propagated. All returned frames remain
predictions, including frame zero. No RGB/mask files or model downloads.
"""
from dataclasses import replace
from contextlib import contextmanager, nullcontext
from pathlib import Path
import inspect
import sys
import threading
import uuid

import cv2
import numpy as np
from PIL import Image

from .target_search import matches_clue


def check_predictor(predictor):
    """Reject APIs which would silently fall back to full semantic propagation."""
    for name in ('handle_request', 'handle_stream_request', 'add_mask'):
        if not callable(getattr(predictor, name, None)):
            raise RuntimeError(f'Official SAM3 video predictor missing {name}')
    model = getattr(predictor, 'model', None)
    if not callable(getattr(model, 'add_tracker_new_mask', None)):
        raise RuntimeError('Official SAM3 video model cannot seed an instance mask')
    propagate = getattr(model, 'propagate_in_video', None)
    if not callable(propagate) or 'force_tracker_propagation' not in inspect.signature(propagate).parameters:
        raise RuntimeError('Official SAM3 video model lacks instance-only propagation')


class OfficialVideoClips:
    """Bounded, synchronous adapter intended for an isolated inference worker.

    Each <=8-frame clip has its own session and exactly one mask-seeded object.
    SAM3 object ID 1 is local to that session, never a persistent vehicle ID.
    Callers must reject stale generations before using asynchronous results.
    This adapter does not own or shut down a caller-supplied predictor.
    """
    max_frames = 8
    max_edge = 640

    def __init__(self, predictor, *, inference_gate=nullcontext, precision=nullcontext):
        check_predictor(predictor)
        self.predictor = predictor
        self.lock = threading.Lock()
        self.inference_gate = inference_gate
        self.precision = precision

    @contextmanager
    def _operation(self):
        # Autocast is thread-local. Predictor construction in the main thread
        # does not enable BF16 inside an HTTP/background inference thread.
        with self.inference_gate(), self.precision():
            yield

    def _responses(self, stream):
        # Release GPU admission between frames so pending image jobs go first.
        while True:
            with self._operation():
                try:
                    response = next(stream)
                except StopIteration:
                    return
            yield response

    @classmethod
    def load(cls, checkpoint):
        """Explicit GPU allocation only; imports never construct the model."""
        path = Path(checkpoint).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError('SAM3 checkpoint must be a local file')
        source = Path(__file__).resolve().parents[1] / '.tools' / 'sam3'
        if source.is_dir() and str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from sam3.model_builder import build_sam3_video_predictor
        import torch
        @contextmanager
        def precision():
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                yield
        predictor = build_sam3_video_predictor(checkpoint_path=str(path), gpus_to_use=[0], compile=False)
        try:
            return cls(predictor, precision=precision)
        except BaseException:
            predictor.shutdown()
            raise

    def track_clip(self, images_bgr, timestamps, packet, request, *, generation,
                   target_id=None, target_aliases=()):
        """Propagate one unambiguous candidate from the clip's first real frame.

        Input images follow the project's BGR camera convention. The seed packet
        is SearchVisualCandidates metadata, with its original capture timestamp.
        A pin/instance/near constraint must already have a mapped association.
        """
        frames = list(images_bgr)
        stamps = np.asarray(timestamps, dtype=float)
        if not 2 <= len(frames) <= self.max_frames or stamps.shape != (len(frames),):
            raise ValueError('Expected 2..8 frames with one timestamp per frame')
        if (not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)
                or np.max(np.diff(stamps)) > .75 or stamps[-1]-stamps[0] > 3.):
            raise ValueError('Clip timestamps must be ordered, contiguous and span <=3 seconds')
        shape = frames[0].shape
        if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 2
                or max(shape[:2]) > 4096
                or any(f.dtype != np.uint8 or f.shape != shape for f in frames)):
            raise ValueError('Expected uint8 BGR frames of the same bounded size')
        height, width = shape[:2]
        if (packet.get('evidence_kind') != 'detection'
                or packet.get('timestamp') != stamps[0]
                or list(packet.get('image_size', [])) != [width, height]):
            raise ValueError('Seed must be a real detection from the first clip frame')
        if request.near_instance_id and target_id is None:
            raise ValueError('Near-instance requests need an already selected mapped target')
        expected = {target_id, *target_aliases} if target_id else {request.instance_id} if request.instance_id else None
        candidates = []
        for candidate in packet.get('candidates', [])[:32]:
            category = request.class_name or candidate.get('class_name') or 'vehicle'
            clue = replace(request, class_name=category, instance_id=None, near_instance_id=None)
            ids = {candidate.get('mapped_identity'), *candidate.get('mapped_aliases', [])}
            if expected and not ids.intersection(expected):
                continue
            if request.instance_id and request.instance_id not in ids:
                continue
            if (matches_clue(candidate, clue) and candidate.get('confidence', 0) >= request.min_confidence
                    and (not request.color or candidate.get('color_confidence', 0) >= .6)):
                candidates.append(candidate)
        if len(candidates) != 1:
            raise ValueError('Video seed requires exactly one query-qualified instance')
        seed = candidates[0]
        box = np.asarray(seed.get('box', []), float)
        mask = np.asarray(seed.get('mask_grid', []))
        if (box.shape != (4,) or not np.isfinite(box).all()
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
                or mask.shape != (40, 72) or not np.isin(mask, [0, 1]).all()):
            raise ValueError('Invalid seed box or 40x72 binary mask')
        # A coarse foreground grid outside this instance box cannot seed it.
        full_mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        support = np.zeros((height, width), np.uint8)
        x1, y1 = np.floor(box[:2]).astype(int)
        x2, y2 = np.ceil(box[2:]).astype(int)
        support[y1:y2, x1:x2] = full_mask[y1:y2, x1:x2]
        if np.count_nonzero(support) < 16:
            raise ValueError('Seed mask has insufficient support inside the instance box')
        scale = min(1., self.max_edge/max(height, width))
        size = (max(2, round(width*scale)), max(2, round(height*scale)))
        images = [Image.fromarray(cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_BGR2RGB)) for f in frames]
        support = cv2.resize(support, size, interpolation=cv2.INTER_NEAREST).astype(bool)
        if np.count_nonzero(support) < 16:
            raise ValueError('Seed mask too small after bounded resizing')
        session_id = str(uuid.uuid4())
        from .search_vehicle_types import target_key
        query = list(target_key(request))
        # This is deliberately not called from camera, perception or flight code.
        with self.lock:
            failure = None
            stream = None
            try:
                # An explicit ID lets finally also clean up partial startup.
                with self._operation():
                    self.predictor.handle_request(dict(type='start_session', session_id=session_id,
                        resource_path=images, offload_video_to_cpu=True))
                    self.predictor.handle_request(dict(type='add_mask', session_id=session_id,
                        frame_index=0, obj_id=1, mask=support))
                stream = self.predictor.handle_stream_request(dict(type='propagate_in_video',
                    session_id=session_id, propagation_direction='forward', start_frame_index=0,
                    max_frame_num_to_track=len(frames), force_tracker_propagation=True))
                output = []
                seen = set()
                for response in self._responses(stream):
                    index = response.get('frame_index')
                    if not isinstance(index, (int, np.integer)) or not 0 <= index < len(frames) or index in seen:
                        raise ValueError('SAM3 returned an invalid or duplicate frame index')
                    seen.add(index)
                    data = response['outputs']
                    ids = np.asarray(data['out_obj_ids'])
                    masks = np.asarray(data['out_binary_masks'])
                    probs = np.asarray(data['out_probs'])
                    if (ids.ndim != 1 or masks.shape != (len(ids), size[1], size[0])
                            or probs.shape != ids.shape or not np.isin(ids, [1]).all()
                            or len(ids) > 1 or not np.isfinite(probs).all()
                            or np.any((probs < 0) | (probs > 1)) or not np.isin(masks, [0, 1]).all()):
                        raise ValueError('SAM3 output violates the single-instance clip contract')
                    item = dict(evidence_kind='prediction', backend='sam3_official_video',
                        generation=generation, query=query, clip_id=session_id, frame_index=int(index),
                        timestamp=float(stamps[index]), seed_timestamp=float(stamps[0]),
                        mapped_identity=seed.get('mapped_identity'),
                        mapped_aliases=list(seed.get('mapped_aliases', [])),
                        state='OCCLUDED', box=None, mask_grid=None, model_score=None)
                    if len(ids) == 1 and probs[0] >= .5 and masks[0].any():
                        ys, xs = np.nonzero(masks[0])
                        item.update(state='TRACKED', model_score=float(probs[0]),
                            box=[float(xs.min()*width/size[0]), float(ys.min()*height/size[1]),
                                 float((xs.max()+1)*width/size[0]), float((ys.max()+1)*height/size[1])],
                            mask_grid=cv2.resize(masks[0].astype(np.uint8), (72, 40),
                                                 interpolation=cv2.INTER_NEAREST).tolist())
                    output.append(item)
                if len(seen) != len(frames):
                    raise ValueError('SAM3 did not return every requested clip frame')
                return sorted(output, key=lambda p: p['frame_index'])
            except BaseException as error:
                failure = error
                raise
            finally:
                cleanup_error = None
                try:
                    if stream is not None:
                        with self._operation():
                            stream.close()
                except Exception as error:
                    cleanup_error = error
                try:
                    with self._operation():
                        self.predictor.handle_request(dict(type='close_session', session_id=session_id))
                except Exception as error:
                    cleanup_error = cleanup_error or error
                if failure is None and cleanup_error is not None:
                    raise cleanup_error
