"""Search-only object language memory. No tracker predictions or flight commands.

The mapping thread submits at most three masked crops from one real, associated
frame. A single latest-packet worker owns official CLIP; navigation reads compact
query results without waiting for that worker. Images are never written to disk.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import threading

import numpy as np

from .search_vehicle_types import target_key, without_vehicle_type
from .target_search import matches_clue
from .search_alignment import (query_concepts as language_query, target_concepts,
                               image_region, AlignmentHistory, compare_evidence)


def different_view(view, sample):
    a, b = np.asarray(view['direction']), np.asarray(sample['direction'])
    angle = float(a @ b) < math.cos(math.radians(20.))
    scale = max(view['range'], sample['range']) / max(.1, min(view['range'], sample['range']))
    return angle or scale >= 1.5


class ObjectLanguageMemory:
    """Six independent view prototypes per canonical map object, across commands."""
    def __init__(self):
        self.lock = threading.RLock()
        self.records, self.aliases, self.views = {}, {}, {}
        self.revision = 0

    def update_records(self, records):
        with self.lock:
            self.records = {r['runtime_instance_id']: deepcopy(r) for r in records}
            self.aliases = {old: key for key, r in self.records.items()
                            for old in (key, *r.get('merged_from', []))}
            merged = {}
            for old, samples in self.views.items():
                key = self.aliases.get(old)
                if key is not None:
                    merged.setdefault(key, []).extend(samples)
            self.views = {key: sorted({s['timestamp']: s for s in samples}.values(),
                                     key=lambda s: s['timestamp'])[-6:]
                          for key, samples in merged.items()}

    def needs_view(self, identity, view):
        with self.lock:
            samples = self.views.get(self.aliases.get(identity, identity), [])
            if not samples:
                return True
            if view['timestamp'] - samples[-1]['timestamp'] < 2.:
                return False
            # Permit a clearer replacement of the same view, without filling the
            # gallery with stationary frames or refreshing evidence indefinitely.
            same = [s for s in samples if not different_view(view, s)]
            return not same or view['quality'] > 1.25 * max(s['quality'] for s in same)

    def add(self, identity, view, feature):
        feature = np.asarray(feature, np.float32)
        norm = float(np.linalg.norm(feature))
        if feature.ndim != 1 or not np.isfinite(feature).all() or norm <= 0:
            raise ValueError('Invalid object CLIP feature')
        with self.lock:
            key = self.aliases.get(identity)
            if key is None or not self.needs_view(key, view):
                return False
            samples = self.views.setdefault(key, [])
            samples[:] = [s for s in samples if different_view(view, s)]
            samples.append(dict(deepcopy(view), feature=feature.copy()/norm))
            samples[:] = samples[-6:]
            self.revision += 1
            return True

    def query(self, request, text_features, *, ignored=()):
        """Return observation hints only; never promote class/colour/identity."""
        text_features = np.asarray(text_features)
        target_count = len(target_concepts(request))
        result = []
        category = without_vehicle_type(request)
        from dataclasses import replace
        category = replace(category, color=None)
        with self.lock:
            anchor_key = self.aliases.get(request.near_instance_id)
            anchor = self.records.get(anchor_key)
            if request.near_instance_id and anchor is None:
                return []
            for key, views in self.views.items():
                record = self.records[key]
                if set((key, *record.get('merged_from', []))).intersection(ignored):
                    continue
                if not matches_clue(record, category):
                    continue
                if (request.color and record.get('color') not in (None, 'unknown', request.color)
                        and record.get('color_confidence', 0.) >= .6):
                    continue
                style = getattr(request, 'vehicle_type', None)
                if (style and record.get('vehicle_type_status') == 'confirmed'
                        and record.get('vehicle_type') != style):
                    continue
                if anchor and np.linalg.norm(np.asarray(record['position_world']) -
                                             anchor['position_world']) > request.near_distance:
                    continue
                features = np.stack([v['feature'] for v in views])
                weights = np.asarray([v['quality'] for v in views])
                pooled = np.average(features, axis=0, weights=weights)
                pooled /= max(float(np.linalg.norm(pooled)), 1e-8)
                scores = .7 * (text_features @ pooled) + .3 * (features @ text_features.T).max(axis=0)
                similarity = float(scores[:target_count].max())
                margin = similarity - float(scores[target_count:].max()) if len(scores) > target_count else None
                # These are cosine scores, not SAM3 probabilities. Conservative
                # initial gates apply only to observation, with opposing evidence vetoes.
                if similarity < .22 or margin is not None and margin < .015:
                    continue
                result.append(dict(record=deepcopy(record), similarity=similarity, margin=margin,
                    strength=float(np.clip((similarity-.2)/.25, 0., 1.)), views=len(views),
                    reference_views=[{k: deepcopy(v) for k, v in s.items() if k != 'feature'} for s in views],
                    evidence_timestamp=max(s['timestamp'] for s in views),
                    purpose='safe_observation_only', source='official_clip_object_memory'))
        return sorted(result, key=lambda r: (-r['similarity'], r['record']['runtime_instance_id']))[:8]

    def save(self, path, model):
        """One compact feature archive; no RGB, masks or new video recording."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            samples = [(key, s) for key, views in self.views.items() for s in views]
            metadata = dict(model=model, records=list(self.records.values()),
                views=[dict(identity=key, **{k: v for k, v in s.items() if k != 'feature'})
                       for key, s in samples])
            features = np.stack([s['feature'] for _, s in samples]) if samples else np.empty((0, 0), np.float32)
            # A single archive keeps descriptors and their row metadata consistent.
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, features=features,
                                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False,
                                        default=lambda value: value.tolist())))
            temporary.replace(path)


class SearchCLIPMemory:
    def __init__(self, request, *, encoder=None):
        self.memory = ObjectLanguageMemory()
        self.encoder = encoder
        self.condition = threading.Condition()
        self.request = request
        self.generation = 0
        self.completed_generation = -1
        self.pending = None
        self.results = []
        self.stopped = False
        self.thread = None
        self.status, self.error, self.device = 'initializing', None, None
        self.processed = self.replaced = 0
        self.output_path = None
        self.alignment = AlignmentHistory()
        self.text_cache = {}

    def start(self):
        self.thread = threading.Thread(target=self._run, name='SearchCLIPMemory', daemon=True)
        self.thread.start()

    def set_request(self, request):
        with self.condition:
            if target_key(request) == target_key(self.request):
                return
            self.request = request
            self.generation += 1
            self.results = []
            self.alignment = AlignmentHistory()
            if self.pending is not None:
                # The pixels remain valid map memory; a previous command's
                # queued SAM3 comparison cannot become evidence for this one.
                self.pending = [(*row[:-1], None) for row in self.pending]
            self.condition.notify()

    def snapshot(self, *, ignored=()):
        with self.condition:
            if self.status != 'ready':
                return []
            return deepcopy([r for r in self.results if not set((r['record']['runtime_instance_id'],
                *r['record'].get('merged_from', []))).intersection(ignored)])

    def alignment_snapshot(self):
        with self.condition, self.memory.lock:
            if self.status != 'ready':
                return {}
            identities = {key[0] for key in self.alignment.frames}
            return {key: dict(self.alignment.decision(key, self.request),
                    target_concepts=list(target_concepts(self.request)), generation=self.generation)
                    for key in identities if key in self.memory.records}

    def attach(self, mapper):
        records = mapper.semantic_map_records
        def annotated(*args, **kwargs):
            result = records(*args, **kwargs)
            aligned = self.alignment_snapshot()
            for record in result:
                value = aligned.get(record['runtime_instance_id'])
                if value is not None:
                    record['cross_modal_alignment'] = deepcopy(value)
            return result
        mapper.semantic_map_records = annotated

    def report(self):
        with self.condition, self.memory.lock:
            return dict(status=self.status, error=self.error, device=self.device,
                objects=len(self.memory.views), views=sum(map(len, self.memory.views.values())),
                feature_revision=self.memory.revision,
                processed=self.processed, replaced_packets=self.replaced,
                query_generation=self.generation, completed_generation=self.completed_generation,
                query=list(target_key(self.request)), matches=[dict(target_id=r['record']['runtime_instance_id'],
                    similarity=r['similarity'], margin=r['margin'], views=r['views'],
                    purpose=r['purpose']) for r in self.results],
                input_alignment=self.alignment_snapshot())

    def submit(self, image, detections, masks, mapper, timestamp, pose, *, aligned=()):
        """Only same-frame real map associations, irrespective of current query."""
        if self.stopped or self.error is not None or mapper is None or masks is None:
            return
        batch = mapper.last_observation_batch
        pose = np.asarray(pose)
        if (batch is None or batch[3] != timestamp or not math.isfinite(timestamp)
                or pose.shape != (4, 4) or not np.isfinite(pose).all()):
            return
        from mapping.semantic_instance_mapper import instance_class_name
        import cv2
        records = mapper.navigation_records()
        self.memory.update_records(records)
        by_id = {old: r for r in records for old in (r['runtime_instance_id'], *r.get('merged_from', []))}
        eligible = []
        views = {}
        for detection, mask, name, identity in zip(detections, masks, batch[0], batch[4]):
            if identity is None or not math.isfinite(detection.confidence) or detection.confidence < .25:
                continue
            record = by_id.get(f'{instance_class_name(name)}_{identity:02d}')
            if record is None:
                continue
            mask = np.asarray(mask)
            region = image_region(image, detection.box, mask)
            if region is None:
                continue
            x1,y1,x2,y2 = region.box
            support = mask[y1:y2, x1:x2] > .5
            crop = region.pixels
            delta = pose[:3, 3] - np.asarray(record['position_world'])
            distance = float(np.linalg.norm(delta))
            if distance < .1:
                continue
            sharpness = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
            view = dict(timestamp=float(timestamp), camera_position=pose[:3, 3].tolist(),
                direction=(delta/distance).tolist(), range=distance,
                region=region.metadata(),
                quality=float(detection.confidence)*min(1.,support.mean())*min(1.,sharpness/100.+.1))
            key = record['runtime_instance_id']
            views[key] = view
            if self.memory.needs_view(key, view):
                with self.memory.lock:
                    last = max((s['timestamp'] for s in self.memory.views.get(key, [])), default=-math.inf)
                eligible.append((1, last, key, view, crop, None))
        observations = []
        aligned_keys = set()
        for observation in aligned:
            identity = self.memory.aliases.get(observation['identity'])
            if (observation['timestamp'] != timestamp or identity not in views
                    or tuple(observation['query']) != target_key(self.request)):
                continue
            region, evidence = observation['region'], observation['evidence']
            if region.metadata() != evidence['region']:
                continue
            view = dict(views[identity], region=region.metadata())
            observations.append((0, timestamp, identity, view, region.pixels.copy(), deepcopy(evidence)))
            aligned_keys.add(identity)
        packet = sorted(observations + [p for p in eligible if p[2] not in aligned_keys],
                        key=lambda item: (item[0], item[1], item[2]))[:3]
        with self.condition:
            if self.pending is not None:
                self.replaced += 1
            self.pending = packet
            self.condition.notify()

    def _run(self):
        try:
            if self.encoder is None:
                import torch
                from vision_language.clip_interface import CLIPInterface
                self.encoder = CLIPInterface(device='cuda:0' if torch.cuda.is_available() else 'cpu')
            self.encoder.load()
            self.device = self.encoder.device
            self.status = 'ready'
            generation, texts = -1, None
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.pending is not None
                                            or generation != self.generation)
                    if self.stopped:
                        break
                    packet, self.pending = self.pending or [], None
                    request, current_generation = self.request, self.generation
                if generation != current_generation:
                    texts = self._text_features(language_query(request))
                    generation = current_generation
                for _, _, key, view, crop, evidence in packet:
                    if self.stopped:
                        break
                    if self.memory.needs_view(key, view) or evidence is not None:
                        feature = self.encoder.encode_image(crop)
                        self.memory.add(key, view, feature)
                        self.processed += 1
                        if evidence is not None:
                            comparison = compare_evidence(evidence, self._text_features(evidence['concepts']) @ feature)
                            with self.condition, self.memory.lock:
                                if generation == self.generation:
                                    key = self.memory.aliases.get(key)
                                    if key is not None:self.alignment.add(key, view['timestamp'], comparison)
                with self.condition, self.memory.lock:
                    self.alignment.reconcile(self.memory.aliases)
                results = self.memory.query(request, texts)
                with self.condition:
                    if generation == self.generation:
                        self.results = results
                        self.completed_generation = generation
        except Exception as error:
            self.error, self.status = f'{type(error).__name__}: {error}', 'unavailable'
            # CLIP is an observation aid. Keep the existing real SAM3 detection,
            # mapping, motion and confirmation paths available if the model fails.
            print(f'--- CLIP 语义记忆不可用：{self.error}；继续使用现有感知 ----')
        finally:
            if self.encoder is not None:
                self.encoder.close()

    def _text_features(self, concepts):
        key = tuple(concepts)
        if key not in self.text_cache:
            features = self.encoder.encode_texts(key)
            if len(self.text_cache) >= 16:self.text_cache.pop(next(iter(self.text_cache)))
            self.text_cache[key] = features
        return self.text_cache[key]

    def close(self):
        with self.condition:
            self.stopped = True
            self.pending = None
            self.condition.notify()
        if self.thread is not None:
            self.thread.join(timeout=15.)
            if self.thread.is_alive():
                raise TimeoutError('CLIP memory worker did not stop')
        if self.output_path is not None:
            self.memory.save(self.output_path, dict(source='official_openai_clip', architecture='ViT-B/32'))
