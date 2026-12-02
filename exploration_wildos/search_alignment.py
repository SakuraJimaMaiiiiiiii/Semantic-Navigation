"""Shared concepts, exact image regions and auditable inference-level agreement.

Frozen SAM3 and CLIP retain their own encoders and score scales. This module
aligns inputs and decisions; it does not claim a trained shared feature space.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np


TYPE_CONCEPTS = ('sedan car', 'sport utility vehicle', 'hatchback car',
                 'station wagon', 'van', 'pickup truck')
TYPE_VALUES = ('sedan', 'suv', 'other', 'other', 'other', 'other')


def target_concepts(request):
    names = ('car', 'truck', 'bus', 'van') if request.class_name in (None, 'vehicle') else (request.class_name,)
    style = getattr(request, 'vehicle_type', None)
    if style:
        names = (TYPE_CONCEPTS[0 if style == 'sedan' else 1],)
    return tuple(' '.join(p for p in (request.color, name) if p) for name in names)


def query_concepts(request):
    """Both models use these exact noun phrases; positive concepts come first."""
    from .search_color_fusion import COLORS
    from dataclasses import replace
    positive = target_concepts(request)
    negative = []
    if request.color:
        for color in sorted(COLORS - {request.color}):
            negative.extend(target_concepts(replace(request, color=color)))
    if getattr(request, 'vehicle_type', None):
        selected = TYPE_CONCEPTS[0 if request.vehicle_type == 'sedan' else 1]
        negative.extend(' '.join(p for p in (request.color, value) if p)
                        for value in TYPE_CONCEPTS if value != selected)
    return positive + tuple(negative)


@dataclass(frozen=True)
class ImageRegion:
    pixels: np.ndarray
    box: tuple
    scale: float
    region_id: str
    padding: tuple

    @property
    def object_box(self):
        x1,y1,x2,y2 = self.box
        left,top,_,_ = self.padding
        return np.array([left,top,left+x2-x1,top+y2-y1],float)*self.scale

    def metadata(self):
        return dict(region_id=self.region_id, crop_box=list(self.box),
                    image_shape=list(self.pixels.shape), scale=self.scale,
                    padding=list(self.padding),object_box=self.object_box.tolist(),
                    image_contract='uint8_BGR_shared_square_roi/v2')


def image_region(image, box, mask=None, *, min_side=32):
    """One deterministic BGR ROI for both encoders, no JPEG or disk roundtrip."""
    import cv2
    box = np.asarray(box, float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    x1, x2 = np.clip([x1, x2], 0, w); y1, y2 = np.clip([y1, y2], 0, h)
    if min(x2-x1, y2-y1) < min_side:
        return None
    crop = image[y1:y2, x1:x2].copy()
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (h, w):
            return None
        support = mask[y1:y2, x1:x2] > .5
        if support.sum() < 64 or support.mean() < .1:
            return None
        crop[~support] = 127
    # Official CLIP resizes then center-crops. Square padding preserves the full
    # object at either aspect ratio while SAM3 receives exactly the same pixels.
    height,width = crop.shape[:2]
    side = max(height,width)
    left,top = (side-width)//2,(side-height)//2
    padding = (left,top,side-width-left,side-height-top)
    square = np.full((side,side,3),127,np.uint8)
    square[top:top+height,left:left+width] = crop
    crop = square
    scale = min(1., 384./max(crop.shape[:2]))
    if scale < 1.:
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
    digest = hashlib.sha256(str(crop.shape).encode()+crop.tobytes()).hexdigest()
    crop.setflags(write=False)
    return ImageRegion(crop, tuple(map(int, (x1, y1, x2, y2))), scale, digest, padding)


def compare_evidence(evidence, clip_scores):
    """Compare labels/margins, never add uncalibrated SAM3 and CLIP scores."""
    concepts = evidence['concepts']
    values = evidence['values']
    sam = np.asarray(evidence['sam3_scores'], float)
    clip = np.asarray(clip_scores, float)
    if (len(concepts) < 2 or len(set(concepts)) != len(concepts) or len(values) != len(concepts)
            or sam.shape != (len(concepts),) or clip.shape != sam.shape
            or not np.isfinite([sam, clip]).all() or np.any((sam < 0) | (sam > 1))
            or np.any(np.abs(clip) > 1.0001)):
        raise ValueError('Invalid aligned concept scores')
    def winner(scores, floor, margin):
        groups = {}
        for value,score in zip(values,scores):
            groups[value] = max(groups.get(value,-math.inf),float(score))
        ranked = sorted(groups, key=lambda k: (-groups[k], k))
        first = ranked[0]
        gap = groups[first]-groups[ranked[1]] if len(ranked) > 1 else 0.
        return dict(winner=first if groups[first] >= floor and gap >= margin else None,
                    score=groups[first], margin=gap, scores=dict(zip(concepts, map(float, scores))))
    sam_result = winner(sam, .65, .18 if evidence['attribute'] == 'color' else .15)
    clip_result = winner(clip, .22, .015)
    a, b = sam_result['winner'], clip_result['winner']
    status = 'uncertain' if a is None or b is None else ('agreed' if a == b else 'conflict')
    return dict(status=status, winner=a if status == 'agreed' else None,
                attribute=evidence['attribute'], concepts=list(concepts),
                region=evidence['region'], sam3=sam_result, clip=clip_result,
                score_policy='separate_model_margins_no_probability_average')


def compare_region_classes(detector, region, request):
    """One ROI query replaces the subtype probe for class-only search commands."""
    from dataclasses import replace
    from .search_perception import overlap
    from detections.object_detect import canonical_class_name
    positive = target_concepts(request)
    negative = ('car','truck','bus','van','column','fire extinguisher',
                'fire cabinet','exit door','exit sign','signboard')
    concepts = positive + tuple(v for v in negative if v not in positive)
    expected = request.class_name or 'vehicle'
    values = [expected if c in positive else c for c in concepts]
    original = detector.config
    try:
        detector.config = replace(original,class_prompts=concepts)
        detections = detector.detect(region.pixels)
    finally:
        detector.config = original
    scores = dict.fromkeys(concepts,0.)
    names = {canonical_class_name(c):c for c in concepts}
    for detection in detections:
        name = names.get(detection.class_name)
        if (name is not None and math.isfinite(detection.confidence)
                and overlap(region.object_box,detection.box)>=.35):
            scores[name] = max(scores[name],float(np.clip(detection.confidence,0.,1.)))
    return dict(alignment=dict(attribute='class', concepts=list(concepts), values=values,
        sam3_scores=list(scores.values()), region=region.metadata()))


def requested_attributes(request):
    values = tuple((a,v) for a,v in (('color',request.color),
        ('vehicle_type',getattr(request,'vehicle_type',None))) if v is not None)
    return values or (('class',request.class_name or 'vehicle'),)


class AlignmentHistory:
    def __init__(self):
        self.frames = {}

    def add(self, identity, stamp, result):
        key = (identity, result['attribute'])
        history = self.frames.setdefault(key, [])
        if history and stamp <= history[-1]['timestamp']:
            return
        history.append(dict(result, timestamp=float(stamp)))
        del history[:-8]

    def reconcile(self, aliases):
        merged = {}
        for (identity, attribute), history in self.frames.items():
            canonical = aliases.get(identity)
            if canonical is None:
                continue
            destination = merged.setdefault((canonical, attribute), {})
            for frame in history:
                stamp = frame['timestamp']
                previous = destination.get(stamp)
                if previous and (previous['winner'], previous['status']) != (frame['winner'], frame['status']):
                    destination[stamp] = dict(frame, winner=None, status='conflict')
                else:
                    destination[stamp] = frame
        self.frames = {key: sorted(h.values(), key=lambda f: f['timestamp'])[-8:] for key, h in merged.items()}

    def decision(self, identity, request):
        attributes = {}
        requested = requested_attributes(request)
        for attribute, expected in requested:
            history = self.frames.get((identity, attribute), [])
            if not history:
                continue
            latest = history[-1]
            conflict = latest['status'] == 'conflict' or latest['status'] == 'agreed' and latest['winner'] != expected
            veto = max((f['timestamp'] for f in history if f['status'] == 'conflict'
                        or f['winner'] not in (None, expected)), default=-math.inf)
            intervals = np.diff([f['timestamp'] for f in history])
            period = float(np.median(intervals)) if len(intervals) else 0.
            window = max(12., min(60., 4*period))
            support = [f for f in history if f['timestamp'] > veto
                       and latest['timestamp']-f['timestamp'] <= window
                       and f['status'] == 'agreed' and f['winner'] == expected]
            recent = bool(support and latest['timestamp']-support[-1]['timestamp'] <= max(6., min(12., 2*period)))
            attributes[attribute] = dict(latest, requested=expected, supporting_frames=len(support),
                target_status='conflict' if conflict else 'supported' if len(support) >= 3 and recent else 'uncertain')
        state = ('conflict' if any(a['target_status'] == 'conflict' for a in attributes.values()) else
                 'supported' if len(attributes) == len(requested)
                    and all(a['target_status'] == 'supported' for a in attributes.values()) else 'uncertain')
        return dict(status=state, attributes=attributes, source='sam3_clip_aligned_inputs/v1')


def alignment_conflict(record, request, timestamp):
    aligned = record.get('cross_modal_alignment', {})
    if (aligned.get('source') != 'sam3_clip_aligned_inputs/v1'
            or aligned.get('target_concepts') != list(target_concepts(request))):
        return False
    for attribute, expected in requested_attributes(request):
        value = aligned.get('attributes', {}).get(attribute, {})
        if (value.get('requested') == expected
                and value.get('target_status') == 'conflict'
                and 0 <= timestamp-value['timestamp'] <= min(12., request.max_age)):
            return True
    return False
