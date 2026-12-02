"""Search-only vehicle body styles, measured by SAM3 rather than query labels."""
from dataclasses import dataclass, replace
import math
import statistics

import numpy as np

from navigation.target import SemanticTargetRequest, select_targets as base_select_targets
from .search_alignment import TYPE_CONCEPTS, TYPE_VALUES


@dataclass(frozen=True)
class VehicleSearchRequest(SemanticTargetRequest):
    vehicle_type: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.vehicle_type is not None:
            if not isinstance(self.vehicle_type,str):raise ValueError('车型必须是 sedan / suv。')
            value=self.vehicle_type.strip().lower()
            if value not in {'sedan','suv'} or self.class_name not in {'car','vehicle'}:
                raise ValueError('车型仅支持车辆的 sedan / suv。')
            object.__setattr__(self,'vehicle_type',value)


def without_vehicle_type(request):
    return replace(request,vehicle_type=None) if isinstance(request,VehicleSearchRequest) else request


def target_key(request):
    key=(request.class_name,request.color,request.instance_id,
         request.near_instance_id,request.near_distance)
    style=getattr(request,'vehicle_type',None)
    return key+(style,) if style else key


def matches_vehicle_type(record, request):
    style=getattr(request,'vehicle_type',None)
    return (not style or record.get('vehicle_type')==style
            and record.get('vehicle_type_status')=='confirmed'
            and record.get('vehicle_type_confidence',0.)>=.65)


def select_targets(records, request, current_ned, frame_timestamp, **kwargs):
    from .search_alignment import alignment_conflict
    return [r for r in base_select_targets(records,request,current_ned,frame_timestamp,**kwargs)
            if matches_vehicle_type(r,request) and not alignment_conflict(r, request, frame_timestamp)]


def type_fields(evidence):
    return dict(vehicle_type=evidence['vehicle_type'],
        vehicle_type_status=evidence['status'],vehicle_type_confidence=evidence['confidence'],
        vehicle_type_evidence=evidence)


# These phrases survive the shared client's coarse-category normalization.
# "sedan" / "suv" alone would both be normalized to "car" before comparison.
TYPE_PROMPTS=TYPE_CONCEPTS
TYPE_LABELS={'sedan car':'sedan','sport utility vehicle':'suv',
             'hatchback car':'other','station wagon':'other','van':'other','truck':'other',
             'pickup truck':'other'}


def type_vote(scores):
    first,second=sorted(scores,key=lambda s:-scores[s])[:2]
    margin=scores[first]-scores[second]
    return (first if scores[first]>=.65 and margin>=.15 else None),margin


def compare_vehicle_types(detector, image, detection, *, region=None):
    """One bounded ROI, identical competing prompts, no requested-type input."""
    from .search_perception import overlap
    x1,y1,x2,y2=map(int,detection.box)
    if min(x2-x1,y2-y1)<32:return None
    if region is not None:
        crop = region.pixels
        a,b,c,d = region.box
        expected=region.object_box
    else:
        h,w=image.shape[:2]
        pad=int(.12*max(x2-x1,y2-y1))
        a,b,c,d=max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad)
        crop=image[b:d,a:c]
        scale=min(1.,384./max(crop.shape[:2]))
        if scale<1.:
            import cv2
            crop=cv2.resize(crop,None,fx=scale,fy=scale)
        expected=np.array([x1-a,y1-b,x2-a,y2-b])*scale
    config=detector.config
    try:
        detector.config=replace(config,class_prompts=TYPE_PROMPTS)
        results=detector.detect(crop)
    finally:
        detector.config=config
    scores=dict(sedan=0.,suv=0.,other=0.)
    concept_scores = dict.fromkeys(TYPE_PROMPTS, 0.)
    for item in results:
        style=TYPE_LABELS.get(item.class_name)
        if style is None or not math.isfinite(item.confidence):continue
        if overlap(expected,item.box)<.45:continue
        scores[style]=max(scores[style],float(np.clip(item.confidence,0.,1.)))
        label = 'pickup truck' if item.class_name == 'truck' else item.class_name
        if label in concept_scores:concept_scores[label] = max(concept_scores[label],float(np.clip(item.confidence,0.,1.)))
    winner,margin=type_vote(scores)
    result = dict(source='sam3_vehicle_type_roi',scores=scores,margin=margin,winner=winner,
                prompts=list(TYPE_PROMPTS),crop_box=[a,b,c,d],evidence_kind='detection')
    if region is not None:
        result['alignment'] = dict(attribute='vehicle_type', concepts=list(TYPE_PROMPTS),
            values=list(TYPE_VALUES),sam3_scores=list(concept_scores.values()),region=region.metadata())
    return result


class SearchVehicleTypes:
    """At most eight independent real probes per canonical mapped vehicle."""
    def __init__(self):
        self.frames={}

    def observe(self, identity, stamp, evidence):
        if evidence.get('source')!='sam3_vehicle_type_roi' or evidence.get('evidence_kind')!='detection':return
        scores=evidence.get('scores',{})
        if set(scores)!={'sedan','suv','other'} or any(
                not math.isfinite(v) or not 0<=v<=1 for v in scores.values()):return
        history=self.frames.setdefault(identity,[])
        if history and stamp<=history[-1][0]:return
        # Recompute the vote; never trust a label copied from the target prompt.
        winner,_=type_vote(scores)
        history.append((stamp,dict(scores=dict(scores),winner=winner)))
        history[:]=history[-8:]

    def decision(self, identity, now):
        samples=self.frames.get(identity,[])
        intervals=[b[0]-a[0] for a,b in zip(samples,samples[1:]) if b[0]>a[0]]
        period=statistics.median(intervals) if intervals else 0.
        window=max(30.,min(90.,4*period))
        freshness=max(6.,min(30.,2*period))
        history=[(t,e) for t,e in samples if 0<=now-t<=window][-5:]
        result=dict(vehicle_type='unknown',status='uncertain',confidence=0.,frames=len(history),
                    source='sam3_vehicle_type_consensus',reason='insufficient_type_evidence',
                    last_seen=None,supporting_frames=0,retained=False,
                    window_seconds=window,freshness_seconds=freshness)
        if not history:return result
        result['scores']=history[-1][1]['scores']
        result['latest_winner']=history[-1][1]['winner']
        positives=[(t,e) for t,e in history if e['winner'] is not None]
        if not positives:return result
        stamp,last=positives[-1]
        style=last['winner']
        result['last_seen']=stamp
        if style=='other':
            result['reason']='other_vehicle_body_style'
            return result
        conflict=max((t for t,e in history if e['winner'] not in (None,style)),default=-math.inf)
        support=[(t,e) for t,e in history if t>conflict and e['winner']==style]
        result.update(candidate=style,supporting_frames=len(support))
        gaps=sum(t>stamp for t,_ in history)
        if len(support)<3:
            result['status']='candidate'
            return result
        if gaps>2 or now-stamp>freshness:return result
        confidence=float(np.mean([e['scores'][style] for _,e in support]))*(.9 if gaps else 1.)
        if confidence<.65:return result
        result.update(vehicle_type=style,status='confirmed',confidence=confidence,
                      retained=bool(gaps),reason='multi_frame_type_consensus')
        return result

    def reconcile(self, mapper):
        for old in list(self.frames):
            canonical=mapper._vehicles.canonical_id(old)
            if canonical!=old:
                combined=self.frames.pop(old)+self.frames.get(canonical,[])
                # Conflicting same-frame aliases supply no vote, not two votes.
                merged={}
                for stamp,evidence in combined:
                    if stamp in merged and merged[stamp]['winner']!=evidence['winner']:
                        merged[stamp]=dict(evidence,scores=dict(sedan=0.,suv=0.,other=0.),winner=None)
                    else:merged[stamp]=evidence
                self.frames[canonical]=sorted(merged.items())[-8:]

    def attach(self, mapper):
        mapper.search_vehicle_types=self
        records=mapper.semantic_map_records
        def annotated(*args,**kwargs):
            result=records(*args,**kwargs)
            self.reconcile(mapper)
            for record in result:
                key=record['runtime_instance_id']
                if key.startswith('vehicle_'):
                    identity=mapper._vehicles.canonical_id(int(key.split('_')[-1]))
                    record.update(type_fields(self.decision(identity,record['last_seen'])))
            return result
        mapper.semantic_map_records=annotated
