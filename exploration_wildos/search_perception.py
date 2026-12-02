"""Search-only target prompts and preview, with full background mapping."""
from dataclasses import replace
import time
import numpy as np
from .search_alignment import target_concepts as target_prompts


def overlap(first, second):
    a,b=np.asarray(first,float),np.asarray(second,float)
    intersection=np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=np.maximum(0.,a[2:]-a[:2]).prod()+np.maximum(0.,b[2:]-b[:2]).prod()-intersection
    return float(intersection/union) if union>0 else 0.


def observed_color_scores(image, mask, box):
    """Measure pixels inside both the predicted mask and box, never the prompt."""
    from detections.vehicle_color import vehicle_color_scores
    mask = np.asarray(mask)
    if mask.shape != image.shape[:2]:
        return {}
    h,w = image.shape[:2]
    x1,y1,x2,y2 = map(int,box)
    x1,x2 = np.clip([x1,x2],0,w)
    y1,y2 = np.clip([y1,y2],0,h)
    support = np.zeros((h,w),dtype=bool)
    support[y1:y2,x1:x2] = mask[y1:y2,x1:x2]>.5
    return vehicle_color_scores(image,support)


class SearchDetector:
    """One worker owns both inference passes; only target detections are drawn."""
    def __init__(self, detector, request):
        self.inner, self.request = detector, request
        self.prompts = target_prompts(request)
        self.masks, self.visual_masks, self.visual_detections = [], [], []
        self.target_labels = []
        self.color_candidates = []
        self.visual_color_evidence = []
        self.semantic_candidates = []
        self._probe_index = 0
        self.pending_request = None
        self.target_tracking = None
        self.type_candidates = []
        self.vehicle_type_annotations = []
        self._type_probe_index = 0
        self._type_focus = None
        self._pinned_type_box = None
        self.perception_metrics = {}
        self.text_candidates = []
        self._attribute_turn = 0
        self.alignment_regions = {}
        self.alignment_observations = []
        self.input_alignment_enabled = False
        self.class_alignment_candidates = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def detect(self, image):
        from detections.object_detect import Detection
        from .target_search import matches_clue
        started=time.monotonic()
        self.perception_metrics=dict(stages_ms={},type_probe=None)
        pending = self.pending_request
        if pending is not None:
            self.request = pending
            self.prompts = target_prompts(pending)
            self.pending_request = None
            self._type_focus = None
            self._pinned_type_box = None
        tracking=self.target_tracking
        self.visual_detections, self.visual_masks, self.target_labels = [], [], []
        self.color_candidates = []
        self.visual_color_evidence = []
        self.semantic_candidates = []
        self.type_candidates = []
        self.vehicle_type_annotations = []
        self.masks=[]
        self.text_candidates=[]
        self.alignment_regions = {}
        self.alignment_observations = []
        self.class_alignment_candidates = []
        background=list(self.inner.detect(image))
        self.perception_metrics['stages_ms']['background']=1000*(time.monotonic()-started)
        background_masks=list(self.inner.masks) if self.inner.config.backend=='sam3' else []
        config=self.inner.config
        if config.backend=='sam3':
            query_target=tracking is None or tracking.should_detect()
            if query_target:
                target_started=time.monotonic()
                try:
                    self.inner.config=replace(config,class_prompts=self.prompts)
                    targets=self.inner.detect(image)
                    masks=list(self.inner.masks)
                finally:
                    self.inner.config=config
                if tracking is not None:tracking.queried(self.request)
                self.perception_metrics['stages_ms']['target']=1000*(time.monotonic()-target_started)
            else:
                # These remain REAL SAM3 background detections, not propagated
                # boxes. Full background mapping is never fed tracker output.
                targets=background[:]
                masks=background_masks[:]
            probes=[]
            for target,mask in zip(targets,masks):
                # Preserve canonical categories in the existing mapper. A phrase
                # such as "red car" must never become a new object category/ID.
                label=target.class_name
                canonical=label
                if self.request.color and canonical.startswith(self.request.color+' '):
                    canonical=canonical[len(self.request.color)+1:]
                from .search_vehicle_types import without_vehicle_type
                if canonical in {'sedan car','sport utility vehicle','sedan','suv'}:canonical='car'
                if not matches_clue({'class_name':canonical},
                                    replace(without_vehicle_type(self.request),class_name=self.request.class_name or 'vehicle',
                                            color=None,instance_id=None,near_instance_id=None)):
                    continue
                detection=Detection(target.box,target.confidence,canonical)
                if query_target and label in self.prompts:self.text_candidates.append(detection)
                family={'car','truck','bus','van'}
                if not any((r.class_name==canonical or r.class_name in family and canonical in family)
                           and overlap(r.box,target.box)>=.5 for r in background):
                    background.append(detection)
                    background_masks.append(mask)
                pixels=observed_color_scores(image,mask,target.box)
                color=max(pixels,key=pixels.get) if pixels else None
                certainty=pixels.get(color,0.)
                self.color_candidates.append((detection,mask,color,certainty))
                if self.request.color and canonical in family and pixels:
                    from .search_color_fusion import pixel_contradiction, NEUTRAL
                    if (self.input_alignment_enabled or (color!=self.request.color or certainty<.65)
                            and (color in NEUTRAL or not pixel_contradiction(pixels,self.request.color))):
                        probes.append((detection,pixels))
                if self.request.color and (color!=self.request.color or certainty<.6):
                    continue  # Nonmatching/uncertain vehicles still enter mapping above.
                self.visual_detections.append(detection)
                # Bound the display/candidate mask as well, so subsequent color
                # checks cannot count background pixels outside the vehicle box.
                bounded = np.zeros(image.shape[:2],dtype=bool)
                x1,y1,x2,y2 = detection.box
                bounded[y1:y2,x1:x2] = np.asarray(mask)[y1:y2,x1:x2]>.5
                self.visual_masks.append(bounded)
                self.visual_color_evidence.append(None)
                self.target_labels.append(' '.join(value for value in (
                    color if certainty>=.6 else None,canonical) if value))
            self.masks=background_masks
            cars=[d for d in background if d.class_name=='car' and
                  min(d.box[2]-d.box[0],d.box[3]-d.box[1])>=32]
            share_attribute_budget=bool((getattr(self.request,'vehicle_type',None) or self.input_alignment_enabled)
                                        and probes and query_target and cars)
            color_turn=not share_attribute_budget or self._attribute_turn%2==0
            if probes and query_target and color_turn:
                # One local contrastive query per image, rotating among eligible
                # instances. The current target label alone is never a vote.
                from .search_color_probe import compare_vehicle_colors
                probe_started=time.monotonic()
                detection,pixels=probes[self._probe_index%len(probes)]
                self._probe_index+=1
                from .search_alignment import image_region
                mask = next((m for d,m,*_ in self.color_candidates if d is detection), None)
                region = image_region(image, detection.box, mask, min_side=16) if self.input_alignment_enabled else None
                evidence=compare_vehicle_colors(self.inner,image,detection,pixels,self.request.color,region=region)
                if evidence is not None:
                    self.semantic_candidates.append((detection,evidence))
                    if region is not None:self.alignment_regions[region.region_id] = region
                self.perception_metrics['stages_ms']['color_probe']=1000*(time.monotonic()-probe_started)
            # One independent, competing-style comparison per real image.
            # Background detections remain the sole source of mapping geometry.
            eligible_cars=cars
            if getattr(self.request,'vehicle_type',None):
                focus=[d for d,_,color,certainty in self.color_candidates
                       if not self.request.color or color==self.request.color and certainty>=.6]
                if not focus and self.request.color:
                    from .search_color_fusion import pixel_contradiction
                    for d,mask,_,_ in self.color_candidates:
                        pixels=observed_color_scores(image,mask,d.box)
                        if pixels.get(self.request.color,0.)>=.12 and not pixel_contradiction(pixels,self.request.color):
                            focus.append(d)
                preferred=[d for d in cars if any(overlap(d.box,t.box)>=.5 for t in focus)]
                if preferred:cars=preferred
                if self._pinned_type_box is not None:
                    ranked=sorted(((overlap(d.box,self._pinned_type_box),d) for d in eligible_cars),key=lambda item:-item[0])
                    if ranked and ranked[0][0]>=.3 and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.1):
                        cars=[ranked[0][1]]
            class_alignment = (self.input_alignment_enabled and not self.request.color
                               and not getattr(self.request, 'vehicle_type', None))
            if class_alignment and query_target:
                from .search_alignment import image_region, compare_region_classes
                eligible = [(d,m) for d,m in zip(background,background_masks)
                            if matches_clue({'class_name':d.class_name},replace(self.request,
                                class_name=self.request.class_name or 'vehicle',instance_id=None,near_instance_id=None))
                            and min(d.box[2]-d.box[0],d.box[3]-d.box[1])>=32]
                if eligible:
                    detection,mask = eligible[self._type_probe_index % len(eligible)]
                    self._type_probe_index += 1
                    region = image_region(image,detection.box,mask)
                    if region is not None:
                        evidence = compare_region_classes(self.inner,region,self.request)
                        self.class_alignment_candidates.append((detection,evidence))
                        self.alignment_regions[region.region_id] = region
            elif cars and (not share_attribute_budget or not color_turn):
                from .search_vehicle_types import compare_vehicle_types
                probe_started=time.monotonic()
                detection=cars[self._type_probe_index%len(cars)]
                focus=self._type_focus
                ranked=sorted(((overlap(d.box,focus['box']),d) for d in cars),
                              key=lambda item:-item[0]) if focus is not None else []
                if (ranked and time.monotonic()-focus['at']<=30. and focus['probes']<5
                        and ranked[0][0]>=.3 and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.1)):
                    detection=ranked[0][1]
                else:
                    self._type_probe_index+=1
                    self._type_focus=None
                from .search_alignment import image_region
                mask = next((m for d,m in zip(background,background_masks) if d is detection), None)
                region = image_region(image, detection.box, mask) if self.input_alignment_enabled else None
                evidence=compare_vehicle_types(self.inner,image,detection,region=region)
                if evidence is not None:self.type_candidates.append((detection,evidence))
                if evidence is not None and region is not None:self.alignment_regions[region.region_id] = region
                self.perception_metrics['stages_ms']['type_probe']=1000*(time.monotonic()-probe_started)
            if share_attribute_budget:self._attribute_turn+=1
            self.perception_metrics.update(type_eligible_cars=len(cars),type_probes=len(self.type_candidates))
        else:
            # Keep legacy backend usable; text-conditioned SAM3 is the default.
            self.visual_detections=[r for r in background if not self.request.color and matches_clue(
                {'class_name':r.class_name},
                replace(self.request,class_name=self.request.class_name or 'vehicle',instance_id=None,near_instance_id=None))]
            self.target_labels=[r.class_name for r in self.visual_detections]
        self.last_inference_seconds=time.monotonic()-started
        self.perception_metrics['detection_seconds']=self.last_inference_seconds
        return background

    def refine_vehicle_types(self, mapper, detections):
        """Bind real ROI evidence only after unique canonical map association."""
        policy=getattr(mapper,'search_vehicle_types',None)
        batch=getattr(mapper,'last_observation_batch',None)
        if policy is None or batch is None:
            if getattr(self.request,'vehicle_type',None):self._filter_vehicle_type()
            return
        from .search_vehicle_types import type_fields
        policy.reconcile(mapper)
        if self._type_focus is not None:
            identity=mapper._vehicles.canonical_id(self._type_focus['identity'])
            boxes=[d.box for d,i in zip(detections,batch[4]) if i is not None
                   and d.class_name=='car' and mapper._vehicles.canonical_id(i)==identity]
            if len(boxes)==1:self._type_focus.update(identity=identity,box=boxes[0])
            else:self._type_focus=None
        tracking=self.target_tracking
        self._pinned_type_box=None
        if tracking is not None and getattr(self.request,'vehicle_type',None):
            pinned=tracking.snapshot()['target_id']
            if pinned is not None and pinned.startswith('vehicle_'):
                identity=mapper._vehicles.canonical_id(int(pinned.split('_')[-1]))
                boxes=[d.box for d,i in zip(detections,batch[4]) if i is not None
                       and d.class_name=='car' and mapper._vehicles.canonical_id(i)==identity]
                if len(boxes)==1:self._pinned_type_box=boxes[0]
        for detection,evidence in self.type_candidates:
            identities={}
            for other,identity in zip(detections,batch[4]):
                if identity is not None and other.class_name=='car':
                    identity=mapper._vehicles.canonical_id(identity)
                    identities[identity]=max(identities.get(identity,0.),overlap(detection.box,other.box))
            ranked=sorted(identities.items(),key=lambda item:-item[1])
            if ranked and ranked[0][1]>=.5 and (len(ranked)==1 or ranked[0][1]-ranked[1][1]>=.1):
                identity=ranked[0][0]
                policy.observe(identity,batch[3],evidence)
                self._align_observation(f'vehicle_{identity:02d}', evidence, batch[3])
                decision=policy.decision(identity,batch[3])
                previous=self._type_focus
                probes=previous['probes']+1 if previous and previous['identity']==identity else 1
                self._type_focus=dict(identity=identity,box=detection.box,probes=probes,at=time.monotonic())
                if decision['status']=='confirmed':
                    self._type_focus=None
                self.perception_metrics['type_probe']=dict(identity=f'vehicle_{identity:02d}',
                    supporting_frames=decision['supporting_frames'],status=decision['status'],
                    latest_winner=decision.get('latest_winner'),continued=bool(previous and previous['identity']==identity))
            else:
                self._type_focus=None
                self.perception_metrics['type_probe']=dict(status='ambiguous_or_unmapped')
        self.vehicle_type_annotations=[(d,type_fields(policy.decision(
            mapper._vehicles.canonical_id(identity),batch[3])))
            for d,identity in zip(detections,batch[4]) if identity is not None and d.class_name=='car']
        self._filter_vehicle_type()

    def vehicle_type_fields(self, detection):
        ranked=sorted(((overlap(detection.box,d.box),e) for d,e in self.vehicle_type_annotations),
                      key=lambda pair:-pair[0])
        return ranked[0][1] if ranked and ranked[0][0]>=.5 and (
            len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.1) else {}

    def _filter_vehicle_type(self):
        from .search_vehicle_types import matches_vehicle_type
        selected=[i for i,d in enumerate(self.visual_detections)
                  if matches_vehicle_type(self.vehicle_type_fields(d),self.request)]
        self.visual_detections=[self.visual_detections[i] for i in selected]
        self.visual_masks=[self.visual_masks[i] for i in selected]
        self.visual_color_evidence=[self.visual_color_evidence[i] for i in selected]
        self.target_labels=[self.target_labels[i] for i in selected]
        for i,d in enumerate(self.visual_detections):
            fields=self.vehicle_type_fields(d)
            if fields.get('vehicle_type_status')=='confirmed':
                self.target_labels[i]=self.target_labels[i].removesuffix(d.class_name)+fields['vehicle_type']

    def refine_colors(self,mapper,detections):
        policy=getattr(mapper,'search_colors',None)
        batch=getattr(mapper,'last_observation_batch',None)
        if policy is None or batch is None:
            return
        def associate(detection):
            by_identity={}
            for other,identity in zip(detections,batch[4]):
                if identity is not None and other.class_name in {'car','truck','bus','van'}:
                    canonical=mapper._vehicles.canonical_id(identity)
                    by_identity[canonical]=max(by_identity.get(canonical,0.),overlap(detection.box,other.box))
            ranked=sorted(by_identity.items(),key=lambda pair:-pair[1])
            if (not ranked or ranked[0][1]<.5
                    or len(ranked)>1 and ranked[0][1]-ranked[1][1]<.1):
                return None
            return ranked[0][0]
        for detection,evidence in self.semantic_candidates:
            identity=associate(detection)
            if identity is not None:
                policy.observe_text(identity,batch[3],evidence)
                self._align_observation(f'vehicle_{identity:02d}', evidence, batch[3])
        selected=[]
        for detection,mask,color,certainty in self.color_candidates:
            identity=associate(detection)
            if identity is None:
                # Preserve the existing strict single-frame candidate rule when
                # no canonical map instance is available yet.
                if not self.request.color or (color==self.request.color and certainty>=.6):
                    selected.append((detection,mask,color if certainty>=.6 else None,None))
                continue
            decision=policy.decision(identity)
            if self.request.color:
                if decision['color']!=self.request.color or decision['confidence']<.6:
                    continue
                if decision['basis']=='multi_frame_dominance' and (color!=self.request.color or certainty<.45):
                    continue
            selected.append((detection,mask,decision['color'] if decision['color']!='unknown' else None,decision))
        self.visual_detections=[];self.visual_masks=[];self.target_labels=[]
        self.visual_color_evidence=[]
        for detection,mask,color,evidence in selected:
            bounded=np.zeros(np.asarray(mask).shape,dtype=bool)
            x1,y1,x2,y2=detection.box
            bounded[y1:y2,x1:x2]=np.asarray(mask)[y1:y2,x1:x2]>.5
            self.visual_detections.append(detection);self.visual_masks.append(bounded)
            self.visual_color_evidence.append(evidence)
            self.target_labels.append(' '.join(v for v in (color,detection.class_name) if v))

    def _align_observation(self, identity, evidence, stamp):
        aligned = evidence.get('alignment')
        if aligned is None:
            return
        region = self.alignment_regions.get(aligned['region']['region_id'])
        if region is not None:
            from .search_vehicle_types import target_key
            self.alignment_observations.append(dict(identity=identity,
                timestamp=float(stamp), query=target_key(self.request), evidence=aligned, region=region))

    def refine_class_alignment(self, mapper, detections):
        from mapping.semantic_instance_mapper import instance_class_name
        batch = mapper.last_observation_batch
        if batch is None:
            return
        for detection,evidence in self.class_alignment_candidates:
            identities = {}
            for other,name,identity in zip(detections,batch[0],batch[4]):
                if identity is None:
                    continue
                prefix = instance_class_name(name)
                if prefix == 'vehicle':identity = mapper._vehicles.canonical_id(identity)
                key = f'{prefix}_{identity:02d}'
                identities[key] = max(identities.get(key,0.),overlap(detection.box,other.box))
            ranked = sorted(identities.items(),key=lambda pair:-pair[1])
            if ranked and ranked[0][1]>=.5 and (len(ranked)==1 or ranked[0][1]-ranked[1][1]>=.1):
                self._align_observation(ranked[0][0],evidence,batch[3])

    def draw(self, image, detections):
        import cv2
        output=image.copy()
        for detection,label in zip(self.visual_detections,self.target_labels):
            x1,y1,x2,y2=map(int,detection.box)
            cv2.rectangle(output,(x1,y1),(x2,y2),(0,255,255),2)
            cv2.putText(output,f'{label} {detection.confidence:.2f}',(x1,max(15,y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1,cv2.LINE_AA)
        return output
