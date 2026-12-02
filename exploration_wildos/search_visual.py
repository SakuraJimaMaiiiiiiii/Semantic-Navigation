"""Search-only image bearings. No map instance IDs or motion commands here."""
from copy import deepcopy
import math
import threading
import time
import numpy as np
from .search_perception import overlap


def direction_snapshots(visual, after=-float('inf')):
    """Merge raw and fused detections before counting independent image frames."""
    merged={}
    for provider in (getattr(visual,'directional_store',None),visual):
        if provider is None:
            continue
        # Production providers supply compact metadata. Lightweight external
        # providers may expose only the existing recent_snapshots interface.
        reader=getattr(provider,'bearing_snapshots',None)
        snapshots=reader(after) if reader is not None else provider.recent_snapshots()
        for snapshot in snapshots:
            if snapshot is None or snapshot.get('evidence_kind','detection')!='detection':
                continue
            stamp=snapshot['timestamp']
            if stamp<=after:continue
            packet=merged.setdefault(stamp,dict(timestamp=stamp,completed_at=snapshot['completed_at'],candidates=[]))
            packet['completed_at']=min(packet['completed_at'],snapshot['completed_at'])
            packet['candidates'].extend(snapshot['candidates'])
    return [merged[stamp] for stamp in sorted(merged)]


class SearchVisualCandidates:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._snapshot = None
        self.keep_history = False
        self.review_enabled = False
        self.image_identity = None
        self.directional_store = None
        self._review_feature_offset = 0
        self._history = []
        self.perception_metrics = {}
        self.language_memory = None

    def attach(self, worker):
        """Install on this search runtime before its worker starts."""
        segment = worker.segmenter.segment
        def capture(image, detections, **kwargs):
            started=time.monotonic()
            result = segment(image, detections, **kwargs)
            mapped=time.monotonic()
            # Finish all colour evidence before any mapper records are read by
            # image identity or the published semantic frame. A pixel-only read
            # must not prematurely commit a different colour for this frame.
            mapper=getattr(worker.segmenter,'mapper',None)
            worker.detector.refine_colors(mapper,detections)
            worker.detector.refine_vehicle_types(mapper,detections)
            if self.language_memory is not None:
                worker.detector.refine_class_alignment(mapper,detections)
                self.language_memory.submit(image, detections, kwargs.get('masks'), mapper,
                    kwargs['timestamp'], kwargs.get('camera_pose_world'),
                    aligned=worker.detector.alignment_observations)
            aligned = self.language_memory.alignment_snapshot() if self.language_memory is not None else {}
            refined=time.monotonic()
            identity_store = self.image_identity
            appearance=[]
            mapping_associations=[]
            if identity_store is not None:
                records=identity_store.capture(image,detections,kwargs.get('masks'),
                                               mapper,kwargs['timestamp'])
                if records:
                    # capture returns records only for the same completed mapping batch.
                    batch=mapper.last_observation_batch
                    aliases={old:r['runtime_instance_id'] for r in records
                             for old in (r['runtime_instance_id'],*r.get('merged_from',[]))}
                    mapping_associations=[dict(box=list(d.box),identity=aliases.get(f'vehicle_{identity:02d}'))
                        for d,identity in zip(detections,batch[4])
                        if identity is not None]
                    for item in mapping_associations:
                        item['aliases']=[old for old,canonical in aliases.items() if canonical==item['identity']]
                    pose=np.asarray(kwargs.get('camera_pose_world'))
                    request=worker.detector.request
                    if pose.shape==(4,4) and np.isfinite(pose).all():
                        hints=identity_store.guidance(records,request,kwargs['timestamp'],pose[:3,3])
                        for detection,identity in zip(detections,batch[4]):
                            if identity is None or detection.class_name not in {'car','truck','bus','van'}:
                                continue
                            canonical=mapper._vehicles.canonical_id(identity)
                            hint=hints.get(f'vehicle_{canonical:02d}')
                            if hint is not None:
                                appearance.append(dict(box=list(detection.box),evidence=hint))
            if self.directional_store is not None:
                from .search_observation import observation_hints
                masks=kwargs.get('masks')
                hints=observation_hints(worker.detector,image,detections,masks) if masks is not None else []
                worker.detector.perception_metrics['observation_candidates']=len(hints)
                raw=[(d,mask) for d,mask,color,certainty in worker.detector.color_candidates
                     if not worker.detector.request.color or (
                         color==worker.detector.request.color and certainty>=.6)]
                for detection,mask,_ in hints:
                    if not any(overlap(detection.box,d.box)>.9 for d,_ in raw):raw.append((detection,mask))
                masks=[]
                for detection,mask in raw:
                    bounded=np.zeros(image.shape[:2],dtype=bool)
                    x1,y1,x2,y2=detection.box
                    bounded[y1:y2,x1:x2]=np.asarray(mask)[y1:y2,x1:x2]>.5
                    masks.append(bounded)
                self.directional_store.publish(image,[d for d,mask in raw],**dict(kwargs,masks=masks,
                    vehicle_type_annotations=worker.detector.vehicle_type_annotations,
                    mapping_associations=mapping_associations,
                    alignment_annotations=aligned,
                    observation_annotations=[(d,e) for d,mask,e in hints]))
            options = dict(kwargs, masks=worker.detector.visual_masks,
                vehicle_type_annotations=worker.detector.vehicle_type_annotations,
                color_evidence=worker.detector.visual_color_evidence,
                appearance_evidence=appearance,mapping_associations=mapping_associations,
                alignment_annotations=aligned,
                review_conflicts=[dict(class_name=d.class_name,confidence=float(d.confidence),
                    box=list(d.box),color=color,color_confidence=float(certainty),review_conflict_only=True,
                    **worker.detector.vehicle_type_fields(d))
                    for d,mask,color,certainty in worker.detector.color_candidates
                    if not any(overlap(d.box,v.box)>.9 for v in worker.detector.visual_detections)][:32])
            if getattr(worker.detector.request,'vehicle_type',None):
                options['review_conflicts'] += [dict(class_name=d.class_name,confidence=float(d.confidence),
                    box=list(d.box),review_conflict_only=True,**fields)
                    for d,fields in worker.detector.vehicle_type_annotations
                    if (fields['vehicle_type_status']=='confirmed' and
                        fields['vehicle_type']!=worker.detector.request.vehicle_type) or
                       fields['vehicle_type_evidence'].get('latest_winner') not in
                           (None,worker.detector.request.vehicle_type)][:32]
            self.publish(image, worker.detector.visual_detections, **options)
            tracking=worker.detector.target_tracking
            if tracking is not None:
                tracking.submit_detection(image,self.snapshot(),worker.detector.request)
            self.perception_metrics=deepcopy(worker.detector.perception_metrics)
            self.perception_metrics.update(mapping_seconds=mapped-started,
                attributes_seconds=refined-mapped,association_review_seconds=time.monotonic()-refined)
            cache=getattr(mapper,'search_frame_records',None)
            if cache is not None:self.perception_metrics['geometry_cache']=cache.report()
            # Both live panels show only the search target. The original
            # segmenter above still receives every mapping detection/mask.
            return worker.detector.draw(image, detections), result[1]
        worker.segmenter.segment = capture

    def publish(self, image, detections, *, camera_intrinsics=None,
                camera_pose_world=None, timestamp=None, masks=None, color_evidence=(), appearance_evidence=(),
                mapping_associations=(), review_conflicts=(), vehicle_type_annotations=(), observation_annotations=(),
                alignment_annotations=None, **kwargs):
        from detections.vehicle_color import vehicle_color_scores
        candidates = []
        feature_indices=set()
        if self.review_enabled and len(detections):
            feature_indices={(self._review_feature_offset+i)%len(detections)
                             for i in range(min(4,len(detections)))}
            self._review_feature_offset=(self._review_feature_offset+4)%len(detections)
        k, pose = np.asarray(camera_intrinsics), np.asarray(camera_pose_world)
        if (k.shape == (3,3) and pose.shape == (4,4) and np.isfinite(k).all()
                and np.isfinite(pose).all() and k[0,0] > 0 and k[1,1] > 0):
            height, width = image.shape[:2]
            for index, detection in enumerate(detections):
                x1,y1,x2,y2 = np.asarray(detection.box, float)
                if not np.isfinite([x1,y1,x2,y2,detection.confidence]).all():
                    continue
                x1,x2 = np.clip([x1,x2],0,width)
                y1,y2 = np.clip([y1,y2],0,height)
                if x2 <= x1 or y2 <= y1:
                    continue
                ray = pose[:3,:3] @ np.array([((x1+x2)/2-k[0,2])/k[0,0],
                                              ((y1+y2)/2-k[1,2])/k[1,1], 1.])
                if np.linalg.norm(ray[:2]) < 1e-6:
                    continue
                colors = {}
                if masks is not None and index < len(masks):
                    mask = np.asarray(masks[index])
                    if mask.shape == (height,width):
                        colors = vehicle_color_scores(image, mask > .5)
                color = max(colors, key=colors.get) if colors else None
                certainty=colors.get(color,0.)
                evidence=color_evidence[index] if index<len(color_evidence) else None
                pixel_color,pixel_share=color,certainty
                if (evidence and evidence.get('basis')=='multi_frame_dominance'
                        and evidence.get('frames',0)>=3 and evidence.get('color')==color
                        and certainty>=.45):
                    certainty=evidence['confidence']
                elif (evidence and evidence.get('basis')=='semantic_pixel_temporal_fusion'
                        and evidence.get('frames',0)>=3 and evidence.get('color') not in (None,'unknown')
                        and evidence.get('confidence',0.)>=.6):
                    color,certainty=evidence['color'],evidence['confidence']
                from .search_perception import overlap
                associations=sorted(((overlap(detection.box,item['box']),item['evidence'])
                                     for item in appearance_evidence),key=lambda pair:-pair[0])
                appearance=(associations[0][1] if associations and associations[0][0]>=.5
                    and (len(associations)==1 or associations[0][0]-associations[1][0]>=.1) else None)
                candidates.append(dict(class_name=detection.class_name,
                    confidence=float(detection.confidence), color=color,
                    pixel_color=pixel_color,pixel_share=pixel_share,
                    color_confidence=certainty, color_evidence=evidence, last_seen=float(timestamp),
                    appearance=appearance,
                    bearing_world=math.atan2(ray[1],ray[0]),
                    ray_unit_ned=(ray/np.linalg.norm(ray)).tolist(),
                    direction_unit_ned=[float(ray[0]/np.linalg.norm(ray[:2])),
                                        float(ray[1]/np.linalg.norm(ray[:2])),0.],
                    camera_position=pose[:3,3].tolist(), source='live_image_detection'))
                types=sorted(((overlap(detection.box,d.box),fields) for d,fields in vehicle_type_annotations),
                             key=lambda pair:-pair[0])
                if types and types[0][0]>=.5 and (len(types)==1 or types[0][0]-types[1][0]>=.1):
                    candidates[-1].update(deepcopy(types[0][1]))
                hints=sorted(((overlap(detection.box,d.box),hint) for d,hint in observation_annotations),
                             key=lambda pair:-pair[0])
                if hints and hints[0][0]>=.5 and (len(hints)==1 or hints[0][0]-hints[1][0]>=.1):
                    candidates[-1]['observation_hint']=deepcopy(hints[0][1])
                associations=sorted(((overlap(detection.box,item['box']),item['identity'])
                    for item in mapping_associations if item['identity']),key=lambda pair:-pair[0])
                identity=(associations[0][1] if associations and associations[0][0]>=.5
                    and (len(associations)==1 or associations[0][0]-associations[1][0]>=.1) else None)
                candidates[-1].update(mapped_identity=identity,mapped_aliases=next((item.get('aliases',[])
                    for item in mapping_associations if item['identity']==identity),[]))
                if alignment_annotations and identity in alignment_annotations:
                    candidates[-1]['cross_modal_alignment'] = deepcopy(alignment_annotations[identity])
                if self.review_enabled and index<32:
                    from .search_image_identity import extract_features
                    import cv2
                    clue=candidates[-1]
                    support=np.zeros((height,width),np.uint8)
                    if masks is not None and index<len(masks) and np.asarray(masks[index]).shape==(height,width):
                        a,b,c,d=map(int,(x1,y1,x2,y2))
                        support[b:d,a:c]=(np.asarray(masks[index])[b:d,a:c]>.5).astype(np.uint8)
                    features=(self.image_identity.frame_features(identity,timestamp)
                              if identity and self.image_identity is not None else None)
                    if features is None and index in feature_indices:
                        features=extract_features(image,support)
                    clue.update(box=[float(v) for v in (x1,y1,x2,y2)],
                        mask_grid=cv2.resize(support,(72,40),interpolation=cv2.INTER_NEAREST).tolist(),
                        features=features)
        with self._lock:
            self._snapshot = dict(timestamp=float(timestamp), completed_at=self.clock(),
                                  candidates=candidates,evidence_kind='detection')
            if self.review_enabled:
                self._snapshot['conflicts']=deepcopy(list(review_conflicts))
            if self.review_enabled and k.shape==(3,3) and pose.shape==(4,4):
                self._snapshot.update(camera_intrinsics=k.tolist(),camera_pose_world=pose.tolist(),
                                      image_size=[int(image.shape[1]),int(image.shape[0])])
            if self.keep_history and (candidates or self.review_enabled):
                self._history.append(deepcopy(self._snapshot))
                del self._history[:-64]

    def snapshot(self):
        with self._lock:
            return deepcopy(self._snapshot)

    def recent_snapshots(self):
        with self._lock:
            return deepcopy(self._history if self.keep_history else
                            [self._snapshot] if self._snapshot is not None else [])

    def review_snapshots(self, after, not_before):
        with self._lock:
            source=self._history if self.keep_history else ([self._snapshot] if self._snapshot else [])
            pending=[p for p in source if p['timestamp']>after and p['timestamp']>=not_before]
            return deepcopy([min(pending,key=lambda p:p['timestamp'])]) if pending else []

    def bearing_snapshots(self, after):
        """New real bearings only: do not copy ORB descriptors or mask arrays."""
        keys=('class_name','aliases','confidence','color','color_confidence',
              'camera_position','bearing_world','color_evidence','mapped_identity','mapped_aliases',
              'vehicle_type','vehicle_type_status','vehicle_type_confidence','vehicle_type_evidence','observation_hint')
        keys += ('cross_modal_alignment',)
        with self._lock:
            source=self._history if self.keep_history else ([self._snapshot] if self._snapshot else [])
            return [dict(timestamp=p['timestamp'],completed_at=p['completed_at'],
                evidence_kind=p['evidence_kind'],candidates=[
                    {k:deepcopy(c[k]) for k in keys if k in c} for c in p['candidates']])
                for p in source if p['timestamp']>after][-8:]


class VisualReview:
    """Bounded stationary re-observation. An image ray never becomes a flight goal."""
    def __init__(self, provider, request):
        self.provider, self.request = provider, request
        self.events, self.used = [], {}
        self.last_stamp = -float('inf')

    def review(self, explorer):
        from .target_search import matches_clue
        snapshot = self.provider.snapshot()
        if (snapshot is None or not 0 <= explorer.clock()-snapshot['completed_at'] <= explorer.config.perception_timeout
                or snapshot['timestamp'] <= self.last_stamp or len(self.events) >= 6):
            return False
        current = explorer.vehicle.get_position()
        choices = []
        for clue in snapshot['candidates']:
            # Image-only evidence cannot resolve a requested canonical instance ID.
            if self.request.instance_id or self.request.near_instance_id:
                continue
            if not matches_clue(clue, self.request) or clue['confidence'] < self.request.min_confidence:
                continue
            if self.request.color and clue['color_confidence'] < .6:
                continue
            if np.linalg.norm(current-np.asarray(clue['camera_position'])) > .5:
                continue  # Bearing is valid only near its observation origin.
            key = (*np.floor(current[:2]).astype(int), round(clue['bearing_world']/.35))
            if key in self.used:
                continue
            choices.append((clue['confidence'], key, clue))
        if not choices:
            return False
        _, key, clue = max(choices, key=lambda item:item[0])
        self.used[key] = snapshot['timestamp']
        self.last_stamp = snapshot['timestamp']
        end = min(explorer.deadline, explorer.clock()+12.)
        event = dict(timestamp=snapshot['timestamp'], source=clue['source'],
                     bearing_world=clue['bearing_world'], status='started')
        self.events.append(event)
        explorer._hold_for_planning()
        explorer._check_health()
        current = explorer.vehicle.get_position()
        # Use the existing search motion guard, including rotation/body clearance.
        from navigation.route import execution_segment_free
        grid = explorer._grid()
        local_snapshot = explorer.local_map.execution_snapshot
        if local_snapshot is None or not execution_segment_free(local_snapshot, current, current, explorer.config, grid):
            event['status'] = 'rotation_clearance_unavailable'
            return False
        if explorer.clock() >= end:
            event['status'] = 'budget_exhausted'
            return False
        try:
            explorer._align(clue['bearing_world'], deadline=end)
            baseline = explorer.perception.semantic_snapshot()
            stamp = max(snapshot['timestamp'], baseline.timestamp if baseline is not None else snapshot['timestamp'])
            while explorer.clock() < end:
                explorer._check_health()
                frame = explorer.perception.semantic_snapshot()
                if frame is not None and frame.timestamp > stamp:
                    explorer._frame()
                    event['status'] = 'new_semantic_frame'
                    return True
                explorer.vehicle.wait(min(.1,end-explorer.clock()))
            event['status'] = 'observation_timeout'
        except TimeoutError:
            event['status'] = 'turn_timeout'
            if explorer.clock() >= explorer.deadline:
                raise
        finally:
            explorer.vehicle.hover()
        return False
