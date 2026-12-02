"""Query-scoped SAM3 video/flow tracking; predictions never enter mapping/review."""
from collections import deque
from copy import deepcopy
from dataclasses import replace
import queue
import threading
import time

import cv2
import numpy as np

from .search_perception import overlap
from .target_search import matches_clue
from .search_arrival_visual import project_box


def query_key(request):
    from .search_vehicle_types import target_key
    return target_key(request)


class TargetTracking:
    """At most four requested-target candidates, narrowed to the pinned instance.

    The latest-frame worker owns image history and flow. Delayed real detections
    are applied at their capture timestamp then replayed through cached images.
    Neither tracker IDs nor predicted masks are published as semantic evidence.
    """
    def __init__(self, request, source=None, *, clock=time.monotonic, video=None):
        self.clock,self.source=clock,source
        self.lock=threading.RLock()
        self.stop=threading.Event()
        self.thread=None
        self.frames=deque(maxlen=80)
        self.history=deque(maxlen=80)
        self.pending=queue.Queue(maxsize=1)
        self.tracks={}
        self.serial=0
        self.generation=0
        self.error=None
        self.video=video
        self.video_frames=deque(maxlen=80)
        self.reset(request)

    def reset(self, request):
        with self.lock:
            self.request=request
            self.key=query_key(request)
            self.generation+=1
            self.pinned=None
            self.ignored=set()
            self.tracks.clear();self.frames.clear();self.history.clear()
            self.last_query=-float('inf')
            self.last_detection_stamp=-float('inf')
            self.last_image_at=None
            self.video_frames.clear()
            self.video_seed=None
            self.video_last_submit=-float('inf')
            self.video_applied=self.video_rejected=0
            if self.video is not None:self.video.clear()
            while True:
                try:self.pending.get_nowait()
                except queue.Empty:break

    def pin(self, record):
        with self.lock:
            same=self.pinned is not None and self.pinned['runtime_instance_id'] in {
                record['runtime_instance_id'],*record.get('merged_from',[])}
            self.pinned=deepcopy(record)
            ids={record['runtime_instance_id'],*record.get('merged_from',[])}
            projected=project_box(record,self.frames[-1]) if self.frames else None
            unknown=[(overlap(t['box'],projected),k) for k,t in self.tracks.items()
                     if t.get('mapped_identity') is None and projected is not None]
            unknown.sort(reverse=True)
            chosen=(unknown[0][1] if unknown and unknown[0][0]>=.2
                and (len(unknown)==1 or unknown[0][0]-unknown[1][0]>=.1) else None)
            self.tracks={k:t for k,t in self.tracks.items()
                         if ids.intersection({t.get('mapped_identity'),*t.get('mapped_aliases',[])}) or k==chosen
                         or same and t.get('mapped_identity') is None}

    def exclude(self, identities):
        with self.lock:
            self.ignored.update(identities)
            self.pinned=None
            self.tracks={k:t for k,t in self.tracks.items()
                         if not self.ignored.intersection({t.get('mapped_identity'),*t.get('mapped_aliases',[])})}
            self.last_query=-float('inf')
            self.video_seed=None
            if self.video is not None:self.video.clear()

    def should_detect(self, now=None):
        now=self.clock() if now is None else now
        with self.lock:
            active=list(self.tracks.values())
            return bool(self.error or not active or now-self.last_query>=3.
                        or any(t['state']!='TRACKED' or t['quality']<.65 for t in active))

    def queried(self, request=None):
        with self.lock:
            if request is None or query_key(request)==self.key:
                self.last_query=self.clock()

    def submit_detection(self, image, packet, request):
        """Only actual model outputs, never an optical-flow prediction."""
        if packet.get('evidence_kind','detection')!='detection':
            return
        with self.lock:
            if query_key(request)!=self.key:
                return
            # Only bounded in-memory images; no raw frames are written to disk.
            item={k:deepcopy(packet[k]) for k in ('timestamp','camera_intrinsics','camera_pose_world','image_size')
                  if k in packet}
            item['candidates']=[{k:deepcopy(c[k]) for k in
                ('class_name','color','confidence','color_confidence','box','mask_grid','mapped_identity','mapped_aliases',
                 'vehicle_type','vehicle_type_status','vehicle_type_confidence','vehicle_type_evidence') if k in c}
                for c in packet.get('candidates',[])]
            item['gray']=self._gray(image)
            if self.video is not None and self.video.accepting:
                item['video_rgb']=self._video_image(image)
            item['generation']=self.generation
            try:self.pending.get_nowait()
            except queue.Empty:pass
            self.pending.put_nowait(item)

    @staticmethod
    def _gray(image):
        scale=min(1.,640./max(image.shape[:2]))
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray,None,fx=scale,fy=scale) if scale<1. else gray.copy()

    @staticmethod
    def _video_image(image):
        scale=min(1.,640./max(image.shape[:2]))
        return cv2.resize(image,None,fx=scale,fy=scale) if scale<1. else image.copy()

    def _eligible(self, candidate, packet):
        candidate_ids={candidate.get('mapped_identity'),*candidate.get('mapped_aliases',[])}
        category=(self.request.class_name or (self.pinned.get('class_name') if self.pinned else None)
                  or (candidate.get('class_name') if self.request.instance_id in candidate_ids else None)
                  or 'vehicle')
        request=replace(self.request,class_name=category,instance_id=None,near_instance_id=None)
        if (not matches_clue(candidate,request) or candidate.get('confidence',0)<request.min_confidence
                or (request.color and candidate.get('color_confidence',0)<.6)
                or self.ignored.intersection(candidate_ids)):
            return False
        if self.ignored and candidate.get('mapped_identity') is None:
            return False  # An unlocalized box cannot prove it is a different car.
        ids=({self.pinned['runtime_instance_id'],*self.pinned.get('merged_from',[])} if self.pinned
             else {self.request.instance_id} if self.request.instance_id else None)
        if self.request.near_instance_id and self.pinned is None:
            return False
        if ids is not None:
            identity=candidate.get('mapped_identity')
            if identity is not None and not candidate_ids.intersection(ids):return False
            box=project_box(self.pinned,packet) if self.pinned else None
            if self.pinned is None:return bool(candidate_ids.intersection(ids))
            return box is not None and overlap(candidate.get('box',[]),box)>=.2
        return True

    def _seed(self, packet):
        if packet['generation']!=self.generation:
            return
        stamp=packet['timestamp']
        if stamp<=self.last_detection_stamp:return
        later=[f for f in self.frames if f['timestamp']>stamp]
        if later and later[0]['timestamp']-stamp>.35:
            return  # Missing history must never bind an old box to today's image.
        self.last_detection_stamp=stamp
        self.video_seed=None
        nearest=min(self.history,key=lambda item:abs(item[0]-stamp)) if self.history else None
        previous=nearest[1] if nearest is not None and abs(nearest[0]-stamp)<.12 else {}
        candidates=[c for c in packet['candidates'] if c.get('box') is not None and self._eligible(c,packet)]
        # Conflicting overlapping hypotheses must be re-detected, not resolved
        # merely by iteration order. Identical mapped-ID duplicates are coalesced.
        unique=[]
        ambiguous=set()
        for candidate in sorted(candidates,key=lambda c:-c.get('confidence',0.))[:32]:
            duplicate=False
            for index,old in enumerate(unique):
                if overlap(candidate['box'],old['box'])<.35:continue
                if candidate.get('mapped_identity') is not None and candidate.get('mapped_identity')==old.get('mapped_identity'):
                    duplicate=True;break
                ambiguous.add(index);duplicate=True
            if not duplicate:unique.append(candidate)
        candidates=[c for i,c in enumerate(unique) if i not in ambiguous]
        if self.pinned and len(candidates)>1:
            projected=project_box(self.pinned,packet)
            if projected is not None:
                rank=sorted(((overlap(c['box'],projected),i) for i,c in enumerate(candidates)),reverse=True)
                if rank[0][0]-rank[1][0]<.1:candidates=[]
                else:candidates=[candidates[rank[0][1]]]
        used=set()
        seeded=[]
        for candidate in candidates[:4]:
            box=np.asarray(candidate['box'],float)
            if box.shape!=(4,) or not np.isfinite(box).all():continue
            ranked=[]
            for identity,track in self.tracks.items():
                if identity in used:continue
                mapped=candidate.get('mapped_identity')
                aliases={mapped,*candidate.get('mapped_aliases',[])}
                if mapped is not None and track.get('mapped_identity') is not None and not aliases.intersection(
                        {track.get('mapped_identity'),*track.get('mapped_aliases',[])}):continue
                old=previous.get(identity,track['box'])
                score=overlap(box,old)
                if score>=.25:ranked.append((score,identity))
            ranked.sort(reverse=True)
            if len(ranked)>1 and ranked[0][0]-ranked[1][0]<.1:
                for _,identity in ranked:self.tracks[identity]['state']='OCCLUDED'
                continue
            identity=ranked[0][1] if ranked else None
            if identity is None:
                if len(self.tracks)>=4:continue
                self.serial+=1
                identity=f'q{self.generation}:track:{self.serial}'
            mask=np.asarray(candidate.get('mask_grid',[]),np.uint8)
            if mask.shape!=(40,72):continue
            gray=packet['gray']
            support=cv2.resize(mask,gray.shape[::-1],interpolation=cv2.INTER_NEAREST)*255
            width,height=packet['image_size']
            sx,sy=gray.shape[1]/width,gray.shape[0]/height
            roi=np.zeros_like(support)
            x1,y1,x2,y2=(box*np.array([sx,sy,sx,sy])).astype(int)
            roi[max(0,y1):min(gray.shape[0],y2),max(0,x1):min(gray.shape[1],x2)]=255
            support=cv2.bitwise_and(support,roi)
            points=cv2.goodFeaturesToTrack(gray,60,.01,4,mask=support)
            track=dict(id=identity,mapped_identity=candidate.get('mapped_identity'),box=box,
                mapped_aliases=candidate.get('mapped_aliases',[]),
                class_name=candidate['class_name'],color=candidate.get('color'),
                vehicle_type=candidate.get('vehicle_type','unknown'),
                state='TRACKED' if points is not None and len(points)>=6 else 'OCCLUDED',
                quality=1. if points is not None and len(points)>=6 else 0.,points=points,
                gray=gray,timestamp=stamp,real_timestamp=stamp,last_flow=stamp,
                image_size=packet['image_size'],generation=self.generation)
            replayed={stamp:track['box'].copy()}
            for current in later:
                self._advance(track,current)
                replayed[current['timestamp']]=track['box'].copy()
            if self.video is not None:
                # A first detection often arrives after these images. Retain
                # the replayed same-time association for delayed video checks.
                for timestamp,boxes in self.history:
                    if timestamp in replayed:boxes[identity]=replayed[timestamp]
            self.tracks[identity]=track;used.add(identity)
            seeded.append((identity,candidate))
        if len(candidates)==len(seeded)==1 and 'video_rgb' in packet:
            identity,candidate=seeded[0]
            self.video_seed=dict(track_id=identity,image=packet['video_rgb'],
                packet={k:deepcopy(packet[k]) for k in
                    ('timestamp','camera_intrinsics','camera_pose_world','image_size')},
                candidate=deepcopy(candidate))
        # An empty/negative real detection cannot leave a seemingly verified track.
        for identity,track in self.tracks.items():
            if identity not in used and stamp>=track['real_timestamp']:
                track['state']='OCCLUDED';track['quality']=0.

    def _submit_video(self):
        seed=self.video_seed
        if self.video is None or not self.video.accepting or seed is None:
            return
        if self.clock()-self.video_last_submit<2.:
            return
        stamp=seed['packet']['timestamp']
        if (seed['track_id'] not in self.tracks
                or not self._eligible(seed['candidate'],seed['packet'])):
            self.video_seed=None
            return
        later=[f for f in self.video_frames if f['timestamp']>stamp][:2]
        if len(later)<2:
            return
        stamps=[stamp,*[f['timestamp'] for f in later]]
        if max(np.diff(stamps))>.75 or stamps[-1]-stamp>3.:
            self.video_seed=None
            return
        images=[seed['image'],*[f['image'] for f in later]]
        if any(image.shape!=images[0].shape for image in images):
            self.video_seed=None
            return
        width,height=seed['packet']['image_size']
        vh,vw=images[0].shape[:2]
        factor=np.array([vw/width,vh/height,vw/width,vh/height])
        packet=deepcopy(seed['packet'])
        candidate=deepcopy(seed['candidate'])
        candidate['box']=(np.asarray(candidate['box'])*factor).tolist()
        packet.update(evidence_kind='detection',image_size=[vw,vh],candidates=[candidate])
        intrinsic=np.asarray(packet['camera_intrinsics'],float)
        intrinsic[0]*=vw/width;intrinsic[1]*=vh/height
        packet['camera_intrinsics']=intrinsic.tolist()
        job=dict(images=images,timestamps=stamps,packet=packet,request=self.request,
            generation=self.generation,track_id=seed['track_id'],source_size=[width,height],
            source_packet=seed['packet'],seed_candidate=seed['candidate'],
            target_id=self.pinned['runtime_instance_id'] if self.pinned else None,
            target_aliases=list(self.pinned.get('merged_from',[])) if self.pinned else [],
            created_at=time.monotonic())
        if self.video.submit(job):
            self.video_last_submit=self.clock()
            self.video_seed=None

    def _apply_video(self, job, results):
        """Apply mask prediction at its capture time, then replay local flow.

        A newer real detection always wins. Neither class/color nor the real
        evidence timestamp is updated from a propagated video mask.
        """
        track=self.tracks.get(job['track_id'])
        if (job['generation']!=self.generation or query_key(job['request'])!=self.key
                or track is None or track['real_timestamp']!=job['timestamps'][0]
                or self.last_detection_stamp>job['timestamps'][0]
                or not self._eligible(job['seed_candidate'],job['source_packet'])):
            return False
        if not results:
            return False
        result=results[-1]
        if (result.get('evidence_kind')!='prediction' or result.get('backend')!='sam3_official_video'
                or result.get('generation')!=self.generation or result.get('query')!=list(self.key)
                or result.get('timestamp')!=job['timestamps'][-1]
                or result.get('seed_timestamp')!=job['timestamps'][0]
                or result.get('mapped_identity')!=job['seed_candidate'].get('mapped_identity')
                or result.get('state')!='TRACKED'):
            return False
        stamp=result['timestamp']
        frame=next((f for f in self.frames if f['timestamp']==stamp),None)
        if frame is None or self.frames[-1]['timestamp']-job['timestamps'][0]>10.:
            return False
        mask=np.asarray(result.get('mask_grid',[]))
        box=np.asarray(result.get('box',[]),float)
        score=result.get('model_score')
        if (mask.shape!=(40,72) or not np.isin(mask,[0,1]).all() or np.count_nonzero(mask)<2
                or box.shape!=(4,) or not np.isfinite(box).all()
                or not isinstance(score,(int,float)) or not .5<=score<=1.):
            return False
        width,height=job['source_size']
        vw,vh=job['packet']['image_size']
        if not (0<=box[0]<box[2]<=vw and 0<=box[1]<box[3]<=vh):
            return False
        box=box*np.array([width/vw,height/vh,width/vw,height/vh])
        projected=project_box(self.pinned,frame) if self.pinned is not None else None
        if self.pinned is not None and (projected is None or overlap(box,projected)<.2):
            return False
        # Cross-check against the same-time local association, rather than
        # comparing a delayed mask to a box on today's camera image.
        historical=next((boxes.get(track['id']) for ts,boxes in self.history if ts==stamp),None)
        if projected is None and (historical is None or overlap(box,historical)<.15):
            return False
        gray=frame['gray']
        support=cv2.resize(mask.astype(np.uint8),gray.shape[::-1],interpolation=cv2.INTER_NEAREST)*255
        points=cv2.goodFeaturesToTrack(gray,60,.01,4,mask=support)
        updated=dict(track,box=box,gray=gray,points=points,timestamp=stamp,
            last_flow=stamp,state='TRACKED',quality=.75,
            prediction_backend='sam3_official_video',last_video_timestamp=stamp)
        for current in self.frames:
            if current['timestamp']>stamp:self._advance(updated,current)
        self.tracks[track['id']]=updated
        return True

    def _advance(self, track, frame):
        stamp=frame['timestamp']
        if stamp<=track['timestamp']:return
        good=False
        old=track['gray'];new=frame['gray'];points=track['points']
        if (track['state']=='TRACKED' and points is not None and len(points)>=6
                and old.shape==new.shape and stamp-track['timestamp']<=.75):
            moved,status,_=cv2.calcOpticalFlowPyrLK(old,new,points,None,winSize=(21,21),maxLevel=3)
            if moved is not None:
                back,valid,_=cv2.calcOpticalFlowPyrLK(new,old,moved,None,winSize=(21,21),maxLevel=3)
                if back is not None:
                    error=np.linalg.norm(back-points,axis=2).ravel()
                    keep=(status.ravel()>0)&(valid.ravel()>0)&(error<1.5)
                    keep&=np.isfinite(moved.reshape(-1,2)).all(axis=1)
                    if np.count_nonzero(keep)>=6 and np.mean(keep)>=.6:
                        a,b=points.reshape(-1,2)[keep],moved.reshape(-1,2)[keep]
                        transform,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.)
                        residual=(float(np.median(np.linalg.norm(a@transform[:,:2].T+transform[:,2]-b,axis=1)))
                                  if transform is not None else float('inf'))
                        scale=float(np.linalg.norm(transform[0,:2])) if transform is not None else 0.
                        quality=float(np.mean(keep)*max(0.,1.-np.median(error[keep])/1.5))
                        if (residual<=3. and quality>=.65 and .7<=scale<=1.4
                                and inliers is not None and np.mean(inliers)>=.6):
                            width,height=track['image_size']
                            factor=np.array([old.shape[1]/width,old.shape[0]/height])
                            x1,y1,x2,y2=track['box']
                            corners=np.array([[x1,y1],[x2,y1],[x1,y2],[x2,y2]])*factor
                            corners=(corners@transform[:,:2].T+transform[:,2])/factor
                            track['box']=np.r_[corners.min(axis=0),corners.max(axis=0)]
                            track['points']=moved[keep].reshape(-1,1,2)
                            track['quality']=quality;track['last_flow']=stamp;good=True
        projected=project_box(self.pinned,frame) if self.pinned is not None else None
        if good and projected is not None and overlap(track['box'],projected)<.1:
            good=False
        if not good:
            track['state']='OCCLUDED';track['quality']=0.;track['points']=None
            if projected is not None:track['box']=np.array(projected)
        if stamp-track['real_timestamp']>10. or stamp-track['last_flow']>2.:
            track['state']='LOST';track['quality']=0.
        track['gray']=new;track['timestamp']=stamp

    def process_observation(self, observation):
        """One latest synchronized image. Also usable for deterministic replay tests."""
        sensor=observation.sensor_frame
        frame=dict(timestamp=float(sensor.timestamp),gray=self._gray(sensor.rgb),
            camera_intrinsics=np.asarray(sensor.camera_intrinsics).tolist(),
            camera_pose_world=np.asarray(observation.camera_pose_world).tolist(),
            image_size=[sensor.rgb.shape[1],sensor.rgb.shape[0]])
        with self.lock:
            if self.frames and frame['timestamp']<=self.frames[-1]['timestamp']:return
            for track in self.tracks.values():self._advance(track,frame)
            self.frames.append(frame)
            if self.video is not None and self.video.accepting:
                self.video_frames.append(dict(timestamp=frame['timestamp'],image=self._video_image(sensor.rgb)))
            else:
                self.video_frames.clear();self.video_seed=None
            try:self._seed(self.pending.get_nowait())
            except queue.Empty:pass
            if self.video is not None:
                response=self.video.poll()
                if response is not None:
                    try:
                        applied=self._apply_video(*response)
                    except (KeyError,TypeError,ValueError):
                        # An invalid optional RPC payload must not stop local flow.
                        applied=False
                    if applied:self.video_applied+=1
                    else:self.video_rejected+=1
                self._submit_video()
            self.tracks={k:t for k,t in self.tracks.items() if frame['timestamp']-t['real_timestamp']<=15.}
            self.history.append((frame['timestamp'],{k:t['box'].copy() for k,t in self.tracks.items()}))
            self.last_image_at=self.clock()

    def snapshot(self):
        with self.lock:
            return dict(evidence_kind='prediction',generation=self.generation,query=list(self.key),
                latest_image_age_seconds=(self.clock()-self.last_image_at
                                          if self.last_image_at is not None else None),
                target_id=self.pinned.get('runtime_instance_id') if self.pinned else None,
                last_target_query_completed_at=self.last_query if np.isfinite(self.last_query) else None,
                official_video=(dict(self.video.snapshot(),applied_clips=self.video_applied,
                    rejected_clips=self.video_rejected) if self.video is not None else None),
                error=self.error,tracks=[{k:(v.tolist() if isinstance(v,np.ndarray) else v)
                    for k,v in t.items() if k not in {'gray','points'}} for t in self.tracks.values()])

    def start(self):
        if self.source is None:raise ValueError('Tracking needs its own observation subscription')
        if self.thread is not None and self.thread.is_alive():return
        if self.video is not None:self.video.start()
        self.thread=threading.Thread(target=self._run,name='SearchTargetTracking',daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                try:observation=self.source.get_observation(timeout=.2)
                except TimeoutError:continue
                except RuntimeError:break
                started=self.clock()
                self.process_observation(observation)
                self.stop.wait(max(0.,.1-(self.clock()-started)))
        except Exception as error:
            with self.lock:
                self.error=f'{type(error).__name__}: {error}'
        finally:
            with self.lock:
                for t in self.tracks.values():t['state']='LOST';t['quality']=0.

    def close(self):
        self.stop.set()
        try:
            if self.thread is not None:
                self.thread.join(timeout=2.)
                if self.thread.is_alive():raise TimeoutError('Target tracker did not close')
        finally:
            if self.video is not None:self.video.close()
