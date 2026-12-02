"""In-memory ORB appearance evidence tied to existing canonical vehicle IDs."""
from copy import deepcopy
import threading
import cv2
import numpy as np


def extract_features(image, mask):
    mask = np.asarray(mask)
    if mask.shape != image.shape[:2] or np.count_nonzero(mask) < 256:
        return None
    rows,cols = np.nonzero(mask > .5)
    if not len(rows):
        return None
    x,y,w,h = cv2.boundingRect(np.column_stack((cols,rows)).astype(np.int32))
    crop = image[y:y+h,x:x+w]
    support = ((mask[y:y+h,x:x+w]>.5)*255).astype(np.uint8)
    scale = min(1.,640./max(w,h))
    if scale < 1.:
        crop = cv2.resize(crop,None,fx=scale,fy=scale)
        support = cv2.resize(support,(crop.shape[1],crop.shape[0]),interpolation=cv2.INTER_NEAREST)
    support = cv2.erode(support,np.ones((5,5),np.uint8))
    points,descriptors = cv2.ORB_create(nfeatures=600,edgeThreshold=8,fastThreshold=12).detectAndCompute(
        cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),support)
    if descriptors is None or len(points)<12:
        return None
    return dict(points=np.asarray([p.pt for p in points],np.float32),descriptors=descriptors)


def compare_features(reference, current):
    if reference is None or current is None:
        return dict(passed=False,score=0.,inliers=0,reason='insufficient_image_features')
    a,b=reference['descriptors'],current['descriptors']
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    forward={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(a,b,k=2)
             if len(pair)==2 for m,n in [pair] if m.distance < .7*n.distance}
    backward={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(b,a,k=2)
              if len(pair)==2 for m,n in [pair] if m.distance < .7*n.distance}
    pairs=[(i,j) for i,j in forward.items() if backward.get(j)==i]
    if len(pairs)<10:
        return dict(passed=False,score=0.,inliers=0,reason='image_features_mismatch')
    src=np.asarray([reference['points'][i] for i,j in pairs])
    dst=np.asarray([current['points'][j] for i,j in pairs])
    transform,mask=cv2.findHomography(src,dst,cv2.RANSAC,3.)
    inliers=int(np.count_nonzero(mask)) if transform is not None and mask is not None else 0
    score=inliers/max(1,min(len(a),len(b)))
    passed=inliers>=10 and inliers/len(pairs)>=.5 and score>=.08
    # Repeated features concentrated on a tiny patch cannot identify a whole object.
    if passed:
        accepted=mask.ravel().astype(bool)
        for points,all_points in ((src[accepted],reference['points']),(dst[accepted],current['points'])):
            full=max(1.,float(np.prod(np.ptp(all_points,axis=0))))
            if float(np.prod(np.ptp(points,axis=0)))/full<.05:
                passed=False
    return dict(passed=passed,score=float(score),inliers=inliers,
                reason='image_features_matched' if passed else 'image_geometry_mismatch')


class ImageIdentityStore:
    def __init__(self):
        self.lock=threading.Lock()
        self.samples={}
        self._guidance_index=0

    def capture(self,image,detections,masks,mapper,timestamp):
        batch=mapper.last_observation_batch
        if batch is None or masks is None or batch[3]!=timestamp:
            return
        records=mapper.navigation_records()
        aliases={old:r['runtime_instance_id'] for r in records
                 for old in (r['runtime_instance_id'],*r.get('merged_from',[]))}
        samples=[]
        for detection,mask,identity in zip(detections,masks,batch[4]):
            if identity is None or detection.class_name not in {'car','truck','bus','van'}:
                continue
            key=aliases.get(f'vehicle_{identity:02d}')
            if key is not None:
                if np.asarray(mask).shape==image.shape[:2]:
                    x1,y1,x2,y2=map(int,detection.box)
                    h,w=image.shape[:2]
                    x1,x2=np.clip([x1,x2],0,w);y1,y2=np.clip([y1,y2],0,h)
                    bounded=np.zeros(image.shape[:2],dtype=bool)
                    bounded[y1:y2,x1:x2]=np.asarray(mask)[y1:y2,x1:x2]>.5
                    mask=bounded
                samples.append((key,extract_features(image,mask)))
        with self.lock:
            for key,features in samples:
                gallery=self.samples.setdefault(key,[])
                if not gallery or timestamp>gallery[-1]['timestamp']:
                    gallery.append(dict(timestamp=timestamp,features=features))
                    del gallery[:-8]
            # IDs removed by canonical merges never create another identity store namespace.
            for old in list(self.samples):
                canonical=aliases.get(old)
                if canonical and canonical!=old:
                    self.samples.setdefault(canonical,[]).extend(self.samples.pop(old))
                    self.samples[canonical]=sorted(self.samples[canonical],key=lambda x:x['timestamp'])[-8:]
                elif old not in aliases:
                    del self.samples[old]
        return records

    def guidance(self, records, request, timestamp, current):
        """One bounded positive-only appearance hint; no identity reassignment."""
        from .target_search import localized_records
        from .search_vehicle_types import select_targets, target_key
        targets=[r for r in select_targets(localized_records(records),request,current,timestamp)
                 if r['class_name'] in {'car','truck','bus','van'} and r['last_seen']==timestamp]
        if not targets:
            return {}
        targets=targets[:4]
        target=targets[self._guidance_index%len(targets)]
        self._guidance_index+=1
        identities={target['runtime_instance_id'],*target.get('merged_from',[])}
        with self.lock:
            reference=sorted((s for key in identities for s in self.samples.get(key,[])
                              if s['timestamp']<timestamp and s['features'] is not None),
                             key=lambda s:s['timestamp'])
            fresh=[s for key in identities for s in self.samples.get(key,[])
                   if s['timestamp']==timestamp and s['features'] is not None]
            rivals=[next((s for s in reversed(gallery) if s['features'] is not None),None)
                    for key,gallery in self.samples.items() if key not in identities]
            rivals=[s for s in rivals if s is not None]
            # Fail closed on crowded scenes rather than omit competing IDs.
            if not reference or not fresh or len(rivals)>16:
                return {}
            reference=deepcopy([reference[0],reference[-1]] if len(reference)>1 else reference)
            observation=deepcopy(fresh[-1])
            rivals=deepcopy(rivals)
        results=[compare_features(saved['features'],observation['features']) for saved in reference]
        best=max(results,key=lambda r:(r['passed'],r['score']))
        if not best['passed']:
            return {}
        competitor=max((compare_features(s['features'],observation['features'])['score']
                        for s in rivals),default=0.)
        if best['score']-competitor<.05:
            return {}
        support=min(1.,best['score']/.25)*min(1.,best['inliers']/30.)
        return {target['runtime_instance_id']:dict(passed=True,source='orb_appearance_bearing',
            target_id=target['runtime_instance_id'],aliases=sorted(identities),
            quality=float(support),score=best['score'],inliers=best['inliers'],competitor_score=competitor,
            reference_timestamps=[s['timestamp'] for s in reference],timestamp=timestamp,
            query=list(target_key(request)))}

    def reference(self,record,timestamp):
        identities={record['runtime_instance_id'],*record.get('merged_from',[])}
        with self.lock:
            return deepcopy([sample for key in identities for sample in self.samples.get(key,[])
                             if sample['timestamp']<=timestamp and sample['features'] is not None])

    def frame_features(self, identity, timestamp):
        with self.lock:
            return deepcopy(next((s['features'] for s in self.samples.get(identity, [])
                                  if s['timestamp']==timestamp), None))

    def competitor_references(self, identities, limit=16):
        """Latest other-ID appearances; crowded scenes fail closed."""
        with self.lock:
            rivals=[next((s['features'] for s in reversed(gallery) if s['features'] is not None),None)
                    for key,gallery in self.samples.items() if key not in identities]
            rivals=[r for r in rivals if r is not None]
            return None if len(rivals)>limit else deepcopy(rivals)

    def match(self,record,timestamp,reference):
        identities={record['runtime_instance_id'],*record.get('merged_from',[])}
        with self.lock:
            current=[s for key in identities for s in self.samples.get(key,[]) if s['timestamp']==timestamp]
            rivals=[s for key,gallery in self.samples.items() if key not in identities
                    for s in gallery if s['features'] is not None]
            current=deepcopy(current)
            rivals=deepcopy(rivals)
        diagnostic=dict(reference_frames=len(reference),observation_frames=len(current),
            reference_feature_counts=[len(s['features']['descriptors']) if s['features'] is not None else 0 for s in reference],
            observation_feature_counts=[len(s['features']['descriptors']) if s['features'] is not None else 0 for s in current],
            independent_comparisons=0)
        best=None
        reason=('image_reference_missing' if not reference else
                'image_observation_missing' if not current else 'no_independent_image_frame')
        for sample in current:
            sample_best=None
            for saved in reference:
                if sample['timestamp']<=saved['timestamp']:
                    continue
                diagnostic['independent_comparisons']+=1
                result=compare_features(saved['features'],sample['features'])
                if sample_best is None or (result['passed'],result['score'])>(sample_best['passed'],sample_best['score']):
                    sample_best=result
            if sample_best is None:
                continue
            if sample_best['passed']:
                competitor=max((compare_features(s['features'],sample['features'])['score']
                                for s in rivals),default=0.)
                sample_best['competitor_score']=competitor
                if sample_best['score']-competitor<.05:
                    sample_best=dict(sample_best,passed=False,reason='ambiguous_vehicle_appearance')
            if best is None or (sample_best['passed'],sample_best['score'])>(best['passed'],best['score']):
                best=sample_best
        return dict(best or dict(passed=False,score=0.,inliers=0,reason=reason),**diagnostic)
