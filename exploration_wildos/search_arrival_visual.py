"""Passive image review of a pinned mapped target; never owns flight motion."""
from collections import deque
from copy import deepcopy
from itertools import product
import math

import numpy as np

from .search_image_identity import compare_features
from .search_perception import overlap
from .target_search import matches_clue


def raw_frame_revision(source):
    from .vehicle_motion import VehiclePlanningMap
    if isinstance(source,VehiclePlanningMap):
        source=source.source
    return getattr(source,'revision',None)


def project_box(record, packet):
    """World AABB to the image's optical camera, with conservative near-plane rejection."""
    try:
        low,high=np.asarray(record['bbox_3d']['min']),np.asarray(record['bbox_3d']['max'])
        pose=np.asarray(packet['camera_pose_world'],float)
        k=np.asarray(packet['camera_intrinsics'],float)
        width,height=packet['image_size']
        if (pose.shape!=(4,4) or k.shape!=(3,3) or low.shape!=(3,) or high.shape!=(3,)
                or not np.isfinite(pose).all() or not np.isfinite(k).all()
                or not np.isfinite([low,high]).all() or not (high>low).all()
                or min(width,height,k[0,0],k[1,1])<=0
                or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=.01)):
            return None
        corners=np.array(list(product(*zip(low,high))))
        camera=(corners-pose[:3,3])@pose[:3,:3]
        if np.min(camera[:,2])<=.05:
            return None
        pixels=camera@k.T
        pixels=pixels[:,:2]/pixels[:,2:3]
        box=[max(0.,pixels[:,0].min()),max(0.,pixels[:,1].min()),
             min(float(width),pixels[:,0].max()),min(float(height),pixels[:,1].max())]
        return box if box[2]-box[0]>=4 and box[3]-box[1]>=4 else None
    except (KeyError,TypeError,ValueError):
        return None


def mask_fraction(candidate, box, size):
    mask=np.asarray(candidate.get('mask_grid',[]),bool)
    if mask.shape!=(40,72) or np.count_nonzero(mask)<2:
        return 0.
    width,height=size
    y,x=np.nonzero(mask)
    x=(x+.5)*width/72.;y=(y+.5)*height/40.
    return float(np.mean((x>=box[0])&(x<=box[2])&(y>=box[1])&(y<=box[3])))


class ArrivalVisualReview:
    """Three independent image reviews and a separate rooted ORB identity result.

    Geometry/color-qualified references are kept at several distances. References
    without an ORB link to the initial mapped seed can support local appearance,
    but cannot silently establish a far-to-near identity chain.
    """
    def __init__(self, provider, request, record, *, identity_store=None, required=3,
                 arrival_tolerance=.3, max_age=12.):
        self.provider,self.request=provider,request
        self.record=deepcopy(record)
        self.identities={record['runtime_instance_id'],*record.get('merged_from',[])}
        self.origin=np.asarray(record['position_world'],float)
        self.identity_store=identity_store
        self.required=max(3,int(required))
        self.arrival_tolerance=arrival_tolerance
        self.max_age=max_age
        self.last_stamp=-math.inf
        self.selected_stamp=float(record['last_seen'])
        self.arrival_stamp=None
        self.goal=None
        self.gallery=[]
        self.trace=deque(maxlen=64)
        self.periods=deque(maxlen=8)
        self.last_completed=None
        self.last_chain=None
        self.review_frames=deque(maxlen=self.required)
        self.review_window=deque(maxlen=self.required+2)
        self.identity_frames=deque(maxlen=self.required)
        self.visual_confirmed=self.identity_confirmed=False
        self.latest_reason='awaiting_approach_images'
        self.identity_reason='image_reference_missing'
        self.epoch=None

    def arrive(self, goal, image_cutoff):
        self.goal=np.asarray(goal,float).copy()
        self.arrival_stamp=float(image_cutoff)
        self.review_frames.clear();self.identity_frames.clear()
        self.review_window.clear()
        self.visual_confirmed=self.identity_confirmed=False
        self.latest_reason='awaiting_fresh_arrival_images'

    def _select(self, packet, records):
        box=project_box(self.record,packet)
        if box is None:
            return None,'target_projection_unavailable',None
        if len(records)>64:
            return None,'crowded_map_ambiguous',box
        if len(packet.get('candidates',[]))>32:
            return None,'crowded_image_candidates',box
        rivals=[project_box(r,packet) for r in records
                if not self.identities.intersection({r.get('runtime_instance_id'),*r.get('merged_from',[])})
                and r.get('class_name') in {'car','truck','bus','van'}]
        choices=[]
        conflict=None
        for candidate in [*packet.get('candidates',[]),*packet.get('conflicts',[])[:32]]:
            expected={self.record.get('class_name'),*self.record.get('aliases',[])}
            if expected.intersection({'car','truck','bus','van'}):
                expected.add('vehicle')
            if 'vehicle'==self.record.get('class_name'):
                expected.update({'car','truck','bus','van'})
            if candidate.get('class_name') not in expected:
                continue
            # The pinned ID is established by projection/association below.
            # Inspect wrong-color observations too, so conflicts reset a window.
            from dataclasses import replace
            from .search_vehicle_types import without_vehicle_type, matches_vehicle_type
            if not matches_clue(candidate,replace(without_vehicle_type(self.request),class_name=self.request.class_name or self.record['class_name'],
                                                  instance_id=None,near_instance_id=None,color=None)):
                continue
            if candidate.get('confidence',0.)<self.request.min_confidence:continue
            identity=candidate.get('mapped_identity')
            if identity is not None and identity not in self.identities:
                if candidate.get('box') is not None and overlap(candidate['box'],box)>=.2:
                    conflict='target_identity_conflict'
                continue
            detected=candidate.get('box')
            if detected is None:
                continue
            score=overlap(detected,box)
            from .search_alignment import alignment_conflict
            if alignment_conflict(candidate, self.request, packet['timestamp']):
                if score >= .2:conflict='sam3_clip_alignment_conflict'
                continue
            if getattr(self.request,'vehicle_type',None):
                type_evidence=candidate.get('vehicle_type_evidence',{})
                if (type_evidence.get('last_seen')==packet['timestamp'] and
                        type_evidence.get('latest_winner') not in (None,self.request.vehicle_type)):
                    if score>=.2:conflict='target_vehicle_type_conflict'
                    continue
                if (candidate.get('vehicle_type_status')=='confirmed'
                        and candidate.get('vehicle_type')!=self.request.vehicle_type):
                    if score>=.2:conflict='target_vehicle_type_conflict'
                    continue
                if (not matches_vehicle_type(candidate,self.request) or
                        candidate.get('vehicle_type_evidence',{}).get('last_seen')!=packet['timestamp']):
                    continue
            if self.request.color and candidate.get('color_confidence',0.)>=.6 and candidate.get('color')!=self.request.color:
                if score>=.2:conflict='target_color_conflict'
                continue
            if self.request.color and candidate.get('color_confidence',0.)<.6:continue
            if candidate.get('review_conflict_only'):continue
            if score<.15 or mask_fraction(candidate,box,packet['image_size'])<.6:
                continue
            competitor=max((overlap(detected,r) for r in rivals if r is not None),default=0.)
            if competitor>=score-.10:
                conflict='ambiguous_target_projection'
                continue
            choices.append((score,candidate))
        choices.sort(key=lambda c:-c[0])
        if conflict is not None:
            return None,conflict,box
        if not choices:
            return None,conflict or 'no_unique_color_mask_projection_match',box
        if len(choices)>1 and choices[0][0]-choices[1][0]<.10:
            return None,'ambiguous_image_candidates',box
        return choices[0][1],'image_projection_and_color_matched',box

    def _appearance(self, candidate, packet, distance):
        features=candidate.get('features')
        previous=[s for s in self.gallery if s['timestamp']<packet['timestamp']]
        # One reference from each distance band, never the current frame itself.
        refs=[]
        for band in ('far','middle','near'):
            group=[s for s in previous if s['distance_band']==band]
            if group:
                refs.append(min(group,key=lambda s:(not s['rooted'],abs(s['distance_m']-distance))))
        outcomes=[(compare_features(s['features'],features),s) for s in refs]
        passed=[(r,s) for r,s in outcomes if r['passed']]
        competitor=0.
        rivals=(self.identity_store.competitor_references(self.identities)
                if self.identity_store is not None else [])
        if rivals is None:
            return False,False,'crowded_appearance_gallery'
        if passed:
            competitor=max((compare_features(r,features)['score'] for r in rivals),default=0.)
        passed=[(r,s) for r,s in passed if r['score']-competitor>=.05]
        local=bool(passed)
        rooted=any(s['rooted'] for r,s in passed)
        reason=('rooted_orb_chain_matched' if rooted else 'local_appearance_only' if local
                else 'image_reference_missing' if not refs else 'appearance_not_confirmed')
        return local,rooted,reason

    def poll(self, now, *, records=(), current=None, stopped=False, epoch=None):
        if self.epoch is None:
            self.epoch=epoch
        if epoch!=self.epoch:
            changed=self.latest_reason!='map_frame_changed'
            self.latest_reason='map_frame_changed'
            self.review_frames.clear();self.identity_frames.clear()
            self.review_window.clear()
            self.visual_confirmed=self.identity_confirmed=False
            return changed
        packets=self.provider.review_snapshots(self.last_stamp,self.selected_stamp)
        if not packets:
            return False
        # Bound per-tick work so the owner can poll commands between frames.
        packet=min(packets,key=lambda p:p['timestamp'])
        self.last_stamp=packet['timestamp']
        if packet.get('evidence_kind','detection')!='detection':
            return False
        age=now-packet['completed_at']
        if not 0<=age<=max(self.max_age,3*self.period):
            self.review_frames.clear();self.identity_frames.clear();self.review_window.clear()
            self.latest_reason='stale_image'
            return True
        if self.last_completed is not None:
            interval=packet['completed_at']-self.last_completed
            if .1<interval<60.:
                self.periods.append(interval)
        self.last_completed=packet['completed_at']
        # Keep the spatial anchor bounded as the same instance gains surfaces.
        for record in records:
            ids={record.get('runtime_instance_id'),*record.get('merged_from',[])}
            if self.identities.intersection(ids):
                try:
                    shift=np.linalg.norm(np.asarray(record['position_world'])-self.origin)
                    if shift<=1. and project_box(record,packet) is not None:
                        self.record=deepcopy(record);self.identities.update(ids)
                except (KeyError,ValueError,TypeError):
                    pass
        candidate,reason,box=self._select(packet,records)
        arrived=self.arrival_stamp is not None and packet['timestamp']>self.arrival_stamp
        position_ok=(self.goal is not None and current is not None and stopped
                     and np.linalg.norm(np.asarray(current)-self.goal)<=self.arrival_tolerance)
        rooted=local=False
        if candidate is not None:
            pose=np.asarray(packet['camera_pose_world'],float)
            distance=float(np.linalg.norm(pose[:3,3]-np.asarray(self.record['position_world'])))
            local,rooted,self.identity_reason=self._appearance(candidate,packet,distance)
            previous=self.last_chain
            continuous=(previous is not None
                and 0<packet['timestamp']-previous['timestamp']<=max(12.,3*self.period)
                and np.linalg.norm(pose[:3,3]-previous['position'])<=2.5
                and np.trace(pose[:3,:3].T@previous['rotation'])>=2.)  # <=60 degrees
            mapped=candidate.get('mapped_identity') in self.identities
            if candidate.get('features') is not None and (mapped or continuous):
                seed=not self.gallery and mapped
                band='near' if distance<3.5 else 'middle' if distance<8. else 'far'
                sample=dict(timestamp=packet['timestamp'],distance_m=distance,distance_band=band,
                    rooted=bool(seed or rooted),features=deepcopy(candidate['features']),
                    mapped_identity=candidate.get('mapped_identity'),continuous=bool(continuous))
                self.gallery.append(sample)
                # Retain an original rooted seed and the newest views in each band.
                keep=[]
                for value in ('far','middle','near'):
                    group=[s for s in self.gallery if s['distance_band']==value]
                    seed=next((s for s in group if s['rooted']),None)
                    keep.extend(([seed] if seed else [])+[s for s in group if s is not seed][-3:])
                self.gallery=sorted(keep,key=lambda s:s['timestamp'])
            self.last_chain=dict(timestamp=packet['timestamp'],position=pose[:3,3].copy(),rotation=pose[:3,:3].copy())
        else:
            self.last_chain=None
        if arrived:
            conflict=(not position_ok or reason in {'target_identity_conflict','target_color_conflict','target_vehicle_type_conflict',
                'sam3_clip_alignment_conflict',
                'ambiguous_target_projection','ambiguous_image_candidates','crowded_map_ambiguous',
                'crowded_image_candidates','target_projection_unavailable'})
            if conflict:
                self.review_frames.clear();self.identity_frames.clear();self.review_window.clear()
                self.visual_confirmed=self.identity_confirmed=False
            else:
                if self.review_window and packet['timestamp']-self.review_window[0][0]>max(15.,5*self.period):
                    self.review_window.clear();self.identity_frames.clear()
                self.review_window.append((packet['timestamp'],candidate is not None))
                self.review_frames.clear()
                self.review_frames.extend(t for t,passed in self.review_window if passed)
                if rooted:
                    self.identity_frames.append(packet['timestamp'])
                else:
                    self.identity_frames.clear()
                self.visual_confirmed|=len(self.review_frames)>=self.required
                self.identity_confirmed|=len(self.identity_frames)>=self.required
            self.latest_reason=('target_visual_review_passed' if self.visual_confirmed
                                else 'arrival_pose_not_stable' if not position_ok else reason)
        else:
            self.latest_reason=reason
        self.trace.append(dict(timestamp=packet['timestamp'],phase='arrival' if arrived else 'approach',
            reason=self.latest_reason,projected_box=box,image_match=candidate is not None,
            mapped_identity=candidate.get('mapped_identity') if candidate else None,
            image_box=candidate.get('box') if candidate else None,
            color=candidate.get('color') if candidate else None,
            color_confidence=float(candidate.get('color_confidence',0.)) if candidate else None,
            projection_iou=float(overlap(candidate['box'],box)) if candidate else None,
            mask_support_fraction=mask_fraction(candidate,box,packet['image_size']) if candidate else None,
            local_appearance=local,rooted_identity_match=rooted,identity_reason=self.identity_reason))
        return True

    @property
    def period(self):
        return float(np.median(self.periods)) if self.periods else 3.

    def report(self):
        return dict(visual_confirmed=self.visual_confirmed,identity_confirmed=self.identity_confirmed,
            visual_review_basis='class_color_mask_and_unique_projected_position',
            identity_basis='independent_orb_matches_linked_to_mapped_seed',
            required_frames=self.required,accepted_frames=len(self.review_frames),
            review_window_frames=len(self.review_window),review_window_capacity=self.review_window.maxlen,
            review_policy='three_real_detections_in_five_frames_conflicts_reset',
            identity_frames=len(self.identity_frames),reason=self.latest_reason,
            identity_reason=self.identity_reason,expected_frame_period_seconds=self.period,
            arrival_image_cutoff=self.arrival_stamp,
            reference_gallery=[{k:v for k,v in s.items() if k!='features'} for s in self.gallery],
            observations=list(self.trace))
