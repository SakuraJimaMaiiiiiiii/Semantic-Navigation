"""Bounded, auditable observation bonuses; never creates routes or candidates."""
import math
import numpy as np


class ObservationScorer:
    def __init__(self, weight=.5, ttl=30., cooldown=30.):
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('target bonus must be finite and in [0, 1]')
        self.weight, self.ttl, self.cooldown = weight, ttl, cooldown
        self.clues, self.rejected = {}, {}
        self.bearings = {}
        self.last_bearing_frame = -float('inf')
        self.bearing_cooldown_until = -float('inf')
        self.appearances={}
        self.last_appearance_frame=-float('inf')
        self.language_hints = []
        self.language_query_key = None

    def observe_appearance(self,snapshot,request,now,max_age=5.,*,ignored=()):
        """A positive ORB match adds a short-lived, bounded directional hint."""
        if snapshot is not None and snapshot.get('evidence_kind','detection')!='detection':
            return False
        self.appearances={key:clue for key,clue in self.appearances.items()
                          if not set(clue['appearance'].get('aliases',())).intersection(ignored)}
        if (snapshot is None or snapshot['timestamp']<=self.last_appearance_frame
                or not 0<=now-snapshot['completed_at']<=min(max_age,12.,self.ttl)):
            return False
        self.last_appearance_frame=snapshot['timestamp']
        if now<self.bearing_cooldown_until:
            return False
        from dataclasses import replace
        from .target_search import matches_clue
        from .search_vehicle_types import target_key
        query=list(target_key(request))
        deposits={}
        ttl=min(12.,self.ttl)
        for clue in snapshot['candidates']:
            appearance=clue.get('appearance') or {}
            aliases=set(appearance.get('aliases',()))
            identity=appearance.get('target_id')
            if (not appearance.get('passed') or appearance.get('source')!='orb_appearance_bearing'
                    or appearance.get('timestamp')!=snapshot['timestamp'] or appearance.get('query')!=query
                    or not identity or identity not in aliases or aliases.intersection(ignored)
                    or any(now<until or snapshot['timestamp']<=stamp
                           for alias,(until,stamp) in self.rejected.items() if alias in aliases)):
                continue
            if not matches_clue(clue,replace(request,instance_id=None,near_instance_id=None)):
                continue
            if (clue['confidence']<request.min_confidence
                    or request.color and clue.get('color_confidence',0.)<.6):
                continue
            origin=np.asarray(clue['camera_position'],float)
            yaw=float(clue['bearing_world'])
            quality=float(appearance.get('quality',0.))
            score=float(appearance.get('score',0.))
            references=appearance.get('reference_timestamps',())
            if (origin.shape!=(3,) or not np.isfinite(origin).all() or not math.isfinite(yaw)
                    or not math.isfinite(quality) or not 0<quality<=1
                    or not math.isfinite(score) or score<.08 or appearance.get('inliers',0)<10
                    or not references or any(not math.isfinite(t) or t>=snapshot['timestamp'] for t in references)):
                continue
            key=(identity,*np.floor(origin[:2]).astype(int),round(yaw/math.radians(15.)))
            deposit=dict(origin=origin.tolist(),bearing_world=yaw,quality=quality,target_id=identity,
                timestamp=snapshot['timestamp'],expires_at=snapshot['completed_at']+ttl,ttl=ttl,
                source='orb_appearance_bearing',appearance=appearance)
            if key not in deposits or quality>deposits[key]['quality']:
                deposits[key]=deposit
        self.appearances={k:v for k,v in self.appearances.items() if now<v['expires_at']}
        self.appearances.update(deposits)
        self.appearances=dict(sorted(self.appearances.items(),key=lambda item:item[1]['expires_at'])[-32:])
        return bool(deposits)

    def observe_bearings(self, snapshot, request, now, max_age=5.):
        if snapshot is not None and snapshot.get('evidence_kind','detection')!='detection':
            return False
        if (snapshot is None or request.instance_id or request.near_instance_id
                or snapshot['timestamp']<=self.last_bearing_frame
                or not 0<=now-snapshot['completed_at']<=min(max_age,self.ttl)):
            return False
        self.last_bearing_frame = snapshot['timestamp']
        if now<self.bearing_cooldown_until:
            return False
        from .target_search import matches_clue
        from .search_vehicle_types import target_key,without_vehicle_type
        from .search_color_fusion import NEUTRAL
        from dataclasses import replace
        deposits={}
        contradicted=set()
        query=list(target_key(request))
        for clue in snapshot['candidates']:
            hint=clue.get('observation_hint') or {}
            style=getattr(request,'vehicle_type',None)
            opposed_type=(style and (clue.get('vehicle_type_evidence',{}).get('latest_winner') not in (None,style)
                          or clue.get('vehicle_type_status')=='confirmed' and clue.get('vehicle_type')!=style))
            opposed_color=(request.color and clue.get('color_confidence',0)>=.65
                           and clue.get('color') not in (None,'unknown',request.color))
            if (hint.get('query')==query and hint.get('purpose')=='safe_observation_only'
                    and request.color not in NEUTRAL and clue.get('color') in NEUTRAL
                    and hint.get('requested_color_share',0.)>=.12):
                opposed_color=False  # Dark windows/white highlights with actual paint support.
            if opposed_type or opposed_color:
                for identity in {clue.get('mapped_identity'),*clue.get('mapped_aliases',[])}:
                    if identity is not None:
                        contradicted.add(identity)
                        self.bearings.pop(('observation',identity),None)
                continue
            strict=matches_clue(clue,request) and (not request.color or clue.get('color_confidence',0)>=.6)
            observation=(not strict and hint.get('purpose')=='safe_observation_only'
                         and matches_clue(clue,replace(without_vehicle_type(request),color=None))
                         and hint.get('query')==query
                         and hint.get('basis')=='real_class_partial_attributes'
                         and .25<=hint.get('strength',0.)<=.6)
            if not (strict or observation) or clue['confidence']<request.min_confidence:continue
            origin=np.asarray(clue['camera_position'],float)
            yaw=float(clue['bearing_world'])
            if origin.shape!=(3,) or not np.isfinite(origin).all() or not math.isfinite(yaw):
                continue
            key=(*np.floor(origin[:2]).astype(int),round(math.atan2(math.sin(yaw),math.cos(yaw))/math.radians(15)))
            if observation:
                key=('observation',clue['mapped_identity']) if clue.get('mapped_identity') else (*key,'observation')
            strength=(hint['strength'] if observation else min(1.,max(0.,float(clue['confidence'])))*(
                clue['color_confidence'] if request.color else 1.))
            if getattr(request,'vehicle_type',None) and not observation:
                strength*=clue['vehicle_type_confidence']
            if key not in deposits or strength>deposits[key]['evidence_strength']:
                evidence=clue.get('color_evidence') or {}
                deposits[key]=dict(origin=origin.tolist(),bearing_world=yaw,evidence_strength=strength,
                    direction_unit_ned=[math.cos(yaw),math.sin(yaw),0.],
                    observation_only=bool(observation),
                    evidence_basis=hint['basis'] if observation else evidence.get('basis','single_frame_pixels'))
        self.bearings={key:value for key,value in self.bearings.items() if now<value['expires_at']}
        for identity in contradicted:deposits.pop(('observation',identity),None)
        for key,clue in deposits.items():
            old=self.bearings.get(key)
            remaining=max(0.,(old['expires_at']-now)/self.ttl)*old['strength'] if old else 0.
            self.bearings[key]=dict(**clue,strength=min(1.,remaining+.5*clue['evidence_strength']),
                supporting_frames=(old.get('supporting_frames',1)+1 if old else 1),
                timestamp=snapshot['timestamp'],expires_at=snapshot['completed_at']+self.ttl,
                source='partial_attributes_observation_bearing' if clue['observation_only'] else 'single_frame_target_color_bearing')
        # Bound observation memory; this is scoring evidence, never object IDs.
        self.bearings=dict(sorted(self.bearings.items(),key=lambda item:item[1]['expires_at'])[-64:])
        return bool(deposits)

    def observe(self, records, timestamp, now):
        for record in records:
            identity = record.get('runtime_instance_id')
            if not identity or record.get('last_seen') != timestamp:
                continue
            aliases = {identity, *record.get('merged_from', [])}
            blocked = [self.rejected[a] for a in aliases if a in self.rejected]
            if any(now < until or timestamp <= stamp for until, stamp in blocked):
                continue
            try:
                point = np.asarray(record['position_world'], float)
                if point.shape != (3,) or not np.isfinite(point).all():
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            previous = self.clues.get(identity)
            if previous is not None and timestamp <= previous['timestamp']:
                continue
            self.clues[identity] = dict(point=point.tolist(), timestamp=timestamp,
                expires_at=now+self.ttl, source='live_semantic_observation', aliases=sorted(aliases))

    def reject(self, record, timestamp, now):
        aliases = {record['runtime_instance_id'], *record.get('merged_from', [])}
        for identity in aliases:
            self.rejected[identity] = (now+self.cooldown, timestamp)
        self.clues = {key: clue for key, clue in self.clues.items()
                      if not aliases.intersection(clue['aliases'])}
        self.bearings.clear()
        self.appearances={key:clue for key,clue in self.appearances.items()
                          if clue['target_id'] not in aliases}
        self.bearing_cooldown_until=now+self.cooldown

    def score(self, base, point, now, *, context=None):
        self.clues = {key: clue for key, clue in self.clues.items() if now < clue['expires_at']}
        contributions = []
        for identity, clue in sorted(self.clues.items()):
            distance = float(np.linalg.norm(np.asarray(point)[:2]-np.asarray(clue['point'])[:2]))
            freshness = min(1., max(0., (clue['expires_at']-now)/self.ttl))
            bonus = self.weight*freshness/(1.+distance)
            contributions.append(dict(target_id=identity, bonus=bonus, distance_m=distance, **clue))
        bonus = max((c['bonus'] for c in contributions), default=0.)
        bearing_contributions=[]
        self.bearings={key:value for key,value in self.bearings.items() if now<value['expires_at']}
        bearings=sorted(self.bearings.values(),key=lambda c:c['strength']*max(0.,c['expires_at']-now),reverse=True)
        if context is not None:
            bearings=bearings[:8]
        for clue in bearings:
            delta=np.asarray(point)[:2]-np.asarray(clue['origin'])[:2]
            distance=float(np.linalg.norm(delta))
            alignment=float(np.dot(delta,[math.cos(clue['bearing_world']),math.sin(clue['bearing_world'])])/distance) if distance>1e-6 else 0.
            directional=min(1.,max(0.,(alignment-.5)/.5))**2  # 60-degree cone around the observed ray
            freshness=max(0.,min(1.,(clue['expires_at']-now)/self.ttl))
            opportunity={}
            support=1.
            factor=directional
            if context is not None:
                from .search_guidance import observation_opportunity
                opportunity=observation_opportunity(point,clue,context)
                support=.7+.3*min(1.,max(0,clue.get('supporting_frames',1)-1)/3.)
                factor=.45*directional+.55*opportunity['target_observation_fraction']
                yaw=opportunity['suggested_view_yaw']
                if yaw is not None:
                    turn=abs(math.atan2(math.sin(yaw-context['yaw']),math.cos(yaw-context['yaw'])))
                    factor*=1.-.2*turn/math.pi
            addition=self.weight*clue['strength']*freshness*factor*support/(1.+distance/20.)
            bearing_contributions.append(dict(**clue,bonus=addition,alignment=alignment,
                multi_frame_support=support,**opportunity))
        directional_bonus=max((c['bonus'] for c in bearing_contributions),default=0.)
        positional_bonus=bonus
        self.appearances={key:clue for key,clue in self.appearances.items() if now<clue['expires_at']}
        appearance_sources=[]
        for clue in self.appearances.values():
            delta=np.asarray(point)[:2]-np.asarray(clue['origin'])[:2]
            distance=float(np.linalg.norm(delta))
            alignment=float(np.dot(delta,[math.cos(clue['bearing_world']),math.sin(clue['bearing_world'])])/distance) if distance>1e-6 else 0.
            directional=min(1.,max(0.,(alignment-.5)/.5))**2
            freshness=max(0.,min(1.,(clue['expires_at']-now)/clue['ttl']))
            support=clue['quality']*freshness*directional/(1.+distance/20.)
            appearance_sources.append(dict(**clue,alignment=alignment,support=support,
                                           bonus=.2*self.weight*support))
        appearance_support=max((item['support'] for item in appearance_sources),default=0.) if self.weight>0 else 0.
        appearance_bonus=.2*self.weight*appearance_support
        bonus=min(self.weight,max(bonus,directional_bonus)+appearance_bonus)
        best_bearing=max(bearing_contributions,key=lambda c:c['bonus'],default={})
        return dict(base_score=base, semantic_bonus=bonus, score=base*(1.+bonus),
                    directional_bonus=directional_bonus,
                    appearance_bonus=appearance_bonus,appearance_support=appearance_support,
                    appearance_sources=appearance_sources,
                    target_observation_gain_m2=best_bearing.get('target_observation_gain_m2',0.),
                    suggested_view_yaw=best_bearing.get('suggested_view_yaw') if directional_bonus>0 else None,
                    scoring_reason=('target_appearance_pheromone' if appearance_bonus>max(directional_bonus,positional_bonus) else
                                    'target_direction_pheromone' if directional_bonus>positional_bonus else
                                    'live_target_clue' if bonus else 'base_frontier_gain'),
                    clue_sources=contributions,bearing_sources=bearing_contributions)
