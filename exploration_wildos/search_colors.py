"""Search-only, target-independent multi-frame vehicle colour evidence."""
from collections import Counter
import math
from .search_color_fusion import COLORS, NEUTRAL, dominant, text_winner, pixel_contradiction


class SearchColors:
    def __init__(self):
        self.frames={}
        self.text_frames={}
        self.stable={}
        self.conflicts={}

    def observe(self, identity, timestamp, scores):
        scores={k:float(v) for k,v in (scores or {}).items() if k in COLORS and math.isfinite(v) and v>0}
        total=sum(scores.values())
        scores={k:v/total for k,v in scores.items()} if total else {}
        history=self.frames.setdefault(identity,[])
        if history and timestamp<=history[-1][0]:
            return
        history.append((timestamp,scores))
        del history[:-8]

    def observe_text(self, identity, timestamp, evidence):
        # Association and timestamp come from the mapper's completed frame.
        # Never allow repeated polling or an old detector result to add votes.
        if not any(t == timestamp for t, _ in self.frames.get(identity, ())):
            return
        history=self.text_frames.setdefault(identity,[])
        if history and timestamp <= history[-1][0]:
            return
        from copy import deepcopy
        history.append((timestamp,deepcopy(evidence)))
        del history[:-8]

    def _pixel_decision(self,identity):
        history=self.frames.get(identity,[])
        totals=Counter()
        votes=Counter()
        for _,scores in history:
            totals.update(scores)
            ranked=sorted(scores.items(),key=lambda item:-item[1])
            if ranked and ranked[0][1]>=.45 and ranked[0][1]-(ranked[1][1] if len(ranked)>1 else 0.)>=.12:
                votes[ranked[0][0]]+=1
        result=dict(color='unknown',confidence=0.,frames=len(history),consistency=0.,
                    dominant_share=0.,runner_up_share=0.,margin=0.,
                    basis='multi_frame_dominance',reason='insufficient_color_evidence')
        if not totals:
            return result
        winner=max(totals,key=totals.get)
        denominator=max(1,len(history))
        share=totals[winner]/denominator
        runner=max((v/denominator for k,v in totals.items() if k!=winner),default=0.)
        consistency=votes[winner]/denominator
        latest=history[-1][1]
        latest_share=latest.get(winner,0.)
        latest_other=max((v for k,v in latest.items() if k!=winner),default=0.)
        result.update(candidate_color=winner,consistency=consistency,
                      dominant_share=share,runner_up_share=runner,margin=share-runner)
        if (len(history)>=3 and consistency>=.8 and share>=.5 and share-runner>=.2
                and latest_share>=.45 and latest_share-latest_other>=.12):
            # Rule confidence measures agreement/margin, not raw pixel fraction
            # or a calibrated model probability. Keep both explicit in records.
            result.update(color=winner,confidence=min(consistency,share+.2,.5+share-runner),reason='consistent_dominant_color')
        elif len(history)>=3:
            result['reason']='conflicting_or_ambiguous_color'
        return result

    def decision(self,identity):
        result=self._pixel_decision(identity)
        history=self.frames.get(identity,[])
        if not history:
            return result
        timestamp,latest=history[-1]
        previous=self.stable.get(identity)
        established=previous['color'] if previous else None
        samples=dict(self.text_frames.get(identity,[]))
        current_text=text_winner(samples.get(timestamp))
        pixel_color=dominant(latest,.65,.25)
        conflict=(established is not None and pixel_contradiction(latest,established,established=True))
        # Independent sources disagreeing clearly are uncertainty, not a reason
        # to copy whichever colour the operator requested.
        if current_text is not None and pixel_contradiction(latest,current_text['color'],
                established=established == current_text['color']):
            conflict=True
        if (current_text is not None and result['color'] != 'unknown'
                and current_text['color'] != result['color']):
            if not pixel_contradiction(latest,current_text['color'],
                                       established=established==current_text['color']):
                result.update(color='unknown',confidence=0.,reason='mixed_pixels_need_text_consensus')
            else:
                conflict=True
        if current_text is not None and established is not None and current_text['color']!=established:
            conflict=True
        if (established is not None and established not in NEUTRAL and current_text is None
                and result['color'] in NEUTRAL):
            # A run of window/shadow views is not evidence of repainting an
            # established vehicle. Hold briefly, then leave colour uncertain.
            result.update(color='unknown',confidence=0.,reason='neutral_view_of_known_colored_vehicle')
        result.update(pixel_color=pixel_color, sam3_frames=len(samples),
                      pixel_distribution=dict(latest),sam3_latest=current_text,
                      sam3_latest_evidence=samples.get(timestamp),retained=False)
        if conflict:
            self.stable.pop(identity,None)
            self.conflicts[identity]=timestamp
            result.update(color='unknown',confidence=0.,basis='semantic_pixel_temporal_fusion',
                          reason='explicit_color_conflict')
            return result
        veto=self.conflicts.get(identity,-math.inf)
        if (result['color']!='unknown' and veto!=-math.inf
                and sum(stamp>veto and dominant(scores)==result['color'] for stamp,scores in history)<3):
            result.update(color='unknown',confidence=0.,reason='awaiting_color_reconfirmation')
        if result['color']!='unknown':
            self.stable[identity]=dict(color=result['color'],confidence=result['confidence'],timestamp=timestamp)
            return result
        qualified=[]
        queried_frames=0
        for stamp,pixels in history:
            if stamp not in samples or stamp<=veto:
                continue
            queried_frames+=1
            text=text_winner(samples[stamp])
            if text is None:
                continue
            color=text['color']
            if pixel_contradiction(pixels,color,established=established == color):
                continue
            if pixels.get(color,0.) < .08 and color != established:
                continue
            qualified.append((stamp,text))
        votes=Counter(text['color'] for _,text in qualified)
        if votes:
            winner=max(votes,key=votes.get)
            support=[(stamp,text) for stamp,text in qualified if text['color']==winner]
            consistency=len(support)/max(1,queried_frames)
            # Three independent contrastive observations, with no current
            # chromatic contradiction, can rescue weak/mixed paint fractions.
            if (len(support)>=3 and consistency>=.75
                    and not pixel_contradiction(latest,winner,established=established == winner)):
                last_support=support[-1][0]
                gap=sum(stamp>last_support for stamp,_ in history)
                if gap<=2 and timestamp-last_support<=12.:
                    confidence=min(.95,consistency,sum(t['confidence'] for _,t in support)/len(support))
                    result.update(color=winner,confidence=confidence,basis='semantic_pixel_temporal_fusion',
                        reason='sam3_contrastive_multi_frame',sam3_support_frames=len(support),
                        sam3_consistency=consistency,retained=gap>0)
                    self.stable[identity]=dict(color=winner,confidence=confidence,timestamp=last_support)
                    return result
        previous=self.stable.get(identity)
        if previous is not None:
            gap=sum(stamp>previous['timestamp'] for stamp,_ in history)
            if gap<=2 and timestamp-previous['timestamp']<=12.:
                result.update(color=previous['color'],confidence=max(.6,previous['confidence']-.1*gap),
                    basis='semantic_pixel_temporal_fusion',reason='brief_ambiguous_color_hold',retained=True)
        return result

    def attach(self,mapper):
        update=mapper.update
        def capture(*args,**kwargs):
            result=update(*args,**kwargs)
            batch=mapper.last_observation_batch
            if batch is not None:
                names,_,observations,stamp,identities=batch
                for name,observation,identity in zip(names,observations,identities):
                    if name in {'car','truck','bus','van'} and identity is not None and observation is not None:
                        self.observe(mapper._vehicles.canonical_id(identity),stamp,observation.color_scores)
                for old in list(self.frames):
                    canonical=mapper._vehicles.canonical_id(old)
                    if old!=canonical:
                        merged=self.frames.pop(old)+self.frames.get(canonical,[])
                        self.frames[canonical]=sorted(dict(merged).items())[-8:]
                        texts=self.text_frames.pop(old,[])+self.text_frames.get(canonical,[])
                        self.text_frames[canonical]=sorted(dict(texts).items())[-8:]
                        previous=self.stable.pop(old,None)
                        veto=self.conflicts.pop(old,-math.inf)
                        if veto!=-math.inf:
                            self.conflicts[canonical]=max(veto,self.conflicts.get(canonical,-math.inf))
                        present=self.stable.get(canonical)
                        if previous is not None and present is not None and previous['color']!=present['color']:
                            self.stable.pop(canonical,None)
                        elif previous is not None and (present is None or previous['timestamp']>present['timestamp']):
                            self.stable[canonical]=previous
            return result
        mapper.update=capture
        mapper.search_colors=self
        def color(instance_id):
            decision=self.decision(mapper._vehicles.canonical_id(instance_id))
            return decision['color'],decision['confidence']
        mapper.vehicle_color=color
        records=mapper.semantic_map_records
        def annotated(*args,**kwargs):
            result=records(*args,**kwargs)
            for record in result:
                key=record['runtime_instance_id']
                if key.startswith('vehicle_'):
                    decision=self.decision(mapper._vehicles.canonical_id(int(key.split('_')[-1])))
                    record.update(color=decision['color'],color_confidence=decision['confidence'],color_evidence=decision)
            return result
        mapper.semantic_map_records=annotated
