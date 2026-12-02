"""Observed-map evidence for target-facing frontier observation opportunities."""
import math
import numpy as np


def reliable_bearing(clue, now, ttl):
    """Same real-observation gate for direction ranking and in-motion notice."""
    freshness=max(0.,min(1.,(clue['expires_at']-now)/ttl))
    if clue.get('observation_only'):
        return (clue.get('supporting_frames',1)>=2 and clue.get('evidence_strength',0)>=.25
                and freshness>=2./3. and clue['strength']*freshness>=.15)
    strong_frame=clue.get('evidence_strength',0)>=.8 and freshness>=2./3.
    consistent_frames=(clue.get('supporting_frames',1)>=2
                       and clue.get('evidence_strength',0)>=.5 and freshness>=1./3.)
    return (strong_frame or consistent_frames) and clue['strength']*freshness>=.2


def direction_first(manager, keys, now):
    """Choose a subset of certified frontiers; never invent a flight goal."""
    scorer=getattr(manager,'task_scorer',None)
    if scorer is None or scorer.weight<=0:
        return list(keys),dict(active=False,eligible_count=0,reason='baseline_or_no_task_bonus')
    preferred=[]
    opportunities={}
    reliable_seen=False
    for key in keys:
        details=manager.scores[key]
        evidence=[]
        for clue in details.get('bearing_sources',[]):
            reliable=reliable_bearing(clue,now,scorer.ttl)
            reliable_seen |= reliable
            if (reliable and clue.get('alignment',0)>.5
                    and clue.get('target_observation_fraction',0)>=.1
                    and clue.get('target_observation_gain_m2',0)>=manager._priority_cell_area-1e-8):
                evidence.append(clue)
        details['direction_group_eligible']=bool(evidence)
        if not evidence:
            continue
        gain=max(clue['target_observation_gain_m2'] for clue in evidence)
        area=details['novel_frontier_cells']*manager._priority_cell_area
        utility=(.7*gain+.3*area)/(1.+details['selection_cost_m'])
        details.update(direction_search_utility=utility,direction_group_gain_m2=gain,
                       scoring_reason='target_direction_first')
        preferred.append(key)
        opportunities[key]=evidence
    if preferred:
        current=getattr(manager,'current_position',None)
        candidates=getattr(manager,'candidates',{})
        if current is not None and all(key in candidates for key in preferred):
            return _progress_first(manager,preferred,opportunities,np.asarray(current)[:2],now)
        preferred.sort(key=lambda key:(-manager.scores[key]['direction_search_utility'],
                                       -manager.scores[key]['score'],key))
        return preferred,dict(active=True,eligible_count=len(preferred),reason='target_direction_first')
    return list(keys),dict(active=False,eligible_count=0,
        reason='no_visible_safe_direction_frontier' if reliable_seen else 'weak_or_no_direction_evidence')


def _progress_first(manager, keys, opportunities, current, now):
    """Follow one actual sighting; don't return to a frontier behind the robot."""
    def signature(clue):
        return (*clue['origin'][:2],clue['bearing_world'],clue['timestamp'])
    sightings={signature(clue):clue for key in keys for clue in opportunities[key]}
    def strength(item):
        clue=item[1]
        freshness=max(0.,min(1.,(clue['expires_at']-now)/manager.task_scorer.ttl))
        origin_distance=float(np.linalg.norm(np.asarray(clue['origin'])[:2]-current))
        return (not clue.get('observation_only',False),clue['strength']*freshness/(1.+origin_distance/5.),
                clue.get('supporting_frames',1),clue['timestamp'])
    # Prefer the strongest sighting that has a safe advancing frontier. If a
    # wall requires a detour, retain safe observation choices for that sighting.
    ranked_sightings=sorted(sightings.items(),key=strength,reverse=True)
    groups=[]
    minimum=max(.25,.5*math.sqrt(manager._priority_cell_area))
    for focus,clue in ranked_sightings:
        origin=np.asarray(clue['origin'])[:2]
        beam=np.array([math.cos(clue['bearing_world']),math.sin(clue['bearing_world'])])
        def lateral(point):
            delta=point-origin
            return abs(float(delta[0]*beam[1]-delta[1]*beam[0]))
        current_lateral=lateral(current)
        rows={}
        for key in keys:
            evidence=next((c for c in opportunities[key] if signature(c)==focus),None)
            if evidence is None:
                continue
            point=np.asarray(manager.candidates[key].point)[:2]
            progress=float(np.dot(point-current,beam))
            offset=lateral(point)
            effective=progress+.5*(current_lateral-offset)
            rows[key]=dict(target_direction_progress_m=progress,target_lateral_offset_m=offset,
                           target_effective_progress_m=effective,
                           direction_group_gain_m2=evidence['target_observation_gain_m2'])
        forward=[key for key,row in rows.items()
                 if row['target_direction_progress_m']>=minimum and row['target_effective_progress_m']>0.]
        groups.append((focus,rows,forward))
    focus,rows,forward=next((group for group in groups if group[2]),groups[0])
    for key in keys:
        manager.scores[key]['target_progress_eligible']=False
    for key,row in rows.items():
        manager.scores[key].update(row)
    band=None
    if forward:
        efficiency={key:rows[key]['target_effective_progress_m']/(1.+manager.scores[key]['selection_cost_m'])
                    for key in forward}
        best_efficiency=max(efficiency.values())
        efficient=[key for key in forward if efficiency[key]>=.35*best_efficiency-1e-8]
        best=max(rows[key]['target_effective_progress_m'] for key in efficient)
        band=max(1.,.2*best)
        selected=[key for key in efficient if rows[key]['target_effective_progress_m']>=best-band-1e-8]
        gain=max(rows[key]['direction_group_gain_m2'] for key in selected)
        for key in selected:
            row=rows[key];cost=manager.scores[key]['selection_cost_m']
            utility=(.6*row['target_effective_progress_m']/best
                     +.25*row['target_direction_progress_m']/(1.+cost)
                     +.15*row['direction_group_gain_m2']/max(gain,1e-8)
                     +.1*manager.scores[key].get('appearance_support',0.))
            manager.scores[key]['direction_search_utility']=utility
        mode='forward_progress'
    else:
        efficient=[]
        selected=list(rows)
        for key,row in rows.items():
            cost=manager.scores[key]['selection_cost_m']+2.*max(0.,-row['target_direction_progress_m'])
            manager.scores[key]['direction_search_utility']=row['direction_group_gain_m2']/(1.+cost)
        mode='safe_observation_detour'
    for key in selected:
        manager.scores[key]['target_progress_eligible']=True
    selected.sort(key=lambda key:(-manager.scores[key]['direction_search_utility'],
                                  -manager.scores[key]['score'],key))
    return selected,dict(active=True,eligible_count=len(selected),reason='target_direction_first',
        mode=mode,observation_candidate_count=len(keys),forward_candidate_count=len(forward),
        efficient_forward_count=len(efficient),
        progress_band_m=band,observation_only=bool(sightings[focus].get('observation_only')),
        focus_origin=list(focus[:2]),focus_bearing_world=focus[2],
        focus_timestamp=focus[3])


def observation_opportunity(point,clue,context):
    grid=context['grid']
    points=np.asarray(context.get('unknown_points',()),float)
    result=dict(target_observation_gain_m2=0.,target_observation_fraction=0.,
                occluded_target_samples=0,evaluated_target_samples=0,suggested_view_yaw=None)
    if points.size==0:
        return result
    points=points.reshape(-1,3)
    # Bound CPU independently of scene size. Sampling is deterministic and uses
    # only this run's frontier boundary cells, never a completed environment map.
    if len(points)>24:
        points=points[np.linspace(0,len(points)-1,24).astype(int)]
    origin=np.asarray(clue['origin'])[:2]
    delta=points[:,:2]-origin
    distances=np.linalg.norm(delta,axis=1)
    beam=np.array([math.cos(clue['bearing_world']),math.sin(clue['bearing_world'])])
    align=(delta@beam)/np.maximum(distances,1e-6)
    view_delta=points[:,:2]-np.asarray(point)[:2]
    view_distance=np.linalg.norm(view_delta,axis=1)
    view_axis=np.array([math.cos(context['yaw']),math.sin(context['yaw'])])
    view_alignment=(view_delta@view_axis)/np.maximum(view_distance,1e-6)
    half=math.radians(context.get('camera_fov_degrees',90.)/2.)
    relevant=points[(distances>1e-6)&(align>.5)&(view_alignment>=math.cos(half)-1e-8)]
    visible=[]
    if len(relevant):
        length=float(np.linalg.norm(relevant[:,:2]-np.asarray(point)[:2],axis=1).max())
        steps=max(2,min(128,int(math.ceil(length/(.5*grid.resolution)))+1))
        samples=np.asarray(point)[:2]+np.linspace(0.,1.,steps)[:,None,None]*(relevant[:,:2]-np.asarray(point)[:2])
        cells=np.floor((samples-np.asarray(getattr(grid,'origin',[0.,0.]))[:2])/grid.resolution).astype(int)
    for index,target in enumerate(relevant):
        if any(tuple(cell) in grid.occupied for cell in cells[:,index,:]):
            result['occluded_target_samples']+=1
        else:
            visible.append(target)
    result['evaluated_target_samples']=len(points)
    result['target_observation_fraction']=len(visible)/len(points)
    result['target_observation_gain_m2']=len(context.get('unknown_points',()))*grid.resolution**2*len(visible)/len(points)
    if visible:
        delta=np.mean(visible,axis=0)[:2]-np.asarray(point)[:2]
        result['suggested_view_yaw']=float(math.atan2(delta[1],delta[0]))
    return result
