"""Target-directed ranking of already certified frontier nodes only."""
from copy import deepcopy
import numpy as np


class TargetExpansion:
    def __init__(self, record, now, *, max_steps=12, timeout=180.):
        self.record=deepcopy(record)
        self.started=now
        self.max_steps, self.timeout=max_steps,timeout
        self.active=True
        self.reason='approach_area_unobserved_or_disconnected'
        self.selections=[]
        self.last_ranking=None

    def exhausted(self,now):
        return len(self.selections)>=self.max_steps or now-self.started>=self.timeout

    def rank(self,manager,keys):
        target=np.asarray(self.record['position_world'])[:2]
        current=getattr(manager,'current_position',None)
        current_distance=None if current is None else float(np.linalg.norm(np.asarray(current)[:2]-target))
        cell_area=getattr(manager,'_priority_cell_area',1.)
        recent=[selection.get('frontier') for selection in self.selections[-4:]]
        max_area=max((manager.scores[key].get('novel_frontier_cells',0)*cell_area for key in keys),default=0.)
        for key in keys:
            view=manager.candidates[key]
            remaining=float(np.linalg.norm(np.asarray(view.point)[:2]-target))
            travel=float(manager.scores[key]['graph_distance_m'])
            cost=float(manager.scores[key].get('selection_cost_m',travel))
            area=manager.scores[key].get('novel_frontier_cells',0)*cell_area
            progress=None if current_distance is None else current_distance-remaining
            repeated=recent.count(manager.identity(key))
            # Permit necessary detours; never generate a goal along a raw target ray.
            manager.scores[key].update(target_id=self.record['runtime_instance_id'],
                target_distance_m=remaining,target_progress_m=progress,
                target_progress_eligible=False,
                target_expansion_cost=remaining+.25*cost+.75*repeated+.25*(1.-area/max(max_area,1e-8))
                                      +.25*(1.-manager.scores[key].get('appearance_support',0.)),
                scoring_reason='safe_frontier_toward_localized_target')
        minimum=max(.25,.5*np.sqrt(cell_area))
        advancing=[key for key in keys if manager.scores[key]['target_progress_m'] is not None
                   and manager.scores[key]['target_progress_m']>=minimum]
        selected=list(keys)
        if advancing:
            efficiency={key:manager.scores[key]['target_progress_m']/(1.+manager.scores[key].get(
                'selection_cost_m',manager.scores[key]['graph_distance_m'])) for key in advancing}
            best_efficiency=max(efficiency.values())
            efficient=[key for key in advancing if efficiency[key]>=.35*best_efficiency-1e-8]
            nearest=min(manager.scores[key]['target_distance_m'] for key in efficient)
            band=max(1.,np.sqrt(cell_area))
            selected=[key for key in efficient if manager.scores[key]['target_distance_m']<=nearest+band+1e-8]
            mode='nearest_target_band'
        else:
            efficient=[]
            nearest,band=None,None
            mode='safe_target_detour'
        for key in selected:
            manager.scores[key]['target_progress_eligible']=True
        self.last_ranking=dict(mode=mode,all_safe_candidates=len(keys),advancing_candidates=len(advancing),
            efficient_advancing_candidates=len(efficient),
            selected_candidates=len(selected),nearest_target_distance_m=nearest,distance_band_m=band)
        return sorted(selected,key=lambda key:(manager.scores[key]['target_expansion_cost'],
                                          -manager.candidates[key].score,key))

    def selected(self,manager,key):
        self.selections.append(dict(frontier=manager.identity(key),
            **manager.scores[key]))

    def report(self):
        return dict(target_id=self.record['runtime_instance_id'],active=self.active,
                    reason=self.reason,started_at=self.started,max_steps=self.max_steps,
                    timeout_seconds=self.timeout,selections=self.selections,
                    last_ranking=self.last_ranking)
