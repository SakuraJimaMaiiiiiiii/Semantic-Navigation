"""Owner-thread target notices and certified-node transitions during exploration."""
from copy import copy, deepcopy
import math

import numpy as np

from navigation.route import execution_segment_free
from .search_guidance import reliable_bearing
from .search_policy import FLOW_TURN_DEGREES


class TargetDirectionInterrupt(Exception):
    """Normal goal transition, never a planner/control failure."""
    def __init__(self, detail):
        super().__init__('target_direction_replan')
        self.detail=detail


def strongest_bearing(task, current, now):
    scorer=task.scorer
    if scorer.weight<=0:return None
    clues=[c for c in scorer.bearings.values() if reliable_bearing(c,now,scorer.ttl)]
    return max(clues,key=lambda c:(not c.get('observation_only',False),
        c['strength']*(c['expires_at']-now)/scorer.ttl/
        (1.+np.linalg.norm(np.asarray(c['origin'])[:2]-current[:2])/5.)),default=None)


class MotionTargetSearch:
    """Ingest metadata while moving; do expensive selection only after a safe stop."""
    def __init__(self):
        self.armed=False
        self.next_attempt=-float('inf')

    def begin(self, explorer):
        self.armed=True
        task=getattr(explorer,'target_search',None)
        self.task=task
        if task is None:return
        # Use evidence actually considered by the last decision. Observations
        # can arrive during graph building, before movement even begins.
        self.baseline=max((c['timestamp'] for row in explorer.frontiers.scores.values()
                           for c in row.get('bearing_sources',[])),default=-float('inf'))
        self.targets=set(task.decision_targets)
        direction=explorer.frontiers.diagnostics.get('direction_filter',{})
        self.directional=direction.get('active',False)
        clue=strongest_bearing(task,explorer.vehicle.get_position(),explorer.clock())
        self.yaw=direction.get('focus_bearing_world',clue['bearing_world'] if clue is not None else None)

    def finish(self):
        self.armed=False

    def hint(self, explorer):
        task=getattr(explorer,'target_search',None)
        now=explorer.clock()
        if (not self.armed or task is None or task is not self.task or now<self.next_attempt
                or task.waiting_for_command or task.expansion is not None and task.expansion.active):
            return None
        if now>=task.retry_after and now-task.live_observed_at<=explorer.config.perception_timeout:
            targets=[r for r in task.live_targets if not self.targets.intersection({
                         r['runtime_instance_id'],*r.get('merged_from',[])})
                     and r['last_seen']>task.last_attempt_stamp]
            if targets:
                return dict(reason='new_localized_target',target_id=targets[0]['runtime_instance_id'],
                            evidence_timestamp=targets[0]['last_seen'])
        current=explorer.vehicle.get_position()
        clue=strongest_bearing(task,current,now)
        if clue is None or clue['timestamp']<=self.baseline:return None
        yaw=clue['bearing_world']
        beam=np.array([math.cos(yaw),math.sin(yaw)])
        progress=float((explorer._committed_goal[:2]-current[:2])@beam)
        change=(abs(math.atan2(math.sin(yaw-self.yaw),math.cos(yaw-self.yaw)))
                if self.yaw is not None else math.pi)
        # New frames supporting an already target-directed leg do not cause
        # repeated stops. A changed direction or a goal now behind still can.
        if self.directional and change<=math.radians(FLOW_TURN_DEGREES) and progress>.25:
            self.baseline=clue['timestamp']
            return None
        return dict(reason='target_direction_first',evidence_timestamp=clue['timestamp'],
                    bearing_world=yaw,evidence_strength=clue['evidence_strength'],
                    observation_only=bool(clue.get('observation_only')))

    def _safe_node(self, explorer, grid):
        current=np.asarray(explorer.vehicle.get_position())
        graph=explorer.frontiers.graph
        if (graph is None or explorer.frontiers.epoch_number!=explorer._committed_epoch
                or explorer.global_map.revision!=explorer._committed_revision
                or explorer._guard._height_needs_recovery(current,grid)):
            return None
        nearby=sorted((float(np.linalg.norm(np.asarray(n['position_ned'])-current)),n['stable_id'],
                       np.asarray(n['position_ned'])) for n in graph['nodes'])
        snapshot=explorer.local_map.execution_snapshot
        if not nearby or nearby[0][0]>explorer.config.arrival_tolerance or snapshot is None:return None
        _,identity,point=nearby[0]
        if (not grid.segment_free(current,point)
                or not execution_segment_free(snapshot,current,current,explorer.config,grid)
                or not execution_segment_free(snapshot,current,point,explorer.config,grid)):
            return None
        velocity=np.asarray(explorer.vehicle.get_velocity(),float)
        if velocity.shape!=(3,) or not np.isfinite(velocity).all():return None
        braking=explorer._guard._braking_evidence(current)
        if np.linalg.norm(velocity[:2])>=.05:
            if (braking is None or not grid.segment_free(current,braking['braking_endpoint_ned'])
                    or not execution_segment_free(snapshot,current,braking['braking_endpoint_ned'],
                                                  explorer.config,grid)):
                return None
        return identity

    def at_boundary(self, explorer, grid):
        hint=self.hint(explorer)
        if hint is None or self._safe_node(explorer,grid) is None:return
        # Only the owning navigation thread reaches here. Safety health callbacks
        # collect evidence but never raise this transition inside a controller.
        explorer._hold_for_planning()
        explorer._check_health()
        grid=explorer._grid()
        node=self._safe_node(explorer,grid)
        hint=self.hint(explorer)
        if node is None or hint is None:return
        self.next_attempt=explorer.clock()+5.
        detail=dict(**hint,stopped_at_node=node,position_ned=explorer.vehicle.get_position().tolist(),
                    previous_target=explorer._committed_node)
        if hint['reason']=='target_direction_first':
            manager=copy(explorer.frontiers)
            manager.graph=deepcopy(explorer.frontiers.graph)
            manager.travel_memory=deepcopy(explorer.frontiers.travel_memory)
            manager.visited=dict(explorer.frontiers.visited)
            current=explorer.vehicle.get_position()
            pose,history=explorer._planner_context(current,explorer.exploration_origin)
            choices,_,_=manager.update(grid,current,history.origin,pose.yaw,history.excluded)
            if not choices or not manager.diagnostics['direction_filter']['active']:
                self.baseline=hint['evidence_timestamp']
                explorer._event('TARGET_DIRECTION_REPLAN_DEFERRED',**detail,
                    direction_filter=manager.diagnostics.get('direction_filter'))
                return
            selected=manager.select(choices)
            selected_id=f'nav:{selected.key[0]}'
            self.baseline=hint['evidence_timestamp']
            self.directional=True;self.yaw=hint['bearing_world']
            if selected_id==explorer._committed_node:return
            detail.update(recommended_frontier=selected_id,
                          direction_filter=manager.diagnostics['direction_filter'])
        explorer._event('TARGET_DIRECTION_REPLAN',**detail)
        raise TargetDirectionInterrupt(detail)
