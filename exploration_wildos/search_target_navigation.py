# Search-only implementation based on c86f2ff (v5.0); original modules stay unchanged.
"""WildOS saved-target navigation. Mission flow adapted from navigation/mission.py.

Only graph routing and vehicle exclusions differ; bounded retries, visual
verification, local execution guard and result semantics remain explicit here.
"""
from dataclasses import asdict, replace
import json
import math
import time
import numpy as np
from navigation.exploration_session import SavedMapNavigator, TargetUnavailableError
from navigation.route import NavigationGrid
from navigation.scene_memory import write_json
from navigation.search_diagnostics import SearchFlightGuard
from .target_graph import TargetGraphGrid
from .map_adapter import MapAdapter
from .vehicle_constraints import constrain_adapter
from .vehicle_motion import VehiclePlanVeto, VehiclePlanningMap


class GraphTargetNavigator(SavedMapNavigator):
    def _event(self, state, **details):
        """Keep full search diagnostics in reports without printing dictionaries."""
        if state in {'MAP_UPDATE_WAIT', 'MAP_UPDATE_RESUMED',
                     'PERCEPTION_WAIT', 'PERCEPTION_RECOVERED'}:
            return super()._event(state, **details)
        self.state = state
        self.events.append({'elapsed': self.clock()-self.started, 'state': state, **details})
        if state == 'VERIFY':
            from .search_console import set_search_phase
            set_search_phase(getattr(self,'vehicle',None),
                '已经到达，正在视觉确认' if getattr(self,'require_visual_confirmation',True)
                else '已经到达，正在记录视觉复核')
        if state == 'FAILED':
            reason = ' '.join(str(details.get('reason') or '未完成').split())[:100]
            label='视觉确认未通过' if reason=='verification_attempts_exhausted' else '目标接近未完成'
            print(f'--- {label}：{reason} ----')

    def __init__(self, *args, graph_provider, objects_provider, frame_validator, live_map=None,
                 graph_altitude=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph_provider, self.objects_provider = graph_provider, objects_provider
        self.frame_validator, self.live_map = frame_validator, live_map
        self.graph_routes = []
        self.graph_altitude = graph_altitude
        self._last_target_grid = None
        self._next_live_pose = 0.
        self._target_view_position = None
        self.arrival_review = None
        self.image_identity_required = False
        self.image_reference = ()
        self._navigation_state = dict(phase='等待图路径', route=None, target_id=None,
                                      active_segment=None, trace_ned=[])
        self._guard = VehiclePlanVeto(SearchFlightGuard(self), self.objects_provider, self.config)
        self.global_map = VehiclePlanningMap(self.global_map, self.objects_provider, self)

    def _verify(self, record, goal):
        review=self.arrival_review
        if review is not None:
            # No observation wait here. The task wait loop accepts commands now
            # and collects independent post-arrival frames while holding still.
            review.arrive(goal,time.time())
            self._event('VISUAL_REVIEW_SCHEDULED',target_id=record['runtime_instance_id'])
            return None
        from navigation.search_visual_verification import verify_saved_target
        return verify_saved_target(self, record, goal)

    def _align(self, yaw, *, deadline=None):
        from .search_policy import ALIGNMENT_DEADBAND_DEGREES
        self._check_health()
        actual = float(self.vehicle.get_euler()[2])
        difference = abs(math.atan2(math.sin(yaw-actual), math.cos(yaw-actual)))
        if difference <= math.radians(ALIGNMENT_DEADBAND_DEGREES):
            self._event('SEARCH_ALIGNMENT_SKIPPED', difference_degrees=math.degrees(difference))
            return
        self._event('SEARCH_ALIGNMENT', yaw=float(yaw), difference_degrees=math.degrees(difference))
        return super()._align(yaw, deadline=deadline)

    def _move_segment(self, path, *, flowing=False):
        """Keep the graph edge's heading fixed across its short control targets."""
        self._check_health()
        current = np.asarray(self.vehicle.get_position())
        points = [np.asarray(point) for point in path[1:]
                  if np.linalg.norm(np.asarray(point)-current) > 1e-6]
        if not points:
            return False
        endpoint = points[0]
        distance = float(np.linalg.norm(endpoint-current))
        intermediate = distance > self.config.leg_length
        goal = (current+(endpoint-current)*(self.config.leg_length/distance)
                if intermediate else endpoint.copy())
        heading = getattr(self, '_graph_segment_heading', None)
        self.vehicle.move_waypoint_guided(goal, yaw=heading, face_direction=heading is None,
            local_planner=self._guard, pass_through=intermediate or flowing,
            xy_tolerance=(min(self.config.arrival_tolerance, .25*self.config.leg_length)
                          if intermediate else min(.25 if flowing else .05, self.config.arrival_tolerance)),
            timeout=max(.01, min(self.config.leg_timeout, self.deadline-self.clock())))
        self._sample_position()
        return intermediate

    def _appearance_match(self,record,timestamp):
        result=self.image_identity_store.match(record,timestamp,self.image_reference)
        self._event('IMAGE_IDENTITY_CHECK',target_id=record['runtime_instance_id'],
                    frame_timestamp=timestamp,**result)
        return result['passed']

    def _focus_approach_view(self, current, goal, grid, *, final_segment):
        """Fix the camera on the pinned target near the final certified standoff."""
        from .search_policy import TARGET_VIEW_LOCK_DISTANCE_METRES
        from navigation.route import execution_segment_free
        position = getattr(self, '_target_view_position', None)
        if (not getattr(self, 'live_target_search', False) or not final_segment
                or getattr(self, '_target_view_locked', False) or position is None
                or np.linalg.norm(np.asarray(goal)-current) > TARGET_VIEW_LOCK_DISTANCE_METRES):
            return
        snapshot = self.local_map.execution_snapshot
        if snapshot is None or not execution_segment_free(snapshot, current, goal, self.config, grid):
            return
        delta = np.asarray(position)[:2]-np.asarray(goal)[:2]
        if not np.isfinite(delta).all() or np.linalg.norm(delta) < .1:
            return
        # Face the target from the final stop. Keep this heading across the
        # remaining control slices; the normal controller bounds yaw rate.
        self._graph_segment_heading = math.atan2(float(delta[1]), float(delta[0]))
        self._target_view_locked = True
        self._navigation_state['view_policy'] = 'hold_locked_target'
        self._event('SEARCH_TARGET_VIEW_LOCKED', yaw=self._graph_segment_heading,
                    distance_to_goal_m=float(np.linalg.norm(np.asarray(goal)-current)))

    def _check_health(self):
        memory = getattr(self, 'search_memory', None)
        if memory is not None:
            frame = self.perception.semantic_snapshot()
            if frame is not None and 0 <= self.clock()-frame.completed_at <= self.config.perception_timeout:
                # Refresh the existing canonical object store before the map/vehicle
                # guards read it. This runs in the single navigation control loop.
                memory.observe(frame)
        super()._check_health()
        self._validated_graph()
        review=self.arrival_review
        if review is not None and review.arrival_stamp is None:
            frame=self.perception.semantic_snapshot()
            # VehiclePlanningMap revisions also contain bbox churn. Evidence is
            # invalidated only by the raw coordinate frame revision.
            from .search_arrival_visual import raw_frame_revision
            review.poll(self.clock(),records=getattr(frame,'records',()),
                        epoch=raw_frame_revision(self.global_map))
        tick = getattr(self, 'search_graph_tick', None)
        if callable(tick):
            tick()
        if hasattr(self, 'altitude') and self.clock() >= self._next_live_pose:
            self._next_live_pose = self.clock()+.5
            self._publish_navigation()
            if self.live_map is None:
                return
            current = self.vehicle.get_position()
            grid = self._last_target_grid
            if grid is None:
                return
            attachment = dict(position_ned=current.tolist(), node_id=None,
                              node_stable_id=None, status='no_certified_connection')
            ordered = sorted(grid.graph['nodes'], key=lambda n: np.linalg.norm(np.asarray(n['position_ned'])-current))
            for node in ordered:
                if (np.linalg.norm(np.asarray(node['position_ned'])-current) <= grid.connector_radius
                        and grid.segment_free(current, node['position_ned'])):
                    attachment.update(node_id=node['id'], node_stable_id=node['stable_id'], status='attached',
                                      evidence='last_graph_snapshot_display_only')
                    break
            self.live_map.robot(attachment)

    def _publish_navigation(self):
        state = self._navigation_state
        current = np.asarray(self.vehicle.get_position(), dtype=float)
        if current.shape == (3,) and np.isfinite(current).all():
            trace = state['trace_ned']
            if not trace or np.linalg.norm(current-np.asarray(trace[-1])) >= .02:
                trace.append(current.tolist())
                del trace[:-4000]
        control = getattr(self.vehicle, 'waypoint_control_state', None)
        state['control_status'] = control.get('status','') if isinstance(control,dict) else ''
        if self.live_map is not None:
            self.live_map.navigation(state)

    def _validated_graph(self):
        try:
            self.frame_validator()
            return self.graph_provider()
        except TargetUnavailableError as error:
            # Once this navigator is running, a frame failure is an in-flight
            # fault, not the session's recoverable preflight lookup failure.
            raise RuntimeError('wildos_target_graph_frame_invalid: '+str(error)) from error

    def _verification_candidates(self, frame, current):
        if not getattr(self,'live_target_search',False):
            return super()._verification_candidates(frame,current)
        from .search_vehicle_types import select_targets
        return select_targets(frame.records,replace(self.request,near_instance_id=None),current,frame.timestamp)

    def _query(self, frame, current):
        if not getattr(self, 'live_target_search', False):
            return super()._query(frame, current)
        from .target_search import localized_records
        from .search_vehicle_types import select_targets
        # Saved-map navigation intentionally retains archived targets. Online
        # search instead follows only currently published, unexpired geometry.
        return select_targets(localized_records(frame.records), self.request,
                              current, frame.timestamp)

    def _navigation_grid(self, current):
        graph = self._validated_graph()
        grid = NavigationGrid.from_global(self.global_map.snapshot(), self.altitude, self.config,
                                          local_snapshot=self.local_map.snapshot(), current=current)
        constrained, _ = constrain_adapter(MapAdapter.from_grid(grid), self.objects_provider())
        self._last_target_grid = TargetGraphGrid(constrained.grid, graph)
        return self._last_target_grid

    def _restore_graph_height(self):
        if self.graph_altitude is None:
            return
        from .height_recovery import (HeightRecoveryGuard, MAX_RECOVERY_METRES, height_detail,
                                      vertical_rejection)
        from .search_policy import (HEIGHT_RECOVERY_START_METRES as RECOVERY_START_METRES,
                                    HEIGHT_RECOVERY_ARRIVAL_METRES as RECOVERY_ARRIVAL_METRES)
        current = self.vehicle.get_position().copy()
        tolerance = min(RECOVERY_START_METRES,self.vehicle.config.guided_z_tolerance)
        if getattr(self._guard, '_recovering_height', False) is True:
            tolerance = min(tolerance, RECOVERY_ARRIVAL_METRES)
        if abs(current[2]-self.altitude) <= tolerance:
            return
        detail = height_detail(current,self.altitude,tolerance)
        target = current.copy();target[2] = self.altitude
        reason = ('高度偏差超过有界恢复上限' if abs(current[2]-self.altitude) > MAX_RECOVERY_METRES
                  else vertical_rejection(self.local_map.execution_snapshot,current,target,
                                          self.config,self.objects_provider()))
        if reason is not None:
            raise RuntimeError('图高度恢复不可执行；'+detail+'；'+reason)
        self.vehicle.hover()
        stop_deadline = min(self.deadline,self.clock()+self.config.leg_timeout)
        while np.linalg.norm(self.vehicle.get_velocity()) > .05:
            self._check_health()
            if self.clock() >= stop_deadline:
                raise TimeoutError('图高度恢复前未能停稳')
            self.vehicle.wait(.05)
        current = self.vehicle.get_position().copy()
        target = current.copy();target[2] = self.altitude
        reason = ('高度偏差超过有界恢复上限' if abs(current[2]-self.altitude) > MAX_RECOVERY_METRES
                  else vertical_rejection(self.local_map.execution_snapshot,current,target,
                                          self.config,self.objects_provider()))
        if reason is not None:
            raise RuntimeError('停稳后图高度恢复通道失效；'+reason)
        self._navigation_state.update(phase='三维净空已检查，恢复图高度',active_segment=[current.tolist(),target.tolist()])
        self._publish_navigation()
        self._event('WILDOS_GRAPH_HEIGHT_RECOVERY',current_ned=current.tolist(),target_ned=target.tolist())
        try:
            self.vehicle.move_waypoint_guided(target,face_direction=False,
                local_planner=HeightRecoveryGuard(self,target),
                xy_tolerance=.05,
                z_tolerance=min(tolerance,RECOVERY_ARRIVAL_METRES),
                timeout=max(.01,min(self.config.leg_timeout,self.deadline-self.clock())))
            self._check_health()
            if abs(self.vehicle.get_position()[2]-self.altitude) > min(tolerance,RECOVERY_ARRIVAL_METRES):
                raise RuntimeError('图高度恢复后仍超出容差')
        finally:
            self.vehicle.hover()
            self._navigation_state['active_segment'] = None

    def _on_choice(self, record, goal, path):
        self._target_view_position = np.asarray(record['position_world'], dtype=float).copy()
        route = self._last_target_grid.routes[tuple(goal)]
        route = dict(route, target_id=record['runtime_instance_id'])
        # Avoid chasing a very close initial attachment back toward a wall.
        # This changes only the certified entry connector, never cuts a graph corner.
        if (len(route['node_path']) > 1 and 1e-6 < np.linalg.norm(np.asarray(path[1])-path[0])
                <= self.config.arrival_tolerance):
            if self._last_target_grid.segment_free(path[0],path[2]):
                route['skipped_start_node'] = route['node_path'][0]
                route['node_path'] = route['node_path'][1:]
                path.pop(1)
        route['points_ned'] = [np.asarray(p).tolist() for p in path]
        route['length_m'] = float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum())
        route['execution_policy'] = 'graph_nodes_in_order_straight_flow_checked_corners_stop'
        self.graph_routes.append(route)
        self._navigation_state.update(route=route,target_id=record['runtime_instance_id'],
                                      phase='图路径已规划',active_segment=None)
        self._publish_navigation()
        write_json(self.output_path.with_suffix('.graph_route.json'), route)
        self._event('WILDOS_TARGET_GRAPH_ROUTE', **route)
        super()._on_choice(record, goal, path)

    def _move(self, path):
        """Keep a valid route; flow only across freshly certified straight nodes."""
        from .search_motion import straight_continuation
        from .search_policy import REACHED_GRAPH_NODE_METRES
        from navigation.route import execution_segment_free
        self._check_health()
        # Semantic bbox refinement is not a coordinate-frame change. Every leg
        # is rechecked on fresh constrained geometry; the control guard also
        # checks fresh local evidence and moving vehicle/braking volumes.
        source_map = getattr(self.global_map, 'source', self.global_map)
        revision = getattr(source_map, 'revision', 0)
        finished = False
        flowing_nodes = 0
        skipped_nodes = 0
        try:
            for index, goal in enumerate(path[1:]):
                goal = np.asarray(goal)
                self._check_health()
                # Replanning after a map correction must use the new frame.
                if getattr(source_map, 'revision', 0) != revision:
                    self._event('SEARCH_GRAPH_ROUTE_INTERRUPTED', index=index, reason='map_frame_changed')
                    return False
                current = self.vehicle.get_position()
                grid = self._navigation_grid(self.vehicle.get_position())
                if (getattr(source_map, 'revision', 0) != revision
                        or not grid.segment_free(current, goal)):
                    self._event('SEARCH_GRAPH_ROUTE_INTERRUPTED', index=index,
                        reason=('map_frame_changed' if getattr(source_map, 'revision', 0) != revision
                                else 'latest_graph_chord_not_free'))
                    return False
                following = path[index+2] if index+2 < len(path) else None
                snapshot = self.local_map.execution_snapshot
                if (index == 0 and following is not None
                        and np.linalg.norm(current-goal) <= REACHED_GRAPH_NODE_METRES
                        and np.linalg.norm(self.vehicle.get_velocity()) <= .05
                        and snapshot is not None
                        and execution_segment_free(snapshot, current, following, self.config, grid)):
                    skipped_nodes += 1
                    self._event('SEARCH_REACHED_GRAPH_NODE_SKIPPED', index=index,
                                distance_m=float(np.linalg.norm(current-goal)))
                    continue
                delta = goal-current
                self._graph_segment_heading = (math.atan2(float(delta[1]), float(delta[0]))
                    if np.linalg.norm(delta[:2]) > .05 else float(self.vehicle.get_euler()[2]))
                self._target_view_locked = False
                self._navigation_state['view_policy'] = 'travel_heading'
                self._focus_approach_view(current, goal, grid, final_segment=following is None)
                self._motion_speed_limit = None
                self._navigation_state.update(phase='沿图路径执行',segment_index=index,
                    segment_kind=('connector' if index in (0,len(path)-2) else 'graph_edge'),
                    active_segment=[np.asarray(path[index]).tolist(),goal.tolist()])
                self._publish_navigation()
                flowing = following is not None and straight_continuation(grid, current, goal, following,
                    self.local_map.execution_snapshot, self.config)
                flowing_nodes += int(flowing)
                segment_started = self.clock()
                self._event('SEARCH_GRAPH_SEGMENT_STARTED', index=index, yaw=self._graph_segment_heading,
                    current_ned=current.tolist(), goal_ned=goal.tolist(), flowing=bool(flowing))
                while self._move_segment([current, goal], flowing=flowing):
                    self._check_health()
                    current = self.vehicle.get_position()
                    grid = self._navigation_grid(self.vehicle.get_position())
                    if (getattr(source_map, 'revision', 0) != revision
                            or not grid.segment_free(current, goal)):
                        self._event('SEARCH_GRAPH_ROUTE_INTERRUPTED', index=index,
                            reason=('map_frame_changed' if getattr(source_map, 'revision', 0) != revision
                                    else 'latest_graph_chord_not_free'))
                        return False
                    # A new obstacle, unknown evidence or height drift can
                    # revoke permission to flow before the endpoint is crossed.
                    flowing = following is not None and straight_continuation(grid, current, goal, following,
                        self.local_map.execution_snapshot, self.config)
                    self._focus_approach_view(current, goal, grid, final_segment=following is None)
                self._event('SEARCH_GRAPH_SEGMENT_FINISHED', index=index,
                    duration_seconds=self.clock()-segment_started,
                    position_ned=self.vehicle.get_position().tolist())
            finished = True
        finally:
            self._graph_segment_heading = None
            if not finished:
                self.vehicle.hover()
            self._motion_speed_limit = None
            self._navigation_state.update(phase='路径执行完成' if finished else '路径中断，等待重新规划',
                                          active_segment=None)
            self._navigation_state.update(flowing_nodes=flowing_nodes,
                skipped_reached_nodes=skipped_nodes,
                certificate_reuses=getattr(self._guard, 'certificate_reuses', 0))
            self._publish_navigation()
            write_json(self.output_path.with_suffix('.navigation.json'),self._navigation_state)
        return finished

    def run(self):
        self.started = self.clock()
        self.deadline = min(self.started + self.config.mission_timeout,
                            getattr(self, 'task_deadline', float('inf')))
        origin = self._sample_position()
        self.altitude = float(origin[2] if self.graph_altitude is None else self.graph_altitude)
        searches, attempts, scanned = 0, 0, False
        active_id = None
        self._event("QUERY", request=asdict(self.request))
        success, reason, selected = False, "not_started", None
        navigation_arrived = False
        try:
            # Give the detector a bounded first-frame warm-up after takeoff.
            warmup = min(self.deadline, self.clock() + self.config.perception_timeout)
            while self.clock() < warmup:
                self.perception.raise_if_failed()
                if (
                    self.perception.semantic_snapshot() is not None
                    and self.local_map.snapshot().timestamp > 0
                    and self.global_map.snapshot().timestamp > 0
                ):
                    break
                self.vehicle.wait(0.2)
            while self.clock() < self.deadline:
                self._check_health()
                self._restore_graph_height()
                current, frame = self._sample_position(), self._frame()
                grid = self._navigation_grid(current)
                candidates = self._query(frame, current)
                if active_id is not None:
                    active = next(
                        (
                            r
                            for r in candidates
                            if r["runtime_instance_id"] == active_id
                        ),
                        None,
                    )
                    if active is None:
                        self._event("TARGET_LOST", target_id=active_id)
                        active_id = None
                    else:
                        candidates = [active] + [
                            r for r in candidates if r is not active
                        ]
                choice = None
                for record in candidates:
                    if self.clock() < self.failed_targets.get(
                        record["runtime_instance_id"], -math.inf
                    ):
                        continue
                    approach = grid.approach(record, current)
                    if approach is not None:
                        choice = record, approach
                        break
                    self.failed_targets[record["runtime_instance_id"]] = (
                        self.clock() + self.config.retry_cooldown
                    )
                    self._event("UNREACHABLE", target_id=record["runtime_instance_id"])
                if choice is not None:
                    record, (_, goal, path) = choice
                    selected = record["runtime_instance_id"]
                    active_id = selected
                    self._on_choice(record, goal, path)
                    if self.state != "APPROACH":
                        self._event(
                            "APPROACH", target_id=selected, goal_ned=goal.tolist()
                        )
                    if np.linalg.norm(current - goal) > self.config.arrival_tolerance:
                        try:
                            completed = self._move(path)
                        except TimeoutError:
                            self.vehicle.hover()
                            self.failed_targets[selected] = (
                                self.clock() + self.config.retry_cooldown
                            )
                            active_id = None
                            attempts += 1
                            self._event(
                                "RETRY", target_id=selected, reason="leg_timeout"
                            )
                            completed = False
                        if attempts >= self.config.max_target_attempts:
                            reason = "approach_attempts_exhausted"
                            break
                        # A completed route already ends at the certified
                        # standoff. Do not select a new approach point and build
                        # another graph route merely to enter verification.
                        if not completed or np.linalg.norm(self.vehicle.get_position()-goal) > self.config.arrival_tolerance:
                            continue
                    navigation_arrived = True
                    if not self.require_visual_confirmation:
                        self.vehicle.hover()
                    try:
                        confirmed = self._verify(record, goal)
                    except RuntimeError as error:
                        if self.require_visual_confirmation or str(error) != 'semantic_perception_stale':
                            raise
                        confirmed = None
                        self._event('VISUAL_CONFIRMATION_UNAVAILABLE', reason=str(error))
                    if confirmed is not None:
                        success, reason = True, "visually_confirmed"
                        self._event(
                            "SUCCEEDED",
                            target_id=selected,
                            target_position_ned=confirmed["position_world"],
                        )
                        break
                    if not self.require_visual_confirmation:
                        self._check_health()
                        # Recheck position after observation; reaching the goal
                        # before a drift or interruption is not sufficient.
                        if np.linalg.norm(self.vehicle.get_position() - goal) <= self.config.arrival_tolerance:
                            success, reason = True, 'arrived_visual_unconfirmed'
                            self._event('SUCCEEDED', target_id=selected,
                                        navigation_arrived=True, visual_confirmed=False,
                                        goal_ned=goal.tolist())
                            break
                    attempts += 1
                    active_id = None
                    self.failed_targets[selected] = (
                        self.clock() + self.config.retry_cooldown
                    )
                    self._event(
                        "RETRY", target_id=selected, reason="target_not_reobserved"
                    )
                    if attempts >= self.config.max_target_attempts:
                        reason = "verification_attempts_exhausted"
                        break
                    continue
                if not self.allow_search:
                    # A failed verification/leg temporarily excludes its target;
                    # it does not make the saved target unreachable. Honour the
                    # existing retry budget and cooldown while holding position.
                    cooling = [self.failed_targets.get(r['runtime_instance_id'], -math.inf)
                               for r in candidates]
                    if attempts and any(until > self.clock() for until in cooling):
                        self._wait(min(.2, max(0., self.deadline-self.clock())))
                        continue
                    reason = "no_reachable_saved_target"
                    break
                if not scanned:
                    self._scan()
                    scanned = True
                    continue
                if searches >= self.config.max_search_steps:
                    reason = "search_budget_exhausted"
                    break
                frontier = grid.frontier(current, origin, self.visited)
                if frontier is None:
                    reason = "no_reachable_frontier_or_target"
                    break
                goal, path = frontier
                self._event("SEARCH_MOVE", goal_ned=goal.tolist())
                try:
                    self._move(path)
                except TimeoutError:
                    self.vehicle.hover()
                    self._event("SEARCH_BLOCKED", goal_ned=goal.tolist())
                self.visited.append(self.vehicle.get_position().copy())
                searches += 1
                scanned = False
            else:
                reason = "mission_timeout"
            if not success:
                self._event("FAILED", reason=reason)
            return success
        except Exception as error:
            reason = str(error)
            self._event("FAILED", reason=reason, exception_type=type(error).__name__)
            raise
        finally:
            self._sample_position()
            self._navigation_state.update(phase='已到达，悬停' if success else '导航结束：'+reason,
                                          active_segment=None)
            self._publish_navigation()
            write_json(self.output_path.with_suffix('.navigation.json'),self._navigation_state)
            review = self.arrival_review
            self.result = {
                "version": 1,
                "planning_backend": "wildos_graph_dijkstra",
                "graph_routes": self.graph_routes,
                "success": success,
                "reason": reason,
                "navigation_arrived": navigation_arrived or success,
                "visual_confirmed": success and reason == 'visually_confirmed',
                "visual_confirmation_basis": ('class_color_mask_and_unique_projected_position'
                    if review is not None else 'legacy_strict_visual_verification'),
                "identity_confirmed": bool(review and review.identity_confirmed),
                "arrival_visual_review": review.report() if review is not None else None,
                "visual_review_pending": bool(success and review and not review.visual_confirmed),
                "success_criterion": ('fresh_visual_confirmation' if self.require_visual_confirmation
                                      else 'safe_arrival_at_identified_target'),
                "visual_review_required": bool(self.require_visual_confirmation),
                "visual_identity_method": ('masked_orb_geometric_match' if
                    self.image_identity_required else 'instance_and_geometry'),
                "image_reference_frames": len(self.image_reference),
                "request": asdict(self.request),
                "selected_target_id": selected,
                "elapsed_seconds": self.clock() - self.started,
                "path_length_m": (
                    float(
                        np.linalg.norm(np.diff(self.trajectory, axis=0), axis=1).sum()
                    )
                    if len(self.trajectory) > 1
                    else 0.0
                ),
                "trajectory_ned": [p.tolist() for p in self.trajectory],
                "search_steps": searches,
                "failed_attempts": attempts,
                "collision": any(
                    e.get("exception_type") == "CollisionDetectedError"
                    for e in self.events
                ),
                "inference_seconds_mean": (
                    float(np.mean(list(self._latencies.values())))
                    if self._latencies
                    else None
                ),
                "events": self.events,
            }
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.output_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.result, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            temporary.replace(self.output_path)
