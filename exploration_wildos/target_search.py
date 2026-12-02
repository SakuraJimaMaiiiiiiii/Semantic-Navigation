"""Same-flight target search, called only by the exploration control loop."""
from dataclasses import asdict, replace
import numpy as np

from .search_vehicle_types import select_targets, matches_vehicle_type


def localized_records(records):
    """Only finite, ordered 3D geometry may enter the approach planner."""
    result = []
    for record in records:
        try:
            point = np.asarray(record['position_world'], dtype=float)
            low = np.asarray(record['bbox_3d']['min'], dtype=float)
            high = np.asarray(record['bbox_3d']['max'], dtype=float)
            if (point.shape == low.shape == high.shape == (3,)
                    and np.isfinite([point, low, high]).all() and (high > low).all()):
                result.append(record)
        except (KeyError, TypeError, ValueError):
            continue
    return result


def matches_clue(record, request):
    from .search_alignment import alignment_conflict
    names = {record.get('class_name'), *record.get('aliases', [])}
    if names & {'car', 'truck', 'bus', 'van'}:
        names.add('vehicle')
    return (not request.class_name or request.class_name in names) and (
        not request.instance_id or request.instance_id in {
            record.get('runtime_instance_id'), *record.get('merged_from', [])}) and (
        not request.color or record.get('color') == request.color) and matches_vehicle_type(record,request) and not (
            'last_seen' in record and alignment_conflict(record, request, record['last_seen']))


class TargetSearchTask:
    def __init__(self, session, request, *, bonus=.5):
        from .task_scoring import ObservationScorer
        self.scorer = ObservationScorer(weight=bonus)
        self.session, self.request = session, request
        from .search_vehicle_types import target_key
        self.scorer.language_query_key = target_key(request)
        language_memory = getattr(session, 'language_memory', None)
        if language_memory is not None:
            language_memory.set_request(request)
        self.state = 'not_seen'
        self.discovered = self.localized = self.arrived = self.confirmed = False
        self.arrival_success = False
        self.attempts = []
        self.last_attempt_stamp = -float('inf')
        self.retry_after = -float('inf')
        self.first_localized_seconds = None
        self.target_attempts = {}
        self.ignored = set()
        self.waiting_for_command = False
        self.image_references = {}
        self.expansion = None
        self.expansion_history = []
        self.arrival_review = self.arrival_navigator = None
        self._next_live_observation = -float('inf')
        self._live_semantic_stamp = -float('inf')
        self.live_targets = []
        self.live_observed_at = -float('inf')
        self.decision_targets = set()
        from .search_visual import VisualReview
        provider = getattr(session, 'visual_candidates', None)
        self.visual_review = VisualReview(provider, request) if provider is not None else None

    def report(self):
        return dict(request=asdict(self.request), evidence_state=self.state,
                    discovered=self.discovered, localized=self.localized,
                    navigation_arrived=self.arrived, visual_confirmed=self.confirmed,
                    success=self.confirmed or self.arrival_success, attempts=self.attempts,
                    arrival_success=self.arrival_success,success_criterion='safe_arrival_at_identified_target',
                     model_completion_policy='passive_mapping_defer_active_inspection',
                     identity_confirmed=bool(self.arrival_review and self.arrival_review.identity_confirmed),
                     visual_confirmation_basis=('class_color_mask_and_unique_projected_position'
                         if self.arrival_review else 'legacy_strict_visual_verification'),
                     arrival_visual_review=self.arrival_review.report() if self.arrival_review else None,
                     target_tracking=(self.session.target_tracking.snapshot()
                         if getattr(self.session,'target_tracking',None) is not None else None),
                    first_localized_seconds=self.first_localized_seconds,
                    scoring_bonus_cap=self.scorer.weight,
                    language_memory=(self.session.language_memory.report()
                        if getattr(self.session, 'language_memory', None) is not None else None),
                    perception=getattr(getattr(self.session,'visual_candidates',None),'perception_metrics',{}),
                    directional_pheromones=list(self.scorer.bearings.values()),
                    appearance_pheromones=list(self.scorer.appearances.values()),
                    waiting_for_command=self.waiting_for_command,
                    target_expansion=self.expansion.report() if self.expansion else None,
                    expansion_history=self.expansion_history,
                    visual_reviews=self.visual_review.events if self.visual_review else [],
                    conclusion=('visually_confirmed' if self.confirmed else
                                'arrived_at_identified_target' if self.arrival_success else
                                'not_found_or_not_confirmed_in_observed_map'))

    def observe_live(self, explorer, *, force=False, frame=None):
        """Owner-thread metadata update; no wait, yaw, planner or flight command."""
        now=explorer.clock()
        if not force and now<self._next_live_observation:
            return False
        self._next_live_observation=now+.2
        bearing_seen = False
        visual=getattr(self.session,'visual_candidates',None)
        from .search_visual import direction_snapshots
        for observation in direction_snapshots(visual,self.scorer.last_bearing_frame):
            if self.ignored:
                # An unassociated ray cannot prove it belongs to another car.
                observation=dict(observation,candidates=[c for c in observation['candidates']
                    if c.get('mapped_identity') is not None and not self.ignored.intersection(
                        {c['mapped_identity'],*c.get('mapped_aliases',[])})])
            bearing_seen |= self.scorer.observe_bearings(observation,self.request,now,self.scorer.ttl)
        if frame is None:frame=explorer.perception.semantic_snapshot()
        language_memory = getattr(self.session, 'language_memory', None)
        if language_memory is not None and frame is not None:
            # Query results never authorize an approach. Geometry must still be
            # present in the live raw map; aliases follow the mapper's current IDs.
            live = {old: r for r in localized_records(frame.records)
                    for old in (r['runtime_instance_id'], *r.get('merged_from', []))}
            self.scorer.language_hints = [dict(h, record=live[h['record']['runtime_instance_id']])
                for h in language_memory.snapshot(ignored=self.ignored)
                if h['record']['runtime_instance_id'] in live]
            self.scorer.language_hints = [h for h in self.scorer.language_hints
                if not self.ignored.intersection({h['record']['runtime_instance_id'],
                                                 *h['record'].get('merged_from', [])})
                and not (self.request.color and h['record'].get('color_confidence', 0.) >= .6
                         and h['record'].get('color') not in (None, 'unknown', self.request.color))
                and not (getattr(self.request, 'vehicle_type', None)
                         and h['record'].get('vehicle_type_status') == 'confirmed'
                         and h['record'].get('vehicle_type') != self.request.vehicle_type)]
        if (frame is not None and frame.timestamp>self._live_semantic_stamp
                and (force or 0<=now-frame.completed_at<=explorer.config.perception_timeout)):
            self._live_semantic_stamp=frame.timestamp
            self.live_observed_at=now
            records=localized_records(frame.records)
            self.live_targets=[r for r in select_targets(records,self.request,
                explorer.vehicle.get_position(),frame.timestamp)
                if not self.ignored.intersection({r['runtime_instance_id'],*r.get('merged_from',[])})]
            clues=[r for r in (*frame.records,*getattr(frame,'object_inspection_candidates',()))
                if matches_clue(r,self.request) and not self.ignored.intersection(
                    {r.get('runtime_instance_id'),*r.get('merged_from',[])})
                and 0<=frame.timestamp-r.get('last_seen',frame.timestamp)<=self.request.max_age]
            self.scorer.observe(clues,frame.timestamp,now)
        self.discovered |= bearing_seen or bool(self.live_targets)
        return bearing_seen

    def step(self, explorer):
        # Hold and health checks run in the owning execution thread, never in perception.
        explorer._hold_for_planning()
        frame = explorer._frame()
        current = explorer.vehicle.get_position()
        bearing_seen=self.observe_live(explorer,force=True,frame=frame)
        visual=getattr(self.session,'visual_candidates',None)
        if visual is not None:
            for observation in visual.recent_snapshots():
                bearing_seen |= self.scorer.observe_appearance(observation,self.request,explorer.clock(),
                    self.scorer.ttl,ignored=self.ignored)
        records = localized_records(frame.records)
        matches = select_targets(records, self.request, current, frame.timestamp)
        matches = [r for r in matches if not self.ignored.intersection({r['runtime_instance_id'],*r.get('merged_from',[])})]
        if self.expansion is not None and self.expansion.active:
            pinned = self.expansion.record['runtime_instance_id']
            matches = [r for r in matches if pinned in {r['runtime_instance_id'],*r.get('merged_from',[])}]
            if not matches:
                return self.pause_expansion(explorer, 'target_evidence_expired_or_lost')
            if self.expansion.exhausted(explorer.clock()):
                return self.pause_expansion(explorer, 'target_mapping_budget_exhausted')
        clues = [r for r in (*frame.records, *getattr(frame, 'object_inspection_candidates', ()))
                 if matches_clue(r, self.request)
                 and not self.ignored.intersection({r.get('runtime_instance_id'),*r.get('merged_from',[])})
                 and 0 <= frame.timestamp-r.get('last_seen', frame.timestamp) <= self.request.max_age]
        if not matches and self.visual_review is not None:
            if self.visual_review.review(explorer):
                frame = explorer._frame()
                current = explorer.vehicle.get_position()
                matches = select_targets(localized_records(frame.records), self.request, current, frame.timestamp)
                matches = [r for r in matches if not self.ignored.intersection({r['runtime_instance_id'],*r.get('merged_from',[])})]
            if self.visual_review.events:
                self.discovered = True
        self.decision_targets={identity for r in matches for identity in {
            r['runtime_instance_id'],*r.get('merged_from',[])}}
        self.state = 'localized' if matches else ('candidate' if clues or bearing_seen or self.discovered else 'not_seen')
        self.discovered |= bool(clues or matches or bearing_seen)
        self.localized |= bool(matches)
        if matches and self.first_localized_seconds is None:
            self.first_localized_seconds = explorer.clock()-explorer.started
        store = getattr(self.session, 'image_identity', None)
        if store is not None:
            for match in matches:
                key = match['runtime_instance_id']
                if key not in self.image_references:
                    self.image_references[key] = store.reference(match,frame.timestamp)
        if not matches or explorer.clock() < self.retry_after or frame.timestamp <= self.last_attempt_stamp:
            return None
        # A newer background frame with the same cached object is not new target evidence.
        matches = [r for r in matches if r['last_seen'] > self.last_attempt_stamp]
        if not matches:
            return None
        maximum = explorer.config.max_target_attempts
        if sum(a.get('reason')!='no_reachable_saved_target' for a in self.attempts) >= maximum:
            return 'target_search_attempts_exhausted'
        explorer._stop_moving_graph()
        explorer._refresh(explorer._grid(), current)
        explorer._check_health()
        if explorer.clock() >= explorer.deadline:
            return 'time_budget_exhausted'
        def attempts_for(record):
            return sum(self.target_attempts.get(identity, 0) for identity in {
                record['runtime_instance_id'], *record.get('merged_from', [])})
        # A nearby unreachable instance must not monopolize the global retry budget.
        record = min(matches, key=attempts_for)
        tracking=getattr(self.session,'target_tracking',None)
        if tracking is not None:tracking.pin(record)
        request = replace(self.request, instance_id=record['runtime_instance_id'])
        arguments = self.session._arguments(request, self.session.directory / 'private' /
                                            f'search_approach_{len(self.attempts)+1}.json')
        arguments['config'] = replace(explorer.config,
            mission_timeout=max(.001, explorer.deadline-explorer.clock()),
            verification_frames=max(3, explorer.config.verification_frames),
            max_target_attempts=1)
        navigator = self.session.navigator_type(**arguments, records=matches,
            annotate=self.session.annotate, graph_altitude=explorer.altitude)
        # The target was reliably identified before approach. Cross-distance
        # ORB is an auxiliary check, not a veto on measured safe arrival.
        navigator.require_visual_confirmation = False
        navigator.live_target_search = True
        navigator.search_memory = explorer.memory
        navigator.search_graph_tick = getattr(explorer, '_target_mapping_tick', None)
        navigator.image_identity_store = store
        navigator.image_identity_required = store is not None and record['class_name'] in {'car','truck','bus','van'}
        navigator.image_reference = [sample for identity in {
            record['runtime_instance_id'],*record.get('merged_from',[])}
            for sample in self.image_references.get(identity,[])]
        navigator.task_deadline = explorer.deadline
        # Probe the same constrained grid used by target execution, before spending
        # an approach attempt or pausing. Unknown vehicle surroundings need mapping.
        navigator.altitude = explorer.altitude
        if navigator._navigation_grid(current).approach(record,current) is None:
            self.begin_expansion(explorer, record)
            return None
        if self.expansion is not None:
            self.expansion.active = False
            self.expansion.reason = 'safe_approach_available'
            explorer.frontiers.target_expansion = None
        provider=getattr(self.session,'visual_candidates',None)
        if provider is not None and getattr(provider,'review_enabled',False) is True:
            from .search_arrival_visual import ArrivalVisualReview,raw_frame_revision
            self.arrival_review=ArrivalVisualReview(provider,request,record,identity_store=store,
                required=navigator.config.verification_frames if hasattr(navigator,'config') else 3,
                arrival_tolerance=explorer.config.arrival_tolerance,
                max_age=max(12.,explorer.config.perception_timeout))
            self.arrival_navigator=navigator
            navigator.arrival_review=self.arrival_review
            self.arrival_review.epoch=raw_frame_revision(getattr(navigator,'global_map',None))
        self.last_attempt_stamp = frame.timestamp
        identity = record['runtime_instance_id']
        self.target_attempts[identity] = self.target_attempts.get(identity, 0)+1
        attempt_start = np.asarray(current).copy()
        from .search_console import set_search_phase
        set_search_phase(explorer.vehicle, '正在接近：'+identity)
        try:
            navigator.run()
        finally:
            explorer.vehicle.hover()
            explorer._stop_moving_graph()
            result = getattr(navigator, 'result', None) or {}
            self.attempts.append(result)
            self.arrived |= bool(result.get('navigation_arrived'))
            self.confirmed = bool(result.get('success') and result.get('visual_confirmed')
                                  and result.get('reason') == 'visually_confirmed')
            self.arrival_success = bool(result.get('success') and result.get('navigation_arrived')
                and result.get('reason') in {'visually_confirmed','arrived_visual_unconfirmed'})
            explorer.trajectory.extend(navigator.trajectory)
            latest = explorer.perception.semantic_snapshot()
            if latest is not None:
                # The approach may have moved away from the previous exploration
                # place. Never attribute its images to that old observation point.
                explorer.memory.observe(latest)
                self.last_attempt_stamp = max(self.last_attempt_stamp, latest.timestamp)
        explorer._hold_for_planning()
        stopped = explorer.vehicle.get_position()
        if np.linalg.norm(stopped-attempt_start) > explorer.config.arrival_tolerance:
            place_id = f'place_{len(explorer.memory.places):04d}'
            explorer.memory.add_place(place_id, stopped, explorer.current_place)
            explorer.current_place = place_id
        explorer.active_route = None
        explorer.active_viewpoint = None
        explorer.frontiers.active_key = None
        checkpoint = getattr(explorer, '_checkpoint', None)
        if callable(checkpoint):
            checkpoint()
        if (result.get('reason')=='no_reachable_saved_target' and not result.get('navigation_arrived')
                and any(event.get('state')=='UNREACHABLE' for event in result.get('events',[]))):
            # Mapping can change after the preflight probe. A newly disconnected
            # route returns to bounded frontier mapping, not a direct-flight retry.
            self.last_attempt_stamp = -float('inf')
            self.retry_after = -float('inf')
            self.begin_expansion(explorer,record)
            return None
        self.retry_after = explorer.clock()+explorer.config.retry_cooldown
        if not (self.confirmed or self.arrival_success):
            self.scorer.reject(record, self.last_attempt_stamp, explorer.clock())
        if getattr(self.session, 'wait_for_commands', False):
            from .search_wait import wait_for_search_command
            action, request = wait_for_search_command(self, explorer, record)
            return self._operator_action(explorer, record, action, request)
        if self.confirmed:
            return 'target_visually_confirmed'
        if self.arrival_success:
            return 'target_arrived'
        if sum(a.get('reason')!='no_reachable_saved_target' for a in self.attempts) >= maximum:
            return 'target_search_attempts_exhausted'
        return None

    def begin_expansion(self, explorer, record):
        from .target_expansion import TargetExpansion
        from .search_console import set_search_phase
        if (self.expansion is None or self.expansion.record['runtime_instance_id'] not in {
                record['runtime_instance_id'],*record.get('merged_from',[])}):
            if self.expansion is not None:
                self.expansion_history.append(self.expansion.report())
            self.expansion = TargetExpansion(record,explorer.clock())
        self.expansion.record = dict(record)
        self.expansion.active = True
        explorer.frontiers.target_expansion = self.expansion
        self.state = 'mapping_toward_target'
        set_search_phase(explorer.vehicle, '朝目标补图中：'+record['runtime_instance_id'])

    def poll_arrival_review(self, explorer):
        """Passive owner-loop update; commands are polled before this is called."""
        review,nav=self.arrival_review,self.arrival_navigator
        if review is None or nav is None or not self.arrival_success:
            return False
        frame=explorer.perception.semantic_snapshot()
        from .search_arrival_visual import raw_frame_revision
        changed=review.poll(explorer.clock(),records=getattr(frame,'records',()),
            current=explorer.vehicle.get_position(),
            stopped=float(np.linalg.norm(explorer.vehicle.get_velocity()))<=.05,
            epoch=raw_frame_revision(getattr(nav,'global_map',None)))
        if not changed:
            return False
        result=nav.result
        self.confirmed=review.visual_confirmed
        result.update(visual_confirmed=self.confirmed,identity_confirmed=review.identity_confirmed,
            arrival_visual_review=review.report(),visual_review_pending=not self.confirmed,
            reason='arrived_visual_reviewed' if self.confirmed else 'arrived_visual_unconfirmed')
        from navigation.scene_memory import write_json
        if hasattr(nav,'output_path'):
            write_json(nav.output_path,result)
            nav._navigation_state['arrival_visual_review']=review.report()
            nav._navigation_state['phase']=('已到达，'+
                ('目标视觉复核通过' if self.confirmed else '视觉复核中')+'；'+
                ('身份已核验' if review.identity_confirmed else '身份未核验'))
            nav._publish_navigation()
            write_json(nav.output_path.with_suffix('.navigation.json'),nav._navigation_state)
        return True

    def pause_expansion(self, explorer, reason):
        self.expansion.active = False
        self.expansion.reason = reason
        explorer.frontiers.target_expansion = None
        if getattr(self.session, 'wait_for_commands', False):
            from .search_wait import wait_for_search_command
            action, request = wait_for_search_command(self,explorer,self.expansion.record)
            return self._operator_action(explorer,self.expansion.record,action,request)
        return reason

    def _operator_action(self, explorer, record, action, request):
        from .search_console import set_search_phase
        if action == 'home':
            set_search_phase(explorer.vehicle, '返航中')
            return 'operator_return_home'
        if action == 'budget_exhausted':
            set_search_phase(explorer.vehicle, '返航中')
            return 'time_budget_exhausted'
        if action == 'continue':
            if self.expansion is not None:
                self.expansion.active = False
            explorer.frontiers.target_expansion = None
            set_search_phase(explorer.vehicle, '寻找中')
            self.ignored.update({record['runtime_instance_id'],*record.get('merged_from',[])})
            self.live_targets=[]
            tracking=getattr(self.session,'target_tracking',None)
            if tracking is not None:tracking.exclude(self.ignored)
            self.confirmed = False
            self.arrival_success = False
            self.arrival_review = self.arrival_navigator = None
            return None
        if action == 'new_target':
            session, bonus = self.session, self.scorer.weight
            self.__init__(session, request, bonus=bonus)
            session.target_request = request
            tracking=getattr(session,'target_tracking',None)
            if tracking is not None:tracking.reset(request)
            session.runtime.detection_worker.detector.pending_request = request
            explorer.frontiers.task_scorer = self.scorer
            explorer.frontiers.target_expansion = None
            explorer.frontiers.semantic_visits = []
            explorer._task_stop_reason = None
            set_search_phase(explorer.vehicle, '寻找中')
        return None
