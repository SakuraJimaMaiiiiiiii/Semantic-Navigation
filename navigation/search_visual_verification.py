# Search-only implementation based on c86f2ff (v5.0); original modules stay unchanged.
"""Bounded saved-target verification paced by real completed observations."""
import math
import numpy as np


def verify_saved_target(nav, record, goal):
    nav._event('VERIFY',target_id=record['runtime_instance_id'])
    started = nav.clock()
    optional=(getattr(nav,'live_target_search',False)
              and not getattr(nav,'require_visual_confirmation',True))
    budget=min(8.,nav.config.verification_timeout) if optional else max(45.,nav.config.verification_timeout)
    hard_deadline = min(nav.deadline,started+budget)
    delta = np.asarray(record['position_world'])-nav.vehicle.get_position()
    heading = math.atan2(delta[1],delta[0])
    # Auxiliary review never rotates or repositions an already arrived drone.
    if not optional:
        nav._align(heading,deadline=hard_deadline)
    baseline = nav._frame(deadline=hard_deadline)
    last_timestamp, last_completed = baseline.timestamp,baseline.completed_at
    period = max(.2,float(baseline.inference_seconds))
    deadline = min(hard_deadline,nav.clock()+max(nav.config.verification_timeout,
                                               (nav.config.verification_frames+3)*period))
    nav._event('VERIFICATION_BUDGET',target_id=record['runtime_instance_id'],
               frame_period_seconds=period,budget_seconds=deadline-started,
               required_for_task_success=not optional,
               view_policy=('hold_locked_target' if getattr(nav,'live_target_search',False)
                            else 'bounded_reacquisition_views'))
    observed,matched,accepted = set(),set(),set()
    appearance_accepted = set()
    visible_unconfirmed = set()
    last_distance = None
    last_color_evidence = None
    views,missed = 1,0
    hold_reported = False
    while nav.clock() < deadline:
        nav._check_health()
        try:
            frame = nav._frame(deadline=deadline)
        except RuntimeError as error:
            if str(error) != 'semantic_perception_stale':
                raise
            break
        if frame.timestamp > last_timestamp:
            interval = frame.completed_at-last_completed
            last_timestamp,last_completed = frame.timestamp,frame.completed_at
            period = max(period,float(frame.inference_seconds),interval)
            # A slower new completion can extend the window, never the hard cap.
            deadline = min(hard_deadline,max(deadline,started+(nav.config.verification_frames+3)*period))
            observed.add(frame.timestamp)
            current = nav.vehicle.get_position()
            identities = {record['runtime_instance_id'], *record.get('merged_from', [])}
            raw_match = next((r for r in getattr(frame,'records',())
                if identities.intersection({r['runtime_instance_id'],*r.get('merged_from',[])})
                and abs(r['last_seen']-frame.timestamp)<1e-6),None)
            if raw_match is not None:
                last_color_evidence = raw_match.get('color_evidence')
            match = next((r for r in nav._verification_candidates(frame,current)
                          if identities.intersection({r['runtime_instance_id'], *r.get('merged_from', [])})
                          and abs(r['last_seen']-frame.timestamp) < 1e-6),None)
            if match is not None:
                matched.add(frame.timestamp)
                missed = 0
                low,high = np.asarray(match['bbox_3d']['min']),np.asarray(match['bbox_3d']['max'])
                last_distance = float(np.linalg.norm(np.maximum(
                    np.maximum(low[:2]-current[:2],current[:2]-high[:2]),0.)))
                appearance_ok = (not getattr(nav,'image_identity_required',False)
                                 or nav._appearance_match(match,frame.timestamp))
                if appearance_ok:
                    appearance_accepted.add(frame.timestamp)
                if (appearance_ok and np.linalg.norm(current-goal) <= nav.config.arrival_tolerance
                        and abs(last_distance-nav.config.standoff_distance) <= nav.config.arrival_tolerance):
                    accepted.add(frame.timestamp)
                    if len(accepted) >= nav.config.verification_frames:
                        return match
            else:
                # A fresh image of the pinned instance can fail the color or
                # confidence gates. Rotating a camera that already sees it
                # wastes views and can remove the evidence from the frame.
                visible = any(identities.intersection({r['runtime_instance_id'], *r.get('merged_from', [])})
                              and abs(r['last_seen']-frame.timestamp) < 1e-6
                              for r in getattr(frame, 'records', ()))
                if visible:
                    visible_unconfirmed.add(frame.timestamp)
                    missed = 0
                else:
                    missed += 1
            if missed >= 2 and views < 3 and deadline-nav.clock() >= period+1.:
                if getattr(nav, 'live_target_search', False):
                    # Search already selected and approached a reliably located
                    # target. Keep its view while awaiting fresh evidence; a
                    # missed semantic frame must not restart a yaw search.
                    if not hold_reported:
                        nav._event('VERIFICATION_HOLD_VIEW',target_id=record['runtime_instance_id'],
                                   reason='awaiting_fresh_locked_target_evidence')
                        hold_reported = True
                    nav.vehicle.wait(min(.2, max(0., deadline-nav.clock())))
                    continue
                yaw = heading+math.radians(20. if views == 1 else -20.)
                try:
                    nav._align(yaw,deadline=deadline)
                except TimeoutError:
                    if nav.clock() < deadline or nav.clock() >= nav.deadline:
                        raise
                    break
                views += 1
                missed = 0
                # Skip frames already published during the turn. Every counted
                # confirmation still needs its own fresh observation timestamp.
                turned_frame = nav._frame(deadline=deadline)
                last_timestamp = max(last_timestamp,turned_frame.timestamp)
                last_completed = max(last_completed,turned_frame.completed_at)
                nav._event('VERIFICATION_VIEW',target_id=record['runtime_instance_id'],view=views)
        remaining = deadline-nav.clock()
        if remaining > 0:
            nav.vehicle.wait(min(.2,remaining))
    nav._event('VERIFICATION_INCOMPLETE',target_id=record['runtime_instance_id'],
               observed_frames=len(observed),matched_frames=len(matched),accepted_frames=len(accepted),
               required_frames=nav.config.verification_frames,last_surface_distance_m=last_distance,
               image_matching_required=bool(getattr(nav,'image_identity_required',False)),
               image_matched_frames=len(appearance_accepted),
               visible_unconfirmed_frames=len(visible_unconfirmed),
               last_color_evidence=last_color_evidence,
               views=views,elapsed_seconds=nav.clock()-started,
               reason=('insufficient_fresh_frames' if len(observed) < nav.config.verification_frames
                       else 'target_semantics_not_confirmed' if not matched and visible_unconfirmed
                       else 'target_not_reobserved' if not matched
                       else 'image_identity_not_confirmed' if getattr(nav,'image_identity_required',False)
                       and len(appearance_accepted)<nav.config.verification_frames
                       else 'verification_geometry_or_frame_count'))
    return None
