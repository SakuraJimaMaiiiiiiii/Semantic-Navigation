"""Restore the graph plane before horizontal travel, with finite recovery."""
from types import SimpleNamespace
import copy
import numpy as np
from .height_recovery import (HeightRecoveryGuard, vertical_rejection,
    MAX_RECOVERY_METRES)
from .search_policy import (HEIGHT_RECOVERY_START_METRES as RECOVERY_START_METRES,
                           HEIGHT_RECOVERY_ARRIVAL_METRES as RECOVERY_ARRIVAL_METRES)


def _tracking_evidence(explorer):
    """Capture before hover replaces the SDK setpoint with measured position."""
    reader=getattr(explorer.vehicle,'height_tracking_diagnostics',None)
    try:
        tracking=reader() if callable(reader) else None
    except Exception as error:
        tracking={'diagnostic_error':str(error)}
    control=getattr(explorer.vehicle,'waypoint_control_state',None)
    return dict(height_tracking=tracking,
                controller=copy.deepcopy(control) if isinstance(control,dict) else None)


def _fixed_reference_recovery(explorer, anchor, check, end):
    """One position-mode retry, independent of horizontal waypoint shaping.

    The owning flight thread sends a latched XY reference and rate-limited Z.
    Every reference remains inside the newly checked body-clear recovery chord.
    No velocity command, graph-plane change or additional planner worker is used.
    """
    vehicle=explorer.vehicle
    current=vehicle.get_position().copy()
    anchor[:2]=current[:2]
    reference=current.copy()
    yaw=float(vehicle.get_euler()[2])
    speed=min(.12,float(getattr(vehicle.config,'guided_max_z_speed',.12)))
    rate=min(20.,float(getattr(vehicle.config,'guided_update_rate',20.)))
    stable_time=float(getattr(vehicle.config,'guided_stable_time',.3))
    if not np.isfinite([yaw,speed,rate,stable_time]).all() or min(speed,rate)<=0 or stable_time<0:
        raise RuntimeError('search_height_recovery_invalid_control_config')
    started=last_send=explorer.clock()
    retry_end=min(end,started+12.)
    best=abs(current[2]-anchor[2])
    changed=started
    settled=None
    explorer._event('SEARCH_HEIGHT_FIXED_REFERENCE_RETRY',target_ned=anchor.tolist())
    while True:
        check()
        vehicle.raise_if_collision(include_ground=True)
        now=explorer.clock()
        current=vehicle.get_position().copy()
        velocity=np.asarray(vehicle.get_velocity(),float)
        if (not np.isfinite(current).all() or velocity.shape!=(3,)
                or not np.isfinite(velocity).all()):
            raise RuntimeError('search_height_recovery_invalid_state')
        if np.linalg.norm(current[:2]-anchor[:2])>.05:
            raise RuntimeError('search_height_recovery_unsafe: lateral_drift')
        error=abs(current[2]-anchor[2])
        if best-error>=.01:
            best,changed=error,now
        arrived=error<=RECOVERY_ARRIVAL_METRES and np.linalg.norm(velocity)<=.05
        settled=(now if settled is None else settled) if arrived else None
        if settled is not None and now-settled>=stable_time:
            return
        if now>=retry_end:
            raise RuntimeError('search_height_recovery_timeout')
        if not arrived and now-changed>=explorer.exploration_config.progress_timeout:
            error=RuntimeError('search_height_recovery_no_vertical_progress')
            error.flight_context=_tracking_evidence(explorer)
            raise error
        # Accumulate an absolute reference, not a new lead from each noisy pose.
        step=speed*min(.1,max(0.,now-last_send))
        reference[2]+=float(np.clip(anchor[2]-reference[2],-step,step))
        # Avoid pushing after an overshoot: the reference lies on the remaining
        # certified chord, whose full extent check() has just validated.
        reference[2]=float(np.clip(reference[2],min(current[2],anchor[2]),max(current[2],anchor[2])))
        reason=vertical_rejection(explorer.local_map.execution_snapshot,current,reference,
                                  explorer.config,explorer._objects())
        if reason is not None:
            raise RuntimeError('search_height_recovery_unsafe: '+str(reason))
        vehicle.waypoint_control_state=dict(plan_status='clear',status='height_recovery_fixed_reference',
            target_ned=anchor.tolist(),command_ned=reference.tolist(),speed_limit=speed)
        vehicle.send_position(reference.copy(),yaw)
        last_send=now
        vehicle.wait(min(1./rate,max(.001,retry_end-explorer.clock())))


def restore_search_height(explorer):
    current=explorer.vehicle.get_position().copy()
    tolerance=min(RECOVERY_START_METRES,explorer.vehicle.config.guided_z_tolerance)
    if getattr(getattr(explorer,'_guard',None),'_recovering_height',False) is True:
        tolerance=min(tolerance,RECOVERY_ARRIVAL_METRES)
    if abs(current[2]-explorer.altitude)<=tolerance:
        return
    previous=explorer._motion_progress
    explorer._motion_progress=None
    started=explorer.clock()
    end=min(explorer.deadline,started+explorer.config.leg_timeout)
    anchor=current.copy();anchor[2]=explorer.altitude
    progress=[abs(current[2]-explorer.altitude),started]
    commanding=[False]
    tracking_command=[False]
    source=getattr(explorer,'global_map',None)
    revision=getattr(source,'revision',None)

    def check():
        explorer._check_health()
        if getattr(source,'revision',None)!=revision:
            raise RuntimeError('search_height_recovery_map_frame_changed')
        point=explorer.vehicle.get_position()
        error=abs(point[2]-explorer.altitude)
        reason=('height_offset_exceeds_limit' if error>MAX_RECOVERY_METRES else
                vertical_rejection(explorer.local_map.execution_snapshot,point,anchor,
                                   explorer.config,explorer._objects()))
        if reason is not None:
            raise RuntimeError('search_height_recovery_unsafe: '+str(reason))
        if explorer.clock()>=end:
            raise RuntimeError('search_height_recovery_timeout')
        control=getattr(explorer.vehicle,'waypoint_control_state',None)
        command=np.asarray(control.get('command_ned',[]),float) if isinstance(control,dict) else np.empty(0)
        if (commanding[0] and not tracking_command[0] and isinstance(control,dict)
                and control.get('plan_status')=='clear' and command.shape==(3,)
                and abs(command[2]-anchor[2])<=.01):
            tracking_command[0]=True
            progress[:]=[error,explorer.clock()]
        if tracking_command[0] and progress[0]-error>=.01:
            progress[:]=[error,explorer.clock()]
        if tracking_command[0] and error>RECOVERY_ARRIVAL_METRES and explorer.clock()-progress[1]>=explorer.exploration_config.progress_timeout:
            failure=RuntimeError('search_height_recovery_no_vertical_progress')
            failure.flight_context=_tracking_evidence(explorer)
            raise failure

    try:
        explorer.vehicle.hover()
        check()
        while np.linalg.norm(explorer.vehicle.get_velocity())>.05:
            check()
            explorer.vehicle.wait(.05)
        current=explorer.vehicle.get_position().copy()
        anchor[:2]=current[:2]
        check()
        nav=SimpleNamespace(local_planner=explorer.local_planner,
            local_map=explorer.local_map,config=explorer.config,objects_provider=explorer._objects,
            _check_health=check)
        explorer._event('SEARCH_HEIGHT_RECOVERY',current_ned=current.tolist(),target_ned=anchor.tolist())
        progress[:]=[abs(current[2]-explorer.altitude),explorer.clock()]
        commanding[0]=True
        try:
            explorer.vehicle.move_waypoint_guided(anchor,face_direction=False,
                local_planner=HeightRecoveryGuard(nav,anchor),xy_tolerance=.05,
                z_tolerance=min(tolerance,RECOVERY_ARRIVAL_METRES),
                timeout=max(.01,end-explorer.clock()))
        except RuntimeError as failure:
            if str(failure)!='search_height_recovery_no_vertical_progress':
                raise
            first_failure=dict(reason=str(failure),evidence=getattr(failure,'flight_context',None))
            # The waypoint API already holds on error. Cancel its stale command
            # watchdog before the single separately checked position retry.
            commanding[0]=tracking_command[0]=False
            explorer.vehicle.hover()
            try:
                _fixed_reference_recovery(explorer,anchor,check,end)
            except RuntimeError as retry_error:
                context=getattr(retry_error,'flight_context',None) or _tracking_evidence(explorer)
                retry_error.flight_context=dict(context,first_attempt=first_failure,
                                                recovery_method='fixed_position_reference_retry')
                raise
        check()
        if abs(explorer.vehicle.get_position()[2]-explorer.altitude)>min(tolerance,RECOVERY_ARRIVAL_METRES):
            raise RuntimeError('search_height_recovery_not_reached')
    except RuntimeError as error:
        context=getattr(error,'flight_context',None) or _tracking_evidence(explorer)
        error.flight_context=dict(context,height_target_ned=anchor.tolist(),
            actual_position_ned=explorer.vehicle.get_position().tolist(),
            recovery_elapsed_seconds=explorer.clock()-started)
        raise
    except TimeoutError as error:
        raise RuntimeError('search_height_recovery_timeout') from error
    finally:
        explorer.vehicle.hover()
        explorer._motion_progress=((explorer.vehicle.get_position().copy(),explorer.clock())
                                   if previous is not None else None)


def try_rebase_search_height(explorer,error):
    """One bounded re-projection at measured stable height; never alters raw maps."""
    permitted={'search_height_recovery_no_vertical_progress','search_height_recovery_timeout',
               'search_height_recovery_not_reached','search_height_recovery_stalled'}
    if (str(error) not in permitted or getattr(explorer,'_height_rebase_count',0)>=1
            or explorer.frontiers.graph is None):
        return False
    previous=explorer._motion_progress
    foreground=explorer._foreground_graph
    explorer._motion_progress=None
    explorer._foreground_graph=True
    old_altitude=explorer.altitude
    revision=getattr(explorer.global_map,'revision',None)
    end=min(explorer.deadline,explorer.clock()+3.)
    samples=[]
    committed=False
    try:
        explorer.vehicle.hover()
        explorer._stop_moving_graph()
        while explorer.clock()<end and len(samples)<11:
            explorer._check_health()
            position=explorer.vehicle.get_position().copy()
            if (getattr(explorer.global_map,'revision',None)!=revision
                    or not np.isfinite(position).all()
                    or abs(position[2]-old_altitude)>.20
                    or np.linalg.norm(explorer.vehicle.get_velocity())>.05):
                return False
            samples.append(position)
            explorer.vehicle.wait(.1)
        if len(samples)<11:
            return False
        points=np.asarray(samples)
        if np.ptp(points[:,2])>.02 or np.max(np.linalg.norm(points[:,:2]-points[-1,:2],axis=1))>.05:
            return False
        position=explorer.vehicle.get_position().copy()
        if (abs(position[2]-old_altitude)>.20 or abs(position[2]-points[-1,2])>.02
                or np.linalg.norm(explorer.vehicle.get_velocity())>.05):
            return False
        if vertical_rejection(explorer.local_map.execution_snapshot,position,position,
                              explorer.config,explorer._objects()) is not None:
            return False
        new_altitude=float(position[2])
        explorer.altitude=new_altitude
        grid=explorer._grid()
        if grid.cell(position) not in grid.free:
            explorer.altitude=old_altitude
            return False
        explorer._refresh(grid,position)
        if (getattr(explorer.global_map,'revision',None)!=revision
                or explorer.frontiers.epoch is None
                or abs(float(explorer.frontiers.epoch[1])-new_altitude)>1e-6):
            explorer.altitude=old_altitude
            raise RuntimeError('search_height_rebase_graph_invalid')
        explorer._height_rebase_count=getattr(explorer,'_height_rebase_count',0)+1
        explorer.memory.flight_altitude=new_altitude
        explorer.frontiers.active_key=None
        explorer.failed_frontiers.clear()
        committed=True
        explorer._event('SEARCH_HEIGHT_PLANE_REBASED',old_altitude_ned=old_altitude,
            new_altitude_ned=new_altitude,stable_samples=len(samples),
            trigger=str(error),tracking=getattr(error,'flight_context',None))
        return True
    finally:
        if not committed:
            explorer.altitude=old_altitude
        explorer.vehicle.hover()
        explorer._foreground_graph=foreground
        explorer._motion_progress=((explorer.vehicle.get_position().copy(),explorer.clock())
                                   if previous is not None else None)
