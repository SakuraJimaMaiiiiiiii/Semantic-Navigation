"""Search-only diagnostic policy and conservative certificate reuse."""
import numpy as np
from planner.local_avoidance_planner import LocalPlan
from .mission import _FlightGuard


class SearchFlightGuard(_FlightGuard):
    def _height_needs_recovery(self, current, grid):
        from exploration_wildos.search_policy import (HEIGHT_RECOVERY_START_METRES,
                                                       HEIGHT_RECOVERY_ARRIVAL_METRES)
        # Small drift may continue only when the actual swept body is certified
        # by the normal execution checks. Preserve voxel-scale and hysteresis caps.
        threshold = min(HEIGHT_RECOVERY_START_METRES, .25*grid.resolution)
        if self._recovering_height:
            threshold = min(HEIGHT_RECOVERY_ARRIVAL_METRES, .15*grid.resolution)
        return abs(current[2]-grid.altitude) > threshold

    def _current_certificate(self, certificate):
        """BBox churn may retain an old conservative grid, never a changed frame.

        Fresh local body/depth, braking and height checks still run in the base
        guard. New vehicle geometry is checked below for both motion and braking.
        """
        if certificate is None:
            return certificate
        source = self.navigator.global_map
        # Only the explicit planning-map wrapper uses (raw_revision, geometry).
        from exploration_wildos.vehicle_motion import VehiclePlanningMap
        if not isinstance(source, VehiclePlanningMap):
            return certificate
        revision, planned = source.revision, certificate[1]
        if (isinstance(planned, tuple) and len(planned) == 2
                and revision != planned and revision[0] == planned[0]):
            self.certificate_reuses = getattr(self, 'certificate_reuses', 0)+1
            return (certificate[0], revision, *certificate[2:])
        return certificate

    def revalidate_plan(self, plan, current, *, certificate=None):
        active_certificate = self._current_certificate(certificate)
        checked = super().revalidate_plan(plan, current,
                                         certificate=active_certificate)
        if not checked.can_move:
            return checked
        braking = self._braking_evidence(current)
        if (braking is not None and braking['speed_mps'] >= .05
                and checked.status != 'height_recovery' and active_certificate is not None):
            from .route import execution_segment_free
            snapshot = self.navigator.local_map.execution_snapshot
            grid = active_certificate[0]
            if (snapshot is None or grid is None or not execution_segment_free(snapshot, current,
                    braking['braking_endpoint_ned'], self.navigator.config, grid)):
                self._execution_rejection = dict(reason='latest_local_braking_corridor_blocked', **braking)
                return LocalPlan('braking_corridor_blocked', None, np.empty((0, 3)), 0.)
        source = self.navigator.global_map
        from exploration_wildos.vehicle_motion import VehiclePlanningMap
        if isinstance(source, VehiclePlanningMap):
            from exploration_wildos.vehicle_constraints import expanded_boxes, segment_hits_vehicle
            endpoints = [checked.local_target_ned]
            if braking is not None:
                endpoints.append(braking['braking_endpoint_ned'])
            for identity, low, high in expanded_boxes(source.objects(), self.navigator.config):
                if any(segment_hits_vehicle(current, endpoint, low, high) for endpoint in endpoints):
                    self._execution_rejection = dict(reason='observed_vehicle_motion_or_braking',vehicle=identity)
                    return LocalPlan('semantic_vehicle_blocked', None, np.empty((0, 3)), 0.)
        return checked

    def retarget_clear_plan(self, plan, current, target, certificate):
        return super().retarget_clear_plan(plan, current, target,
                                           self._current_certificate(certificate))

    def capture_failure(self,status,detail=None,terminal=False,waypoint_number=None):
        if status=='map_revision_changed' and not terminal:
            # notify_execution already records LOCAL_EXECUTION. This transient
            # certificate expiry should not consume the failure snapshot budget.
            return
        return super().capture_failure(status,detail,terminal,waypoint_number)
