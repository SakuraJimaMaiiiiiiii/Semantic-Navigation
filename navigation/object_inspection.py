"""Shared focus and visibility geometry for the active inspection planner."""
import numpy as np


class ObjectInspectionMemory:
    # Keep this import path for the original WildOS source's geometry calls.

    @staticmethod
    def focus(record):
        bounds = record['bbox_3d']
        centers = [(np.asarray(bounds['min'])+bounds['max'])/2]
        targets = record.get('connection_targets', [])
        if targets:
            fragment = max(targets, key=lambda t: t['last_seen'])
            centers.append((np.asarray(fragment['min'])+fragment['max'])/2)
        return np.mean(centers, axis=0)

    @staticmethod
    def _visible(grid, point, bounds):
        low, high = np.asarray(bounds['min']), np.asarray(bounds['max'])
        center = (low+high)/2
        delta = center[:2]-point[:2]
        distance = np.linalg.norm(delta)
        if distance <= 1e-9:
            return False
        for t in np.arange(0, distance, grid.resolution/2):
            p = point.copy()
            p[:2] += delta*t/distance
            if np.all(p[:2] >= low[:2]) and np.all(p[:2] <= high[:2]):
                return True
            if grid.cell(p) not in grid.known or grid.cell(p) in grid.occupied:
                return False
        return True
