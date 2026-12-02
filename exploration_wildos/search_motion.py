"""Search-only route reuse and preparation. This module never commands flight."""
import copy
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from navigation.route import execution_segment_free
from .search_policy import FLOW_TURN_DEGREES, FLOW_HEIGHT_METRES


def straight_continuation(grid, current, vertex, following, snapshot, config):
    """Only flow across a shallow, level bend with a fresh swept-body check."""
    points = np.asarray([current, vertex, following], dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all() or snapshot is None:
        return False
    if np.max(np.abs(points[:, 2]-grid.altitude)) > FLOW_HEIGHT_METRES:
        return False
    incoming, outgoing = np.diff(points[:, :2], axis=0)
    lengths = np.linalg.norm([incoming, outgoing], axis=1)
    if np.min(lengths) < 1e-6:
        return False
    cosine = np.dot(incoming, outgoing)/np.prod(lengths)
    if cosine < math.cos(math.radians(FLOW_TURN_DEGREES)):
        return False
    return (grid.segment_free(vertex, following)
            and execution_segment_free(snapshot, current, following, config, grid))


def reusable_route(manager, grid, current, goal, stable_id, points, chain):
    """Reuse only surviving graph edges and a newly certified entry chord."""
    if manager.graph is None or points is None or not chain:
        return None
    nodes = {node['stable_id']: node for node in manager.graph['nodes']}
    if (chain[-1] != stable_id or any(key not in nodes for key in chain)
            or not np.allclose(nodes[stable_id]['position_ned'], goal, rtol=0, atol=1e-7)):
        return None
    if len(points) != len(chain)+1:
        return None
    for point, key in zip(points[1:], chain):
        if not np.allclose(point, nodes[key]['position_ned'], rtol=0, atol=1e-7):
            return None
    links = {frozenset((manager.graph['nodes'][edge['source']]['stable_id'],
                        manager.graph['nodes'][edge['target']]['stable_id']))
             for edge in manager.graph['edges']}
    if any(frozenset(pair) not in links for pair in zip(chain, chain[1:])):
        return None
    # Skip reached vertices only, preserving all remaining graph corners.
    result = [np.asarray(current).copy(), *[np.asarray(p).copy() for p in points[1:]]]
    used_chain = list(chain)
    while (len(result) > 2 and np.linalg.norm(result[1]-current) <= grid.config.arrival_tolerance
           and grid.segment_free(current, result[2])):
        result.pop(1)
        used_chain.pop(0)
    if (np.linalg.norm(result[1]-current) > manager.options.edge_radius
            or not all(grid.segment_free(a, b) for a, b in zip(result, result[1:]))):
        return None
    manager.last_route = dict(target=stable_id, node_path=used_chain,
        length_m=float(np.linalg.norm(np.diff(result, axis=0), axis=1).sum()),
        points_ned=[point.tolist() for point in result], epoch=manager.epoch_number,
        preparation='reused_after_live_validation')
    return result


class RoutePreparation:
    """One bounded pending solve, private snapshots, and no flight-thread wait."""
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='SearchRoute')
        self.future = None
        self.key = None

    def submit(self, key, manager, grid, current, goal, stable_id):
        if self.future is not None and not self.future.done():
            return False
        if self.key == key:
            return False
        frozen = copy.copy(manager)
        frozen.graph = copy.deepcopy(manager.graph)
        frozen.travel_memory = copy.deepcopy(manager.travel_memory)
        frozen_grid = copy.copy(grid)
        for name in ('known', 'free', 'occupied'):
            setattr(frozen_grid, name, set(getattr(grid, name)))
        self.key = key
        self.future = self.executor.submit(self._prepare, frozen, frozen_grid,
            np.asarray(current).copy(), np.asarray(goal).copy(), stable_id)
        return True

    @staticmethod
    def _prepare(manager, grid, current, goal, stable_id):
        points = manager.route(grid, current, goal, stable_id)
        return points, None if manager.last_route is None else manager.last_route['node_path']

    def ready(self, key):
        if self.key != key or self.future is None or not self.future.done():
            return None
        try:
            return self.future.result()
        except Exception:
            # Speculation is optional; foreground held planning remains authoritative.
            return None

    def close(self):
        if self.future is not None:
            self.future.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)
