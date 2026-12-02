"""Language-guided observations on existing certified WildOS graph nodes only."""
import math
from types import SimpleNamespace

import numpy as np

from navigation.frontier_geometry import Viewpoint, visible_unknown


def opportunity(grid, point, hint, fov):
    record = hint['record']
    low, high = (np.asarray(record['bbox_3d'][k], float) for k in ('min', 'max'))
    center = np.asarray(record['position_world'], float)
    delta = center[:2] - point[:2]
    distance = float(np.linalg.norm(delta))
    if distance < grid.config.standoff_distance or distance < 1e-6:
        return None
    # Aim at the object; a conservative horizontal footprint test rejects views
    # too close to contain it. These are observation estimates, not confirmations.
    extent = float(np.linalg.norm(high[:2]-low[:2]))
    if 2*math.atan2(extent/2, distance) > math.radians(fov):
        return None
    # Check the ray up to the inflated object's near surface, not through its
    # occupied interior. Unknown rays may motivate observation, never traversal.
    margin = grid.config.clearance_radius + grid.resolution
    a, b = low[:2]-margin, high[:2]+margin
    count = max(2, int(math.ceil(distance/(grid.resolution*.25))))
    for t in np.linspace(0., 1., count):
        sample = point[:2] + t*delta
        if np.all(sample >= a) and np.all(sample <= b):
            break
        if grid.cell(sample) in grid.occupied:
            return None
    vector = np.asarray(point)-center
    length = float(np.linalg.norm(vector))
    direction = vector/max(length, 1e-8)
    references = hint['reference_views']
    angular = min((1.-float(direction @ np.asarray(v['direction'])) for v in references), default=1.)
    nearest = min((v['range'] for v in references), default=length)
    closer = max(0., 1.-length/max(nearest, 1e-8))
    novelty = max(min(1., angular/.3), min(1., 2*closer))
    if novelty < .1:
        return None
    gain = max(grid.resolution**2, float(np.prod(np.maximum(high[:2]-low[:2], grid.resolution))))
    gain *= novelty / math.sqrt(max(1, hint['views']))
    return dict(target_id=record['runtime_instance_id'], similarity=hint['similarity'],
                margin=hint['margin'], strength=hint['strength'], gain=gain,
                yaw=math.atan2(delta[1], delta[0]), distance=distance)


def route_times(path, yaw, final_yaw, motion_config):
    length, rotation = 0., 0.
    for a, b in zip(path, path[1:]):
        delta = np.asarray(b)[:2]-np.asarray(a)[:2]
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-6:
            continue
        heading = math.atan2(delta[1], delta[0])
        rotation += abs(math.atan2(math.sin(heading-yaw), math.cos(heading-yaw)))
        yaw = heading
        length += distance
    rotation += abs(math.atan2(math.sin(final_yaw-yaw), math.cos(final_yaw-yaw)))
    return length/motion_config.guided_max_forward_speed, rotation/motion_config.guided_max_yaw_rate


def augment(manager, grid, current, origin, yaw, excluded, routes):
    """Re-score frontiers; fill missing viewpoints from reachable graph nodes."""
    scorer = manager.task_scorer
    if scorer is None or scorer.weight <= 0:
        return []
    hints = scorer.language_hints
    candidates = []
    for hint in hints:
        identity = hint['record']['runtime_instance_id']
        if sum(v['target_id'] == identity for v in manager.semantic_visits) >= 3:
            continue  # Finite observation budget; uncertain semantics cannot orbit forever.
        nodes = sorted(manager.graph['nodes'], key=lambda n: (
            np.linalg.norm(np.asarray(n['position_ned'])[:2]-hint['record']['position_world'][:2]), n['id']))
        for node in nodes[:48]:
            if node['stable_id'] not in routes:
                continue
            point = np.asarray(node['position_ned'], float)
            key = (int(node['stable_id'].split(':')[1]), *grid.cell(point))
            if (key in excluded or grid.cell(point) not in grid.free
                    or np.linalg.norm(point[:2]-current[:2]) <= grid.config.arrival_tolerance
                    or np.linalg.norm(point[:2]-origin[:2]) > manager.config.max_radius
                    or np.linalg.norm(point[:2]-hint['record']['position_world'][:2]) > 2*manager.config.information_radius
                    or any(v['target_id'] == identity and np.linalg.norm(point[:2]-v['point'][:2])
                           <= manager.config.viewpoint_spacing for v in manager.semantic_visits)):
                continue
            value = opportunity(grid, point, hint, manager.config.camera_fov_degrees)
            if value is None:
                continue
            distance, path, chain = routes[node['stable_id']]
            if not all(grid.segment_free(a, b) for a, b in zip(path, path[1:])):
                continue
            repeated = manager.travel_memory.reused_distance(path)
            turn = manager.travel_memory.turn_cost(path, yaw)
            travel_seconds, turn_seconds = route_times(path, yaw, value['yaw'], manager.motion_config)
            cost = distance + manager.travel_memory.repeat_weight*repeated + turn
            visible = visible_unknown(grid, grid.cell(point), value['yaw'],
                manager.config.information_radius, manager.config.camera_fov_degrees)
            if key in manager.candidates:
                unknown = manager.candidates[key].visible_unknown & visible
                base = manager.scores[key].get('base_score', manager.scores[key]['score'])
            else:
                unknown = manager.travel_memory.novel_cells(point, value['yaw'], visible)
                base = len(unknown)*grid.resolution**2/(1.+cost)
            seconds = travel_seconds+turn_seconds+manager.travel_memory.repeat_weight*repeated/manager.motion_config.guided_max_forward_speed
            utility = (len(unknown)*grid.resolution**2 + scorer.weight*value['strength']*value['gain'])/(1.+seconds)
            candidates.append((utility, key, value, point, distance, path, chain, unknown, base, cost,
                               repeated, turn, travel_seconds, turn_seconds))
    selected, positions, per_object = [], [], {}
    for row in sorted(candidates, key=lambda row: (-row[0], row[1], row[2]['target_id'])):
        (utility, key, value, point, distance, path, chain, unknown, base, cost,
         repeated, turn, travel_seconds, turn_seconds) = row
        identity = value['target_id']
        if (key in selected or per_object.get(identity, 0) >= 2
                or any(np.linalg.norm(point[:2]-p[:2]) < max(grid.resolution, grid.config.arrival_tolerance*2)
                       for p in positions)):
            continue
        if key not in manager.candidates:
            manager.clusters.append(SimpleNamespace(id=key[0]))
        manager.candidates[key] = Viewpoint(key, point, value['yaw'], distance, frozenset(unknown), utility)
        manager.paths[key], manager.path_chains[key] = path, chain
        details = manager.scores.setdefault(key, {})
        details.update(score=utility, base_score=base, graph_distance_m=distance,
            frontier_cells=len(unknown), novel_frontier_cells=len(unknown),
            repeated_distance_m=repeated, turn_cost_m=turn, selection_cost_m=cost,
            visit_count=0, semantic_bonus=0., directional_bonus=0.,
            language_similarity=value['similarity'], language_margin=value['margin'],
            language_target_id=identity, language_observation_gain_m2=value['gain'],
            language_observation_only=True, direction_search_utility=utility,
            expected_travel_seconds=travel_seconds, expected_turn_seconds=turn_seconds,
            target_distance_m=value['distance'], scoring_reason='language_object_observation')
        selected.append(key); positions.append(point); per_object[identity] = per_object.get(identity, 0)+1
        if len(selected) >= 8:
            break
    return selected
