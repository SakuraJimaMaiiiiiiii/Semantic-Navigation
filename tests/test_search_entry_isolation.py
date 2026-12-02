"""The original global explorer stays at the tuned Git baseline."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from test_wildos_live_explore import grid, manager
from exploration_wildos import explore as original
from exploration_wildos import search_explore as search
from config.exploration_config import FrontierExplorationConfig
from config.semantic_navigation_config import SemanticNavigationConfig
from navigation.scene_memory import SceneMemory


def prepared():
    baseline = manager()
    m = search.GraphFrontiers(baseline.config, options=baseline.options)
    g, current = grid(), np.array([0., 0., -1.5])
    m.refresh(g, current, frame_key='test-px4')
    choices, _, _ = m.update(g, current, current, 0., set())
    return m, g, current, choices


def make_explorer(tmp_path):
    e = search.GraphExplorer(vehicle=Mock(), perception=Mock(), local_map=Mock(),
        global_map=SimpleNamespace(revision=0), local_planner=Mock(config=Mock()),
        request=None, config=SemanticNavigationConfig(), output_path=tmp_path/'report.json',
        exploration_config=FrontierExplorationConfig(),
        memory=SceneMemory('test', [0, 0, 0], 0., FrontierExplorationConfig()))
    e.clock = lambda: 1.
    e._check_health = Mock()
    e._check_maps = Mock()
    e._hold_for_planning = Mock()
    e.vehicle.get_position.return_value = np.array([0., 0., -1.5])
    e.vehicle.get_euler.return_value = np.zeros(3)
    return e


def test_entry_classes_are_separate():
    from navigation.frontier_explorer import FrontierExplorer
    from navigation.search_frontier_explorer import FrontierExplorer as SearchFrontierExplorer
    from exploration_wildos.target_navigation import GraphTargetNavigator
    from exploration_wildos.search_target_navigation import GraphTargetNavigator as SearchNavigator
    assert original.GraphExplorer is not search.GraphExplorer
    assert original.GraphExplorer.__bases__ == (FrontierExplorer,)
    assert search.GraphExplorer.__bases__ == (SearchFrontierExplorer,)
    assert original.GraphExplorationSession.navigator_type is GraphTargetNavigator
    assert search.GraphExplorationSession.navigator_type is SearchNavigator
    assert not hasattr(original.GraphExplorer, '_task_step')


def test_original_cli_rejects_search_parameters():
    original.parse_config([])
    with pytest.raises(SystemExit):
        original.parse_config(['--target', 'unused.json'])
    config, args = search.parse_config([], include_perception=True)
    assert args.target_request is None  # main sends the scene before prompting


def test_original_files_match_git_head():
    root = Path(__file__).resolve().parents[1]
    for name in ('run_wildos_explore.py', 'exploration_wildos/explore.py',
                 'exploration_wildos/target_navigation.py', 'navigation/frontier_explorer.py',
                 'navigation/visual_verification.py', 'tests/test_saved_visual_verification.py'):
        expected = subprocess.check_output(['git', 'show', 'HEAD:'+name], cwd=root)
        # Git checkout may use CRLF; compare actual source contents.
        assert (root/name).read_text(encoding='utf-8') == expected.decode('utf-8').replace('\r\n', '\n')


def test_search_verification_follows_merge_alias():
    from test_saved_visual_verification import setup
    from navigation.search_visual_verification import verify_saved_target
    nav, record, goal, _ = setup(period=1.)
    nav._verification_candidates = lambda f,c: [dict(record, runtime_instance_id='vehicle_02',
        merged_from=['vehicle_01'], last_seen=f.timestamp)]
    assert verify_saved_target(nav, record, goal)['runtime_instance_id'] == 'vehicle_02'
