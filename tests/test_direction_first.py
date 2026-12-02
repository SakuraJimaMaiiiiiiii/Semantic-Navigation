from types import SimpleNamespace as NS
from exploration_wildos.search_guidance import direction_first
from exploration_wildos.task_scoring import ObservationScorer


def manager():
    def evidence(alignment,gain):
        return dict(expires_at=30.,strength=.7,supporting_frames=3,evidence_strength=.8,
                    alignment=alignment,target_observation_fraction=.5 if gain else 0.,
                    target_observation_gain_m2=gain)
    return NS(task_scorer=ObservationScorer(),_priority_cell_area=1.,scores={
        'global':dict(score=10.,novel_frontier_cells=100,selection_cost_m=1.,bearing_sources=[evidence(-1.,0.)]),
        'near':dict(score=1.1,novel_frontier_cells=1,selection_cost_m=1.,bearing_sources=[evidence(.9,1.)]),
        'far':dict(score=2.2,novel_frontier_cells=5,selection_cost_m=10.,bearing_sources=[evidence(.9,4.)])})


def test_reliable_direction_group_beats_unrelated_high_global_score():
    m=manager()
    choices,state=direction_first(m,['global','far','near'],0.)
    assert choices==['near','far']
    assert state['active'] and state['eligible_count']==2
    assert m.scores['global']['score']==10.  # excluded despite a larger global gain
    assert m.scores['near']['direction_search_utility']>m.scores['far']['direction_search_utility']


def test_weak_direction_or_zero_bonus_preserves_original_safe_order():
    m=manager()
    for value in m.scores.values():
        for evidence in value['bearing_sources']:
            evidence.update(supporting_frames=1,evidence_strength=.6)
    choices,state=direction_first(m,['global','far','near'],0.)
    assert choices==['global','far','near'] and not state['active']
    assert state['reason']=='weak_or_no_direction_evidence'
    m.task_scorer.weight=0.
    assert direction_first(m,['global','near'],0.)[0]==['global','near']


def test_occluded_or_no_observation_direction_falls_back_without_inventing_nodes():
    m=manager()
    for value in m.scores.values():
        for evidence in value['bearing_sources']:
            evidence.update(target_observation_gain_m2=0.,target_observation_fraction=0.)
    choices,state=direction_first(m,['global','near'],0.)
    assert choices==['global','near']
    assert state['reason']=='no_visible_safe_direction_frontier'
    assert direction_first(m,[],0.)[0]==[]


def test_high_confidence_single_frame_can_trigger_direction_first():
    m=manager()
    for value in m.scores.values():
        for evidence in value['bearing_sources']:
            evidence.update(supporting_frames=1,evidence_strength=.9,strength=.45)
    assert direction_first(m,['global','near'],0.)[0]==['near']
    assert not direction_first(m,['global','near'],21.)[1]['active']


def test_real_graph_choices_are_subset_of_certified_candidates():
    from test_search_entry_isolation import prepared
    from test_directional_pheromones import snapshot
    from navigation.target import SemanticTargetRequest
    m,g,current,baseline=prepared()
    m.task_scorer=ObservationScorer()
    m.task_clock=lambda:0.
    m.task_scorer.observe_bearings(snapshot(),SemanticTargetRequest(class_name='vehicle',color='red'),0.)
    choices,_,_=m.update(g,current,current,0.,set())
    assert {key for key,_ in choices}<={key for key,_ in baseline}
    assert m.diagnostics['all_safe_candidate_count']==len(baseline)
    for key,_ in choices:
        assert all(g.segment_free(a,b) for a,b in zip(m.paths[key],m.paths[key][1:]))
    if m.diagnostics['direction_filter']['active']:
        assert all(m.scores[key]['direction_group_eligible'] for key,_ in choices)
        view=m.select(choices)
        assert m.priority_snapshot['selected']==f'nav:{view.key[0]}'
