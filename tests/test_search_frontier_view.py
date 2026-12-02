import json
import urllib.request
from test_search_entry_isolation import prepared
from exploration_wildos.search_frontier_view import (
    priority_state,priority_svg,add_priority_page,SearchLiveMapServer,CLIENT)


def selected():
    m,g,current,choices=prepared()
    view=m.select(choices)
    return m,view


def test_real_selected_frontier_has_double_ring_and_score_details():
    m,view=selected()
    state=priority_state(m)
    assert state['selected']==f'nav:{view.key[0]}'
    svg=priority_svg(state)
    assert '#facc15' in svg and '#713f12' in svg
    assert 'data-priority-node="'+state['selected']+'"' in svg
    page='<html><section class="map-panel" id="graph-panel"><header></header><svg><g></g></svg></section></html>'
    page=add_priority_page(page,state)
    assert 'data-search-priority-panel' in page
    assert '方向信息素' in page and '基础分' in page
    assert 'searchPriorityInitial=' in page


def test_arrival_deleted_node_and_epoch_changes_remove_stale_selection():
    m,view=selected()
    original=m.epoch_number
    m.epoch_number+=1
    assert not priority_state(m)['candidates']
    m.epoch_number=original
    m.graph['nodes']=[n for n in m.graph['nodes'] if n['stable_id']!=f'nav:{view.key[0]}']
    assert not priority_state(m)['candidates']
    m.record_visit(view)
    assert priority_state(m)['selected'] is None


def test_selected_node_outside_top_five_is_still_highlighted():
    m,g,current,choices=prepared()
    assert len(choices)>5
    view=m.select([choices[-1]])
    state=priority_state(m)
    assert state['selected']==f'nav:{view.key[0]}'
    assert len(state['candidates'])<=5
    assert any(item['stable_id']==state['selected'] for item in state['candidates'])


def test_live_priority_changes_without_graph_version_change_and_preserves_navigation(tmp_path):
    m,view=selected()
    path=tmp_path/'map.html';path.write_text('<html></html>',encoding='utf-8')
    server=SearchLiveMapServer(path)
    try:
        state=priority_state(m)
        server.priority(state)
        server.navigation({'phase':'正在接近','target_id':'vehicle_01'})
        data=json.load(urllib.request.urlopen(server.url.replace('map.html','live.json?since=-1')))
        assert data['navigation']['frontier_priority']['selected']==state['selected']
        assert data['navigation']['target_id']=='vehicle_01'
        server.priority(dict(selected=None,candidates=[]))
        data=json.load(urllib.request.urlopen(server.url.replace('map.html','live.json?since=-1')))
        assert data['navigation']['frontier_priority']['selected'] is None
        assert data['navigation']['target_id']=='vehicle_01'
        server.priority(state)
        server.publish(m.adapter,m.graph,m.validation,1)
        server.future.result(timeout=15)
        assert server.navigation_snapshot()['frontier_priority']['selected']==state['selected']
    finally:
        server.close()


def test_html_payload_cannot_close_script_tag():
    m,view=selected()
    state=priority_state(m)
    state['candidates'][0]['reason']='</script><script>bad()</script>'
    page=add_priority_page('<html><section class="map-panel" id="graph-panel"><header></header><svg><g></g></svg></section></html>',state)
    assert '\\u003c/script>' in page
    assert '<script>bad()' not in page


def test_client_javascript_replaces_old_highlights_and_table(tmp_path):
    import shutil,subprocess
    import pytest
    node=shutil.which('node')
    if node is None:pytest.skip('Node unavailable')
    m,view=selected();state=priority_state(m)
    prefix=r'''
const assert=require('assert');
class Element {
 constructor(){this.attrs={};this.children=[];this.style={};this.textContent='';}
 setAttribute(k,v){this.attrs[k]=String(v);}
 append(e){e.parent=this;this.children.push(e);}
 remove(){this.parent.children=this.parent.children.filter(e=>e!==this);}
 cloneNode(){const e=new Element();e.attrs={...this.attrs};return e;}
 querySelectorAll(){return this.children.filter(e=>Object.hasOwn(e.attrs,'data-search-frontier-priority'));}
 replaceChildren(){this.children=[];}
 insertRow(){const e=new Element();this.append(e);return e;}
 insertCell(){const e=new Element();this.append(e);return e;}
 get rows(){return this.children;}
}
const group=new Element(), table=new Element(), caption=new Element();
const panel={querySelector:selector=>selector==='svg'?{firstElementChild:group}:selector.includes('caption')?caption:table};
global.document={readyState:'complete',getElementById:()=>panel,createElementNS:()=>new Element(),createElement:()=>new Element()};
global.window={drawNavigation:()=>{}};
'''
    suffix='\nconst state='+json.dumps(state)+';\n'+r'''
window.drawNavigation(group,{frontier_priority:state});
assert.equal(group.children.length,1);
assert(group.children[0].children.some(e=>e.attrs.stroke==='#facc15'));
assert.equal(table.children.length,state.candidates.length+1);
window.drawNavigation(group,{frontier_priority:{selected:null,candidates:[]}});
assert.equal(group.children.length,1);
assert.equal(group.children[0].children.length,0);
assert.equal(table.children.length,1);
'''
    script=tmp_path/'priority.cjs';script.write_text(prefix+CLIENT+suffix,encoding='utf-8')
    completed=subprocess.run([node,str(script)],capture_output=True,text=True,timeout=15)
    assert completed.returncode==0,completed.stderr
