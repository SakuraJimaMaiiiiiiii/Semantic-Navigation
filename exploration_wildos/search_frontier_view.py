"""Read-only search frontier priorities, independent of vehicle target colours."""
import copy
import html
import json
from .live_map import LiveMapServer


def priority_state(manager):
    source=getattr(manager,'priority_snapshot',None) or {}
    nodes={n['stable_id']:n for n in (manager.graph or {}).get('nodes',[])}
    result=copy.deepcopy(source)
    if source.get('graph_epoch')!=manager.epoch_number:
        return dict(selected=None,candidates=[],phase='awaiting_scoring')
    result['candidates']=[dict(item,position_ned=nodes[item['stable_id']]['position_ned'])
                          for item in source.get('candidates',[]) if item['stable_id'] in nodes]
    if result.get('selected') not in nodes:
        if source.get('selected'):
            return dict(selected=None,candidates=[],phase='awaiting_scoring')
        result['selected']=None
    candidates=result['candidates']
    selected=next((item for item in candidates if item['stable_id']==result.get('selected')),None)
    result['candidates']=candidates[:5]
    if selected and selected not in result['candidates']:
        result['candidates']=candidates[:4]+[selected]
    return result


def priority_svg(state):
    parts=['<g data-search-frontier-priority="" pointer-events="none">']
    for item in state.get('candidates',[])[:5]:
        selected=item['stable_id']==state.get('selected')
        x,y=item['position_ned'][:2]
        tip=(f"前沿 #{item['rank']} {item['stable_id']} · 总分 {item['score']:.4f} · "
             f"基础分 {item['base_score']:.4f} · 方向信息素 +{item['directional_bonus']:.1%} · "
             f"语义加成 +{item['semantic_bonus']:.1%} · {item['reason']}")
        tip+=f" · ORB 外观信息素 +{item.get('appearance_bonus',0.):.1%}"
        if item.get('language_similarity') is not None:
            tip+=f" · CLIP 余弦 {item['language_similarity']:.3f} · 待复核物体 {item['language_target_id']}"
        parts.append(f'<circle data-priority-node="{html.escape(item["stable_id"],quote=True)}" '
            f'cx="{x}" cy="{y}" r="{.48 if selected else .30}" fill="none" '
            f'stroke="{"#facc15" if selected else "#f97316"}" stroke-width="{.13 if selected else .07}">'
            f'<title>{html.escape(tip)}</title></circle>')
        if selected:
            parts.append(f'<circle cx="{x}" cy="{y}" r=".61" fill="none" stroke="#713f12" stroke-width=".05"/>')
    parts.append('</g>')
    return ''.join(parts)


def caption(state):
    selected=state.get('selected')
    ranked=state.get('candidates',[])
    first=next((item for item in ranked if item['stable_id']==selected),ranked[0] if ranked else None)
    if first is None:
        return '前沿优先级：等待下一次安全候选评分。黄色双环＝当前执行前沿；橙环＝高分候选。'
    filtering=state.get('direction_filter',{})
    group=(f"方向优先组 {filtering.get('eligible_count',0)} 个 · " if filtering.get('active') else '')
    if filtering.get('observation_only'):group='待确认线索：沿安全前沿补看 · '
    if filtering.get('reason')=='no_visible_safe_direction_frontier':
        group='目标方向暂无可见且安全的前沿，回退普通探索 · '
    elif filtering.get('reason')=='weak_or_no_direction_evidence':
        group='可靠方向线索不足，使用普通探索 · '
    utility=first.get('direction_search_utility')
    extra=f' · 方向推进分 {utility:.4f}' if utility is not None else ''
    extra+=f" · ORB 外观信息素 +{first.get('appearance_bonus',0.):.1%}"
    if first.get('language_similarity') is not None:
        extra+=f" · CLIP 余弦 {first['language_similarity']:.3f} · 语义观察收益 {first['language_observation_gain_m2']:.2f} m²"
    if filtering.get('reason') == 'language_object_observation':
        group='物体语义记忆：安全观察候选，尚未确认目标 · '
    distance=first.get('target_distance_m')
    progress=first.get('target_progress_m',first.get('target_direction_progress_m'))
    if progress is None:
        progress=first.get('target_direction_progress_m')
    if distance is not None:
        extra+=f' · 距目标估计位置 {distance:.2f} m'
    if progress is not None:
        extra+=f' · 向目标推进 {progress:+.2f} m'
    mode=filtering.get('mode') or (state.get('target_ranking') or {}).get('mode')
    if mode in ('safe_observation_detour','safe_target_detour'):
        group='暂无可直接推进前沿，沿安全前沿绕行补看 · '
    return (f"{group}前沿优先级：{'当前执行' if selected else '推荐'} {first['stable_id']} · "
            f"总分 {first['score']:.4f} · 基础分 {first['base_score']:.4f} · "
            f"方向信息素 +{first['directional_bonus']:.1%} · 语义加成 +{first['semantic_bonus']:.1%} · {first['reason']} · "
            f"预计目标向新观测 {first.get('target_observation_gain_m2',0.):.2f} m²{extra}。"
            '黄色双环＝当前执行前沿；橙环＝高分候选（排名见表）。')


def add_priority_page(page,state):
    marker='<section class="map-panel" id="graph-panel">'
    if marker not in page:
        return page
    start=page.index(marker)
    head,tail=page[:start],page[start:]
    tail=tail.replace('</g></svg>',priority_svg(state)+'</g></svg>',1)
    table='<div data-search-priority-panel=""><p data-search-priority-caption="">'+html.escape(caption(state))+'</p><div style="overflow:auto"><table data-search-priority-table=""></table></div></div>'
    tail=tail.replace('</header>',table+'</header>',1)
    payload=json.dumps(state,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    style='<style>[data-search-priority-panel]{background:#fffbeb;border:1px solid #facc15;border-radius:8px;padding:8px 12px;margin-top:10px}[data-search-priority-caption]{font-weight:600;margin:4px 0 8px}[data-search-priority-table]{border-collapse:collapse;width:100%;font-size:13px}[data-search-priority-table] th,[data-search-priority-table] td{padding:5px 9px;text-align:left;border-bottom:1px solid #e5e7eb;white-space:nowrap}</style>'
    return (head+tail).replace('</html>',style+'<script>'+CLIENT+'\nwindow.searchPriorityInitial='+payload+';</script></html>')


class SearchLiveMapServer(LiveMapServer):
    def priority(self,state):
        with self.lock:
            navigation=copy.deepcopy(self.payload.get('navigation') or {})
            navigation['frontier_priority']=copy.deepcopy(state)
            self.payload['navigation']=navigation

    def navigation(self,state):
        with self.lock:
            priority=(self.payload.get('navigation') or {}).get('frontier_priority',{})
            self.payload['navigation']=dict(copy.deepcopy(state),frontier_priority=copy.deepcopy(priority))


CLIENT = r'''
(() => {
 function drawPriority(group,state){
  group.querySelectorAll('[data-search-frontier-priority]').forEach(e=>e.remove());
  const ns='http://www.w3.org/2000/svg',layer=document.createElementNS(ns,'g');
  layer.setAttribute('data-search-frontier-priority','');layer.setAttribute('pointer-events','none');
  const candidates=(state&&state.candidates)||[],selected=state&&state.selected;
  candidates.slice(0,5).forEach(item=>{
   const active=item.stable_id===selected,p=item.position_ned;
   const circle=document.createElementNS(ns,'circle');
   Object.entries({cx:p[0],cy:p[1],r:active ? .48 : .30,fill:'none',stroke:active?'#facc15':'#f97316','stroke-width':active ? .13 : .07,'data-priority-node':item.stable_id}).forEach(([k,v])=>circle.setAttribute(k,v));
   if(active){const outer=circle.cloneNode();outer.setAttribute('r','.61');outer.setAttribute('stroke','#713f12');outer.setAttribute('stroke-width','.05');layer.append(outer);}
   layer.append(circle);
  });
  group.append(layer);
  const panel=document.getElementById('graph-panel');if(!panel)return;
  const caption=panel.querySelector('[data-search-priority-caption]'),table=panel.querySelector('[data-search-priority-table]');
  const focus=candidates.find(n=>n.stable_id===selected)||candidates[0];
  if(caption)caption.textContent=focus?`前沿优先级：${selected?'当前执行':'推荐'} ${focus.stable_id} · 总分 ${focus.score.toFixed(4)} · 基础分 ${focus.base_score.toFixed(4)} · 方向信息素 +${(focus.directional_bonus*100).toFixed(1)}% · 语义加成 +${(focus.semantic_bonus*100).toFixed(1)}%。黄色双环＝当前执行前沿；橙环＝高分候选。`:'前沿优先级：等待下一次安全候选评分。';
  if(table){table.replaceChildren();const row=table.insertRow();['排名','前沿节点','基础分','方向信息素','加权分','补图代价','选择原因'].forEach(v=>{const th=document.createElement('th');th.textContent=v;row.append(th);});candidates.slice(0,5).forEach(item=>{const row=table.insertRow();if(item.stable_id===selected)row.style.background='#fef08a';[item.rank,item.stable_id,item.base_score.toFixed(4),`+${(item.directional_bonus*100).toFixed(1)}%`,item.score.toFixed(4),item.target_expansion_cost==null?'—':item.target_expansion_cost.toFixed(2),item.reason].forEach(v=>{row.insertCell().textContent=v;});});}
  if(caption&&focus)caption.textContent+=` · 预计目标向新观测 ${(focus.target_observation_gain_m2||0).toFixed(2)} m²`;
  if(caption&&state&&state.direction_filter&&state.direction_filter.active)caption.textContent=(state.direction_filter.observation_only?'待确认线索：沿安全前沿补看 · ':`方向优先组 ${state.direction_filter.eligible_count} 个 · `)+caption.textContent;
  if(caption&&state&&state.direction_filter&&!state.direction_filter.active){const reason=state.direction_filter.reason;if(reason==='no_visible_safe_direction_frontier')caption.textContent='目标方向暂无可见且安全的前沿，回退普通探索 · '+caption.textContent;if(reason==='weak_or_no_direction_evidence')caption.textContent='可靠方向线索不足，使用普通探索 · '+caption.textContent;}
  if(table&&table.rows&&table.rows.length){const th=document.createElement('th');th.textContent='方向推进分';table.rows[0].append(th);candidates.slice(0,5).forEach((item,i)=>{table.rows[i+1].insertCell().textContent=item.direction_search_utility==null?'—':item.direction_search_utility.toFixed(4);});}
  if(table&&table.rows&&table.rows.length){const th=document.createElement('th');th.textContent='ORB 外观信息素';table.rows[0].append(th);candidates.slice(0,5).forEach((item,i)=>{table.rows[i+1].insertCell().textContent=`+${((item.appearance_bonus||0)*100).toFixed(1)}%`;});}
  if(table&&table.rows&&table.rows.length){['距目标估计位置(m)','向目标推进(m)','偏离线索射线(m)'].forEach(label=>{const th=document.createElement('th');th.textContent=label;table.rows[0].append(th);});candidates.slice(0,5).forEach((item,i)=>{const progress=item.target_progress_m==null?item.target_direction_progress_m:item.target_progress_m;[item.target_distance_m,progress,item.target_lateral_offset_m].forEach(v=>{table.rows[i+1].insertCell().textContent=v==null?'—':v.toFixed(2);});});}
  if(caption&&focus){const progress=focus.target_progress_m==null?focus.target_direction_progress_m:focus.target_progress_m;if(focus.target_distance_m!=null)caption.textContent+=` · 距目标估计位置 ${focus.target_distance_m.toFixed(2)} m`;if(progress!=null)caption.textContent+=` · 向目标推进 ${progress.toFixed(2)} m`;const mode=state.direction_filter&&state.direction_filter.mode||state.target_ranking&&state.target_ranking.mode;if(mode==='safe_observation_detour'||mode==='safe_target_detour')caption.textContent='暂无可直接推进前沿，沿安全前沿绕行补看 · '+caption.textContent;}
  if(table&&table.rows&&table.rows.length){['CLIP余弦','语义观察收益(m²)'].forEach(label=>{const th=document.createElement('th');th.textContent=label;table.rows[0].append(th);});candidates.slice(0,5).forEach((item,i)=>{[item.language_similarity,item.language_observation_gain_m2].forEach(v=>{table.rows[i+1].insertCell().textContent=v==null?'—':v.toFixed(3);});});}
  if(caption&&focus&&focus.language_similarity!=null)caption.textContent+=` · CLIP余弦 ${focus.language_similarity.toFixed(3)}`;
  if(caption&&state.direction_filter&&state.direction_filter.reason==='language_object_observation')caption.textContent='物体语义记忆：安全观察候选，尚未确认目标 · '+caption.textContent;
 }
 function install(){
  const panel=document.getElementById('graph-panel');if(panel&&window.searchPriorityInitial)drawPriority(panel.querySelector('svg').firstElementChild,window.searchPriorityInitial);
  const original=window.drawNavigation;
  if(original&&!original.searchPriorityWrapped){const wrapped=function(group,state){original(group,state);drawPriority(group,state&&state.frontier_priority);};wrapped.searchPriorityWrapped=true;window.drawNavigation=wrapped;}
 }
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',install,{once:true});else install();
})();
'''
