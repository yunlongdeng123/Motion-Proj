"""Reuse the existing workbench renderer in a separate native result catalogue."""
from pathlib import Path
import shutil
import json
import html as html_module

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parents[1]
OUT=WORKSPACE/'deliverables/research/hugsim_native_bridge_20261207'
OLD=WORKSPACE/'_remote/driving_bev_pre_gpu_20261206/web'


def replace(source,old,new):
    assert source.count(old)==1,(old[:60],source.count(old))
    return source.replace(old,new)


def results_panel():
    path=ROOT/'native_analysis.json'
    if not path.exists():return ''
    data=json.loads(path.read_text());groups=[('原生公开场景',lambda r:r['scene']=='scene-0383' and r.get('control_variant','official')=='official'),
        ('scene-065：相同原生规则，切换渲染输入',lambda r:r['scene']=='scene-065' and r.get('control_variant','official')=='official'),
        ('坐标修正诊断：单独记录',lambda r:r.get('control_variant')=='tangent_heading')]
    blocks=[]
    for title,keep in groups:
        rows=[]
        for r in data['formal']:
            if not keep(r):continue
            values=[r['scene'],r['renderer'].upper(),r['variant'],f"{r['duration_s']:.2f}s",'碰撞' if r['reason']=='collision' else '路线偏离' if r['reason']=='route_deviation' else r['reason'],f"{r['official_score']['hdscore']:.4f}",f"{r['mean_plan_0p5s_receding_horizon_error_m']:.3f}m"]
            rows.append('<tr>'+''.join('<td>'+html_module.escape(v)+'</td>' for v in values)+'</tr>')
        blocks.append('<details><summary>'+title+'</summary><table><tr><th>场景</th><th>渲染</th><th>条件</th><th>时长</th><th>终止</th><th>HD-Score</th><th>0.5s轨迹差</th></tr>'+''.join(rows)+'</table></details>')
    return '''<section><h2>本轮结果</h2><p>已建立 4 个原样官方基准回合、4 个 scene-065 同规则场景对照，另列 5 个控制坐标诊断。所有正式回合仍以碰撞或路线偏离结束。</p><p>scene-065 固定同一套 HUGSIM 碰撞场景、原生交通与评分，只切换 HUGSIM / 原始 S1 10K 渲染；A9 删除同步退出原生对象与 S1 车辆、遮挡及阴影。正式记录均没有人为时间截断。</p><p>原生接口的直行参考朝向实测偏差 90°。修正后，公开 easy 的 HD-Score 0.1392→0.3170；scene-065 的 0.5 秒滚动轨迹差仍约 2.5 米，下一步优先核查控制参考点、时间步与状态坐标。</p><p><a href="native_control_audit.json">控制坐标证据</a> · <a href="native_analysis.json">完整结果</a> · <a href="perception_recovery_summary.json">真实识别补采与规划重放</a> · <a href="contact_source_audit.json">碰撞点来源</a></p></section>'''+''.join(blocks)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'viewer_data').exists():shutil.copytree(ROOT/'viewer_data',OUT,dirs_exist_ok=True)
    shutil.copy2(OLD/'style.css',OUT/'style.css')
    js=(OLD/'viewer.js').read_text(encoding='utf-8')
    js=replace(js,"const kinds={","const kinds={hugsim_control_diagnostic:'控制坐标修正诊断',hugsim_control_engineering:'坐标诊断接线短程',hugsim_scene065_bridge:'scene-065 接入原生引擎',hugsim_bridge_engineering:'scene-065 接线短程',hugsim_native_closed_loop:'HUGSIM 原生完整闭环',hugsim_native_engineering:'HUGSIM 原生工程短程',")
    js=replace(js,"const egoCenter=[f.ego[0]+1.458*Math.cos(f.ego[2]),f.ego[1]+1.458*Math.sin(f.ego[2]),f.ego[2]];vehicle(egoCenter,[5.224,2.05],",
        "const geometry=c.ego_geometry||{dimensions:[5.224,2.05],center_offset:[1.458,0]},offset=geometry.center_offset;const egoCenter=[f.ego[0]+offset[0]*Math.cos(f.ego[2])-offset[1]*Math.sin(f.ego[2]),f.ego[1]+offset[0]*Math.sin(f.ego[2])+offset[1]*Math.cos(f.ego[2]),f.ego[2]];vehicle(egoCenter,geometry.dimensions,")
    js=replace(js,"geo(map?.candidate_corridor,'#293143');geo(map?.known_corridor,'#263a3d');",
        "geo(map?.candidate_corridor,'#293143');geo(map?.known_corridor,'#263a3d');ctx.fillStyle='#294844';for(const xy of map?.surface_points||[]){const q=p(...xy);ctx.fillRect(q[0]-1,q[1]-1,2,2)}")
    js=replace(js,"line([d.origin||f.ego,...d.plan],col.plan,2,[7,4]);",
        "line([d.origin||f.ego,...d.plan],col.plan,2,[7,4]);if($('scoredPlan').checked&&d.official_scored_plan)line(d.official_scored_plan,'#ef9c6b',1.5,[3,3]);if($('calibratedPlan').checked&&d.model_plan_calibrated)line(d.model_plan_calibrated,'#68cbe9',1.8,[2,3]);")
    js=replace(js,"(obj[5]?' · IDM':' · 标注回放')","(obj[5]?' · '+(c.actor_behavior||'IDM'):' · 标注回放')")
    js=replace(js,"0.5s 计划执行差","0.5s 滚动轨迹差")
    js=replace(js,"c.comparison_group===entry.comparison_group&&c.id!==entry.id","c.comparison_group===entry.comparison_group&&c.kind===entry.kind&&c.id!==entry.id")
    js=replace(js,"['future','labels','detections']","['future','labels','detections','scoredPlan','calibratedPlan']")
    js=replace(js,"const list=options(),initial=","const list=options(),initial=list.find(c=>c.kind==='hugsim_scene065_bridge'&&c.title.includes('S1 / native'))||list.find(c=>c.kind==='hugsim_native_closed_loop')||")
    js=replace(js,"$('caseB').value=compare?.id||'';","$('caseB').value=C.find(c=>c.comparison_group===initial.comparison_group&&c.kind===initial.kind&&c.id!==initial.id)?.id||'';")
    js=replace(js,"const phases={","const phases={DELIVERED:'原生基准与场景接入已交付',CPU_VALIDATION:'结果已取回 · CPU 验收中',GPU_NATIVE_SMOKE:'HUGSIM 原生 GPU smoke',GPU_NATIVE_FORMAL:'HUGSIM 原生正式回合',CPU_DELIVERY_AND_UPSTREAM_BRIDGE:'原生完成 · 上游适配与交付',")
    (OUT/'viewer.js').write_text(js,encoding='utf-8')
    html=(OLD/'index.html').read_text(encoding='utf-8')
    html=html.replace('驾驶闭环 · 轨迹工作台','HUGSIM 原生 · 轨迹工作台').replace('scene-065 · 米制坐标 · 计划与执行 · 交通响应 · 碰撞证据','scene-0383 原生基准 / scene-065 场景接入 · UniAD / iLQR / 碰撞 / 评分')
    html=html.replace('CPU 已验收 · UniAD 识别已采集','原生基准执行中')
    html=html.replace('<option value="vad">VAD</option><option value="ltf">LTF</option><option value="scripted_ego">规则自车</option>','')
    html=html.replace('<option>CAM_FRONT_RIGHT</option></select><span id="cameraMeta"','<option>CAM_FRONT_RIGHT</option><option>CAM_BACK</option><option>CAM_BACK_LEFT</option><option>CAM_BACK_RIGHT</option></select><span id="cameraMeta"')
    html=html.replace('<section class="controls">',results_panel()+'<section class="controls">')
    start=html.index('<label>范围');end=html.index('<label>模型',start)
    html=html[:start]+'<label>范围<select id="scope"><option value="all">全部</option><option value="hugsim_native_closed_loop">原生公开基准</option><option value="hugsim_scene065_bridge">scene-065 同规则对照</option><option value="hugsim_control_diagnostic">控制坐标修正诊断</option><option value="hugsim_native_engineering">原生工程短程</option><option value="hugsim_bridge_engineering">scene-065 接线短程</option><option value="hugsim_control_engineering">坐标诊断短程</option></select></label>\n'+html[end:]
    html=html.replace('<label><input id="future"','<label><input id="scoredPlan" type="checkbox">评分所用计划</label><label><input id="calibratedPlan" type="checkbox">模型计划标定投影</label><label><input id="future"')
    html=html.replace('原模型计划</span>','原生控制参考计划</span>')
    html=html.replace('可达计划</span>','模型计划标定投影</span><span style="--c:#ef9c6b">官方评分计划</span>')
    html=html.replace('道路边线</span>','参考路线 / 道路表面支撑</span>')
    start=html.index('<details><summary>版本比较指标与来源')
    html=html[:start]+'''<details><summary>评分、来源与执行记录</summary><div id="metrics"></div><p><a href="status.json">执行状态</a> · <a href="native_smoke_pass.json">GPU smoke</a> · <a href="formal_summary.json">原生完整结果</a> · <a href="provenance.json">逐回合来源</a> · <a href="../driving_bev_pre_gpu_20261206/index.html">自定义 36 回合工作台</a></p></details>
<details open><summary>组件与数据流</summary><svg viewBox="0 0 1100 180" role="img" aria-label="上游场景接入HUGSIM原生仿真，与UniAD形成反馈闭环，保存轨迹与碰撞证据供工作台分析"><defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#80b8ec"/></marker></defs><g fill="#25384f" stroke="#6588ad"><rect x="5" y="15" width="190" height="70" rx="7"/><rect x="235" y="15" width="245" height="70" rx="7"/><rect x="525" y="15" width="155" height="70" rx="7"/><rect x="725" y="15" width="170" height="70" rx="7"/><rect x="935" y="15" width="160" height="70" rx="7"/></g><g fill="#e4edf8" text-anchor="middle" font-size="16"><text x="100" y="43">官方场景 / 我们的场景</text><text x="100" y="68">几何、相机、车辆</text><text x="357" y="43">HUGSIM 原生仿真</text><text x="357" y="68">iLQR、交通、碰撞、评分</text><text x="602" y="43">UniAD</text><text x="602" y="68">官方输入与计划</text><text x="810" y="43">原始输出</text><text x="810" y="68">轨迹、录像、接触</text><text x="1015" y="43">轨迹工作台</text><text x="1015" y="68">计划 / 实际 / 识别</text></g><g stroke="#80b8ec" stroke-width="2" fill="none" marker-end="url(#arr)"><path d="M195 50H230"/><path d="M480 40H520"/><path d="M600 85V120H355V90"/><path d="M680 50H720"/><path d="M895 50H930"/></g><g fill="#a1b3c9" font-size="13"><text x="485" y="27">相机</text><text x="430" y="114">计划反馈</text><text x="205" y="160">自定义 36 回合单列；只在同一套原生规则下比较场景输入变化。</text></g></svg></details>
<section><h2>原生口径</h2><p>自车 3.0×1.6 米；步长 0.25 秒。背景碰撞：车体内有效语义高斯点数严格超过 100；车辆碰撞：平面矩形相交。黄色为输入时刻的原生控制参考；蓝色为真实相机 / LiDAR 标定投影的模型计划；橙色保留官方评分的步后锚定。道路支撑来自原生 ground.ply，虚线为参考路线。</p><p>完整回合使用官方终止规则；工程短程单独列出。客户端兼容改动仅移除失效的旧显示代码，模型、解析、FIFO 与原生仿真源码保留。</p><p><a href="https://github.com/hyzhou404/HUGSIM">HUGSIM 官方代码</a> · <a href="https://github.com/hyzhou404/UniAD_SIM">UniAD 官方适配</a></p></section>
<details><summary>同场景轨迹图</summary><img src="trajectory_comparison.png" alt="HUGSIM与S1在原生控制和坐标修正诊断下的真实轨迹及触发碰撞的对象、点" style="width:100%;height:auto"></details>
<section><h2>接口能力与下一步</h2><p>已完成：真实三前视标定转换、当前自车机位渲染、原生交通姿态写回 S1 车体与阴影、A9 删除、原生接触点溯源、计划与实际运动及真实识别回放。</p><p>下一步先对齐控制参考点、求解器 0.5 秒离散与环境 0.25 秒推进，以及官方输入状态约定。上游接口还需独立提供可信地面、占用、语义与实体几何；物理几何替换应在共享场景对照之后逐项验收。当前 scene-065 使用原生 ConstantPlanner，交通干预响应证据见单列的自定义 36 回合。</p></section>
<footer>空格播放，← / → 单步；滚轮缩放，拖动平移。<p>免责声明：公开场景无 HD 地图道路边界，地表支撑不能作为边界真值；scene-065 共用 HUGSIM 碰撞几何，未据此验收 S1 自身占用或道路语义。单场景单次结果与当前控制偏差不足以判断整体模型或上游方案优劣。坐标修正分支不是原样官方成绩。</p></footer>
</main><script src="catalog.js"></script><script src="maps.js"></script><script src="queue_live.js"></script><script src="viewer.js"></script></body></html>'''
    (OUT/'index.html').write_text(html,encoding='utf-8')
    status=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {'phase':'GPU_NATIVE_SMOKE'}
    (OUT/'queue_live.js').write_text('window.DRIVING_QUEUE='+json.dumps({'state.json':status})+';',encoding='utf-8')
    for name in ['status.json','native_smoke_pass.json','formal_summary.json','native_analysis.json','native_control_audit.json','contact_source_audit.json','perception_recovery_summary.json','inference_ledger.json','scene065_adapter_contract.json','git_receipt.json','local_acceptance.json']:
        if (ROOT/name).exists():shutil.copy2(ROOT/name,OUT/name)
    print(OUT)


if __name__=='__main__':main()
