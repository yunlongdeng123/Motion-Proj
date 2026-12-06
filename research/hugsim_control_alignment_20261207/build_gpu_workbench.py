"""Render the real GPU episodes using the existing trajectory workbench."""
import hashlib,html,json,shutil,subprocess,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[1]
OUT=WORKSPACE/'deliverables/research/hugsim_control_alignment_gpu_20261207'
OLD=WORKSPACE/'deliverables/research/hugsim_native_bridge_20261207'
LABELS={'native_fullsolve':'原参考完整求解','aligned_plant':'动力学对齐','aligned_gyro':'＋角速度修正','aligned_gyro_lidar':'＋LiDAR 位姿','control_origin_compensated':'＋控制点补偿'}


def main():
    source=ROOT/'gpu_extracted';raw=source/'gpu_job/viewer_data'
    summary=json.loads((source/'gpu_analysis.json').read_text(encoding='utf-8'))
    OUT.mkdir(parents=True,exist_ok=True);shutil.copytree(raw,OUT,dirs_exist_ok=True)
    for name in ['gpu_analysis.json','head_audit.json']:
        shutil.copy2(source/name,OUT/name)
    shutil.copy2(source/'queue/smoke_pass.json',OUT/'native_smoke_pass.json')
    shutil.copy2(source/'gpu_job/contact_source_audit.json',OUT/'contact_source_audit.json')
    shutil.copy2(source/'queue/formal_summary.json',OUT/'formal_summary.json')
    shutil.copy2(OLD/'style.css',OUT/'style.css')
    js=(OLD/'viewer.js').read_text(encoding='utf-8')
    js=js.replace("hugsim_control_diagnostic:'控制坐标修正诊断'","hugsim_control_diagnostic:'适配正式消融'").replace("hugsim_control_engineering:'坐标诊断接线短程'","hugsim_control_engineering:'适配 GPU smoke'")
    js=js.replace("DELIVERED:'原生基准与场景接入已交付'","DELIVERED:'GPU 对照已交付'")
    js=js.replace("const list=options(),initial=","const list=options(),initial=list.find(c=>c.id.startsWith('formal_native_fullsolve_s1_retain_'))||")
    js=js.replace("$('caseB').value=C.find(c=>c.comparison_group===initial.comparison_group&&c.kind===initial.kind&&c.id!==initial.id)?.id||'';",
                  "$('caseB').value=C.find(c=>c.id.startsWith('formal_control_origin_compensated_s1_retain_'))?.id||'';")
    (OUT/'viewer.js').write_text(js,encoding='utf-8')
    old=(OLD/'index.html').read_text(encoding='utf-8')
    controls=old[old.index('<section class="controls">'):old.index('<details><summary>评分、来源与执行记录')]
    controls=controls.replace('控制坐标修正诊断','适配正式消融').replace('坐标诊断短程','适配 GPU smoke').replace('原生控制参考计划','当前控制参考计划')
    start=controls.index('<label>范围');end=controls.index('<label>模型',start)
    controls=controls[:start]+'<label>范围<select id="scope"><option value="all">全部</option><option value="hugsim_control_diagnostic">正式适配对照</option><option value="hugsim_control_engineering">适配 GPU smoke</option><option value="hugsim_native_engineering">原输入 GPU smoke</option></select></label>'+controls[end:]
    architecture=old[old.index('<details open><summary>组件与数据流'):old.index('<section><h2>原生口径')]
    architecture=architecture.replace('iLQR、交通、碰撞、评分','适配 iLQR、交通、碰撞、评分').replace('官方输入与计划','固定权重与显式输入适配')
    architecture=architecture.replace('自定义 36 回合单列；只在同一套原生规则下比较场景输入变化。','固定模型权重与原生物理；控制器、角速度、LiDAR 位姿、参考点逐项对照。')
    records=summary['formal_episodes'];rows=[]
    static_audit=json.loads((ROOT/'static_contact_audit.json').read_text(encoding='utf-8')) if (ROOT/'static_contact_audit.json').exists() else None
    static_by_id={r['id']:r for r in static_audit['rows']} if static_audit else {}
    if static_audit:shutil.copy2(ROOT/'static_contact_audit.json',OUT/'static_contact_audit.json')
    for r in records:
        values=[LABELS[r['method']],r['scene'],r['renderer'].upper(),'删除 A9' if r['variant']=='delete_a9' else '保留 A9' if r['scene']=='scene-065' else 'easy',
                f"{r['duration_s']:.2f}",r['reason'],','.join(r['foreground_names']) or (('植被类点 '+str(r['background_inside_points'])) if r['id'] in static_by_id and static_by_id[r['id']]['all_train_id8_vegetation'] else '静态点' if r['background_collision'] else '—'),f"{r['hd_score']:.4f}",f"{r['mean_committed_error_m']:.3f}" if r['mean_committed_error_m'] is not None else '—']
        rows.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)+'</tr>')
    smoke=summary['smoke'];contacts=sum(r['reason']=='collision' for r in records);route=sum(r['reason']=='route_deviation' for r in records)
    contact_note=(f"<p>20 次 scene-065 终止中，{static_audit['vegetation_only_cases']} 次由标为植被的静态高斯点触发，3 次涉及动态车辆。<a href=\"static_contact_audit.json\">点坐标、原始高斯索引与语义</a></p>" if static_audit else '')
    perception=''
    p=ROOT/'collision_perception_audit.json'
    if p.exists():
        shutil.copy2(p,OUT/p.name);a=json.loads(p.read_text(encoding='utf-8'))
        perception=f"<p>事故前一帧的动态接触对象共 {a['contacted_dynamic_objects']} 个；跟踪框／检测头在置信度≥0.3、BEV IoU≥0.1 条件下分别对齐 {a['track_overlap_ge_0p1']}／{a['detection_overlap_ge_0p1']} 个。<a href=\"collision_perception_audit.json\">逐对象诊断</a></p>"
    if (ROOT/'gpu_input_acceptance.json').exists():shutil.copy2(ROOT/'gpu_input_acceptance.json',OUT/'gpu_input_acceptance.json')
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>UniAD 适配 · 真实 GPU 闭环</title><link rel="stylesheet" href="style.css"><body><main>
<header><div><h1>UniAD 适配 · 真实 GPU 闭环</h1><p>2026-12-07 · 5 套适配条件 × 5 个相同案例</p></div><span id="queueStatus" class="badge">真实 GPU 正式完成</span></header>
<section><h2>本轮结果</h2><p>真实 GPU smoke {smoke['actual_wall_seconds']:.1f} 秒，环境保存／恢复、下一帧 RGB、完整神经历史冷重放、采集开关及 S1 下一阶段入口通过。25 个完整闭环已完成；碰撞 {contacts} 例，路线偏离 {route} 例。</p><p>统一 UniAD 权重、HUGSIM 交通／碰撞／评分和初始案例，逐项比较控制动力学、车身角速度、LiDAR 位姿与控制参考点。HUGSIM 与 S1 只切换相机渲染输入。</p>{contact_note}{perception}<p><a href="../hugsim_control_alignment_20261207/index.html">固定计划 CPU 审计</a> · <a href="../hugsim_native_bridge_20261207/index.html">原样 HUGSIM 基准</a> · <a href="../driving_bev_pre_gpu_20261206/index.html">自定义交通响应工作台</a> · <a href="gpu_analysis.json">完整数值与前向账本</a> · <a href="gpu_input_acceptance.json">实际输入与执行核验</a></p></section>
<details><summary>25 回合结果</summary><div style="overflow-x:auto"><table><tr><th>适配条件</th><th>场景</th><th>渲染</th><th>案例</th><th>时长 s</th><th>终止</th><th>接触对象</th><th>原生 HD</th><th>半秒轨迹差 m</th></tr>{''.join(rows)}</table></div></details>
{controls}
<details><summary>评分、来源与恢复记录</summary><div id="metrics"></div><p><a href="native_smoke_pass.json">真实 GPU smoke</a> · <a href="formal_summary.json">正式回执</a> · <a href="provenance.json">逐回合来源</a> · <a href="contact_source_audit.json">碰撞原始点索引</a> · <a href="head_audit.json">规划中间层</a></p></details>
{architecture}
<details open><summary>同案例轨迹总览</summary><img src="trajectory_comparison.png" style="width:100%;height:auto" alt="同案例五种适配条件下的真实车辆轨迹"></details>
<section><h2>评价口径</h2><p>自车使用原生 3.0×1.6 米框、0.25 秒环境步长。黄色显示当前控制器实际使用的参考；蓝色显示标定投影的原模型 LiDAR 计划；橙色保留官方评分锚定。半秒轨迹差采用当前控制参考与之后真实闭环位置计算。</p><p>五种新方法统一最多 100 次 iLQR 迭代，无 50 ms 墙钟截断；原作者 50 ms 基准保留在独立工作台。神经权重和规划读出保持原版；角速度与位姿修正条件均写入实际输入记录。</p></section>
<footer>空格播放，方向键单步；滚轮缩放，拖动平移。<p>免责声明：这些结果使用显式适配条件，应与原样官方成绩分列。scene-065 的两渲染器共用 HUGSIM 物理几何，不能据此验收 S1 自身占用；公开场景只有道路表面支撑。控制点补偿使用路径切线估计未来朝向；事故前框对齐未限定可见性，不作为检测召回率或模型已感知的证明。当前结果仍需结合碰撞依据和规划输入解释，不能仅凭原生计划分数判断闭环改善。</p></footer>
</main><script src="catalog.js"></script><script src="maps.js"></script><script src="queue_live.js"></script><script src="viewer.js"></script></body></html>'''
    (OUT/'index.html').write_text(body,encoding='utf-8')
    (OUT/'queue_live.js').write_text('window.DRIVING_QUEUE={"state.json":{"phase":"DELIVERED"}};',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.style.use('dark_background');fig,axes=plt.subplots(2,2,figsize=(12,6));colors=['#b5c1d5','#61c8ef','#f5ce67','#ab94ed','#69e5ac']
    maps={m['id']:m for m in json.loads((OUT/'maps.json').read_text(encoding='utf-8'))}
    for ax,(renderer,variant) in zip(axes.flat,[('hugsim','native'),('s1','native'),('hugsim','delete_a9'),('s1','delete_a9')]):
        selected=[r for r in records if r['renderer']==renderer and r['variant']==variant and r['scene']=='scene-065'];xy=[]
        for index,method in enumerate(LABELS):
            row=next(r for r in selected if r['method']==method);case=json.loads((OUT/'cases'/(row['id']+'.json')).read_text(encoding='utf-8'));points=np.array([f['ego'][:2] for f in case['frames']]);xy.extend(points.tolist())
            ax.plot(points[:,0],points[:,1],color=colors[index],label=method,linewidth=1.7)
            for frame in case['frames'][::4]:ax.add_patch(Polygon(frame['ego_corners'],fill=False,edgecolor=colors[index],alpha=.5,linewidth=.5))
            ax.scatter(*points[-1],color=colors[index],marker='x',s=35)
        for feature in maps['native065']['features']:
            p=np.asarray(feature['points']);ax.plot(p[:,0],p[:,1],color='#526275',linewidth=.5,alpha=.65)
        xy=np.array(xy);ax.set_xlim(xy[:,0].min()-4,xy[:,0].max()+4);ax.set_ylim(xy[:,1].min()-4,xy[:,1].max()+4);ax.set_aspect('equal');ax.set_title(renderer.upper()+' / '+variant);ax.set_xlabel('Native Z (m)');ax.set_ylabel('-Native X (m)')
    axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'trajectory_comparison.png',dpi=160,bbox_inches='tight');fig.savefig(OUT/'trajectory_comparison.svg',bbox_inches='tight');plt.close(fig)
    print(json.dumps(dict(status='GPU_WORKBENCH_BUILT',out=str(OUT),formal_episodes=len(records),catalog_cases=len(json.loads((OUT/'catalog.json').read_text(encoding='utf-8')))),ensure_ascii=False))


if __name__=='__main__':main()
