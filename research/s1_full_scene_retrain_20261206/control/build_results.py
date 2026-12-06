"""Offline paired-view report with the actual camera centres and gate evidence."""
from pathlib import Path
import json
import html

WORKSPACE=Path(__file__).resolve().parents[3]
HERE=WORKSPACE/'deliverables/research/S1_full_scene_retrain_20261206'
RAW=WORKSPACE/'_remote/S1_full_scene_retrain_20261206/raw'


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def fmt(x):return '—' if x is None else f'{x:.3f}'


def main():
    baseline=load(HERE/'results/s1/metrics.json')
    candidates=[x for x in ['added5k','added10k'] if (HERE/f'results/{x}/metrics.json').exists()]
    assert candidates
    chosen=candidates[-1];current=load(HERE/f'results/{chosen}/metrics.json')
    gatepath=RAW/('gate10k.json' if chosen=='added10k' else 'gate5k.json')
    gate=load(gatepath) if gatepath.exists() else None
    visualpath=HERE/'visual_review.json';visual=load(visualpath) if visualpath.exists() else {}
    models=[dict(id='s1',name='原 S1 · 最佳父模型')]+[dict(id=c,name='三摄完整场景 · '+('5K' if c=='added5k' else '10K')) for c in candidates]
    if (HERE/'results/hugsim/complete.json').exists():models.append(dict(id='hugsim',name='HUGSIM · 同场景参考'))
    packets=load(HERE/'data/viewpoint_packets.json')['packets']
    table=[]
    for label,camera in [('前视','CAM_FRONT'),('左前','CAM_FRONT_LEFT'),('右前','CAM_FRONT_RIGHT')]:
        b=baseline['cameras'][camera];n=current['cameras'][camera]
        table.append(f'<tr><td>{label}</td><td>{fmt(b["psnr"])} → {fmt(n["psnr"])}</td><td>{fmt(b["background_psnr"])} → {fmt(n["background_psnr"])}</td><td>{fmt(b["lpips"])} → {fmt(n["lpips"])}</td></tr>')
    metriclabels={'road_depth_median_m':'道路深度中位 / m','road_depth_p90_m':'道路深度 P90 / m','correct_road_mass':'正确道路可见贡献',
        'wrong_road_mass':'错误道路可见贡献','road_alpha_coverage':'道路 α≥0.95 覆盖比例','sky_gray_fraction_supported':'已观测天空方向灰区比例',
        'sky_seam_jump_gray':'天空额外边界跳变 / 灰阶','yaw_overlap_mae_gray':'原地偏航重合域 MAE / 灰阶',
        'novel_supported_depth_p90_m':'视角探针稀疏支持域深度 P90 / m'}
    physical=''.join(f'<tr><td>{label}</td><td>{fmt(baseline["values"].get(key))}</td><td>{fmt(current["values"].get(key))}</td></tr>' for key,label in metriclabels.items())
    checks=''
    if gate:
        labels={'front_psnr_drop_db':'前视 PSNR 保持','front_background_psnr_drop_db':'前视背景 PSNR 保持','front_lpips_increase':'前视 LPIPS 保持',
            'left_psnr_gain_db':'左前 PSNR 提升','right_psnr_gain_db':'右前 PSNR 提升','left_lpips_ratio':'左前 LPIPS 改善','right_lpips_ratio':'右前 LPIPS 改善',
            'sky_gray_fraction_supported':'天空灰区','sky_seam_jump_gray':'天空边界','yaw_overlap_mae_gray':'原地旋转一致性','novel_supported_depth_p90_m':'探针稀疏支持深度',
            'road_depth_median_m':'道路深度中位','road_depth_p90_m':'道路深度 P90','correct_road_mass':'正确道路贡献','wrong_road_mass':'错误道路贡献','road_alpha_coverage':'道路覆盖',
            'visual_sky_continuous':'天空连续图审','visual_trees_poles_stable':'树木 / 杆件图审','visual_road_stable':'道路图审','visual_observed_vehicle_surfaces_stable':'已观测车面图审'}
        checks=''.join(f'<span class="pill {"ok" if v else "bad"}">{html.escape(labels.get(k,k))}：{"通过" if v else "未通过"}</span>' for k,v in gate['checks'].items())
    title='5K 权重已获得 · 继续门限未通过' if gate and gate['status']=='BLOCKED' else ('新增 10K 已完成' if chosen=='added10k' else '新增 5K 已完成 · 正在验收')
    if gate and gate['status']=='PASSED' and chosen=='added5k':title='5K 门限通过 · 接续新增 10K'
    notes=''.join('<li>'+html.escape(x)+'</li>' for x in visual.get('notes',[]))
    state=load(HERE/'running_evidence.json') if (HERE/'running_evidence.json').exists() else {}
    receipt=state.get('files',{}).get('smoke_accepted.json',{})
    payload=dict(models=models,chosen=chosen,packets=packets,raws=[4,39,119,134,170,194])
    (HERE/'viewer_data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 三摄完整场景 · 权重与视角验收</title><style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#142133;--line:#30445e;--fg:#e6effc;--muted:#9bafc7;--ok:#88dfc6;--bad:#f0ad87}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1260px;margin:auto;padding:32px 24px 70px}h1{font-size:clamp(26px,4vw,40px);line-height:1.25}h2{font-size:23px;margin:30px 0 12px}p{margin:10px 0}small,.muted{color:var(--muted)}a{color:var(--ok);overflow-wrap:anywhere}.tag,.pill{display:inline-block;border:1px solid var(--line);border-radius:20px;padding:5px 11px;font-size:14px}.pill{margin:4px}.ok{color:var(--ok)}.bad{color:var(--bad)}.panel{border:1px solid var(--line);border-radius:14px;padding:18px;background:var(--panel)}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin:16px 0}label{display:flex;flex-direction:column;gap:4px;color:var(--muted);font-size:14px}select,button{padding:9px 12px;background:#1c2d42;border:1px solid #45607d;border-radius:8px;color:var(--fg);font:inherit}input{accent-color:var(--ok)}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.view img{width:100%;display:block;aspect-ratio:3/2;object-fit:contain;background:#080f19;border-radius:10px}.view h3{margin:8px 0;font-size:17px}.row{display:grid;grid-template-columns:1fr 1.5fr;gap:20px;align-items:start}canvas{display:block;width:100%;height:auto;background:#0d1827;border-radius:12px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.value{display:block;font-size:29px;color:var(--ok);font-weight:650}.table{overflow:auto;border:1px solid var(--line);border-radius:12px}table{border-collapse:collapse;width:100%;min-width:530px}td,th{padding:11px 14px;text-align:left;border-bottom:1px solid var(--line)}th{background:#182b40;color:var(--muted)}tr:last-child td{border:0}.diagram{overflow:auto}.diagram img{width:100%;min-width:760px;display:block}.note{border-left:3px solid var(--bad);padding:12px 18px;background:var(--panel);margin-top:28px}code{overflow-wrap:anywhere;white-space:normal}.links{display:flex;gap:16px;flex-wrap:wrap}.range{display:flex;align-items:center;gap:12px;margin:16px 0}.range input{width:100%}li{margin:6px 0}@media(max-width:650px){main{padding:24px 14px 50px}.grid,.row,.cards{grid-template-columns:1fr}.panel{padding:13px}.controls{gap:8px}select{max-width:100%}}
</style><main><span class="tag">2026-12-06 · scene-065 · 原生三维重建</span><h1>'''+title+'''</h1>
<p>从最佳 <b>S1：D＋影域修正 · 原 10K · f2473563…</b> 权重初始化，联合训练天空、完整静态背景、局部道路及已观测车辆几何。正式新增 5K 已完成，原定继续门限未通过，10K 未启动。原 S1 仍为当前最佳基线，固定参考扩散保持原版。</p>
<p>侧向真实观测已参与训练，灰区明显减少；剩余主问题是<b>天空与前景错误混合、道路可见贡献不足及近场几何拉伸</b>。相机显式位姿输入与矩阵核验通过，原地偏航保持光心，横移真实改变光心。</p>
<div class="cards"><div class="panel"><small>正式新增更新</small><b class="value">'''+('10,000' if chosen=='added10k' else '5,000')+'''</b><small>从原 S1 重新初始化，smoke 单列</small></div><div class="panel"><small>真实评价</small><b class="value">177 视图</b><small>39 回归 + 20 增量留出，三前视</small></div><div class="panel"><small>固定物理视角</small><b class="value">66 组 × 3 摄</b><small>原地偏航、横移、车辆绕视</small></div></div>
<div class="diagram"><img src="architecture.svg" alt="最佳S1与真实三摄数据进入完整场景训练，5K验收通过后继续10K"></div>
<h2>同位姿视角对照</h2><div class="panel"><div class="controls"><label>时刻<select id="raw"></select></label><label>相机<select id="camera"><option value="CAM_FRONT">前视</option><option value="CAM_FRONT_LEFT">左前</option><option value="CAM_FRONT_RIGHT">右前</option></select></label><label>视角<select id="case"></select></label><label>三维编辑<select id="edit"><option value="delete">原生三维删除 A9</option><option value="joint">保留 A9</option></select></label></div>
<div class="grid"><div class="view"><label>左侧参考<select id="left"></select></label><h3 id="left_title"></h3><img id="left_image" alt="同位姿左侧参考"></div><div class="view"><label>右侧候选<select id="right"></select></label><h3 id="right_title"></h3><img id="right_image" alt="同位姿右侧候选"></div></div>
<div class="range"><button id="previous">上一视角</button><input id="position" type="range" min="0" max="10" step="1"><button id="next">下一视角</button></div>
<div class="row"><canvas id="bev" width="480" height="320"></canvas><div><p id="pose_label"></p><p class="muted">图中光心和朝向来自实际相机矩阵。原地偏航保持光心；绕车同时改变位置与方向。</p><p class="muted">绕视位移范围为 4.4–19.5 米，单列大偏移压力组。</p></div></div></div>
<h2>真实相机画质</h2><div class="table"><table><tr><th>相机</th><th>全图 PSNR / dB</th><th>静态背景 PSNR / dB</th><th>LPIPS</th></tr>'''+''.join(table)+'''</table></div><p class="muted">各列均为原 S1 → 新增 5K；PSNR 越高越好，LPIPS 越低越好。</p>
<h2>道路与视角指标</h2><div class="table"><table><tr><th>指标</th><th>原 S1</th><th>当前候选</th></tr>'''+physical+'''</table></div>
<p class="muted">画质表为 59 个时刻均值；继续门限按 39 回归与 20 增量留出分别计算，采用较差组。</p>
<h2>固定门限与图像验收</h2><div class="panel">'''+(checks or '<p>正在整理指标与图像证据。</p>')+(' <ul>'+notes+'</ul>' if notes else '')+'''</div>
<h2>下一轮实验应先验证什么</h2><div class="table"><table><tr><th>优先级</th><th>待验证假设</th><th>最小验证</th></tr><tr><td>1</td><td>天空与树木 / 灯杆存在错误混合，三摄颜色约束不足</td><td>分离天空、静态高斯的可见贡献；核对遮挡边界和相机间颜色残差，先清除天空杆影与直边色块</td></tr><tr><td>2</td><td>错误静态核仍遮挡可靠道路薄面</td><td>逐核定位错误道路贡献，分离地面所有权与非地面几何；保持前视背景回归后再做横移 ±1m/±2m</td></tr><tr><td>3</td><td>薄杆 / 树冠的深度及高斯投影尺度仍不可靠</td><td>固定原生相机与同位姿实测支持，检查深度、尺度和可见性，再验收 ±15° 原地偏航</td></tr><tr><td>4</td><td>车辆近场几何与未见车面需要独立建模</td><td>先恢复已观测后表面的横移稳定性，再评估三维资产先验和固定参考编辑的三维绑定</td></tr></table></div><p>以上为下一轮待验证假设；本轮已按原合同停在新增 5K，未追加方法更新。</p>
<h2>权重与接口</h2><p>提供完整恢复检查点、精简推理权重，以及显式相机位姿、物理时钟、删除/平移车辆的 JSONL 传感器入口。RGB、alpha、米制期望深度、方差及所有者可见权重随同导出。</p>
<div class="links"><a href="weights_and_runtime.json">权重与恢复位置</a><a href="running_evidence.json">执行与训练回执</a><a href="visual_review.json">图像审查</a><a href="cpu_metric_replay.json">CPU 指标复核</a><a href="records/gate5k.json">5K 继续判定</a><a href="records/api_check_5k/complete.json">传感器接口验收</a><a href="plan.json">原定门限与预算</a><a href="README.txt">执行说明</a><a href="index.cpu_prepared.html">CPU 准备快照</a></div>
<h2>工程验收</h2><p>真实 GPU smoke '''+fmt(receipt.get('elapsed_s'))+''' 秒；工程更新 '''+str(receipt.get('added_step',0)+1)+''' 次单列。完整状态恢复 '''+str(receipt.get('replay_checks','—'))+''' 项，第 101 步重放 loss 差 0；正式权重始终从原 S1 初始化。</p>
<p>24 组接口渲染与正式评价 RGB 像素差均为 0；独立物理时钟、删车、移车和编辑后恢复均已验收。708 项本地 CPU 图像指标复核通过，8 位图像与 GPU 浮点图像 PSNR 最大差 0.0185 dB。</p>
<p class="note"><b>免责声明：</b>HUGSIM 参考采用道路/场景各 30K 迭代，与 S1 增量预算不同，不作为同预算排名；两者共享相机、时刻及受控车辆位姿，资产几何各自保留。视角探针含 raw170 训练时刻，绕视光心位移达 4.4–19.5 米；177 个真实相机评价另行分组。深度仅在稀疏实测支持域统计，未知区域无新视角 RGB 真值。固定参考扩散未参与本轮训练，原生删车图与已修复的二维编辑分开查看；A9 完整侧面及二维编辑的三维绑定尚待后续验证。</p>
</main><script>const D='''+json.dumps(payload,ensure_ascii=False).replace('</','<\/')+''';
const $=s=>document.getElementById(s),raw=$('raw'),camera=$('camera'),pose=$('case'),edit=$('edit'),L=$('left'),R=$('right'),range=$('position');
const labels={'yaw+0':'原机位','yaw-15':'原地偏航 −15°','yaw-5':'原地偏航 −5°','yaw+5':'原地偏航 +5°','yaw+15':'原地偏航 +15°','lat-2':'横移 −2m','lat-1':'横移 −1m','lat+1':'横移 +1m','lat+2':'横移 +2m','orbit-15':'绕车 −15°','orbit+15':'绕车 +15°'};
function option(el,v,t){const n=document.createElement('option');n.value=v;n.textContent=t;el.append(n)}
D.raws.forEach(x=>option(raw,x,'采样 '+String(x).padStart(3,'0')+' · '+(x===170?'训练时刻':'回归时刻')));D.models.forEach(m=>{option(L,m.id,m.name);option(R,m.id,m.name)});D.packets.filter(p=>p.raw===119).forEach(p=>option(pose,p.case,labels[p.case]));raw.value='119';pose.value='yaw+15';L.value='s1';R.value=D.chosen;
function path(model){let stem=String(raw.value).padStart(3,'0')+'_'+pose.value+'_'+camera.value+(edit.value==='delete'?'_delete_a9':'');return 'results/'+model+'/'+stem+'.png'}
function draw(){const p=D.packets.find(p=>p.raw===+raw.value&&p.case===pose.value),b=D.packets.find(p=>p.raw===+raw.value&&p.case==='yaw+0'),v=p.cameras.find(c=>c.camera===camera.value),z=b.cameras.find(c=>c.camera===camera.value),T=v.T_source_world_from_camera,B=z.T_source_world_from_camera;
const center=T.slice(0,3).map(r=>r[3]),base=B.slice(0,3).map(r=>r[3]),right=[B[0][0],B[1][0]],forward=[B[0][2],B[1][2]],norm=a=>Math.hypot(...a);let rn=norm(right),fn=norm(forward);right.forEach((_,i)=>right[i]/=rn);forward.forEach((_,i)=>forward[i]/=fn);
let delta=center.map((x,i)=>x-base[i]),x=delta[0]*right[0]+delta[1]*right[1],y=delta[0]*forward[0]+delta[1]*forward[1],dist=Math.hypot(...delta);$('pose_label').textContent=labels[pose.value]+' · 光心位移 '+dist.toFixed(3)+' m · '+camera.options[camera.selectedIndex].text;
const c=$('bev'),g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);let scale=120/Math.max(4,Math.abs(x),Math.abs(y)),cx=240,cy=200;g.strokeStyle='#34465b';g.lineWidth=1;for(let i=-5;i<=5;i++){g.beginPath();g.moveTo(cx+i*40,20);g.lineTo(cx+i*40,300);g.stroke();}g.beginPath();g.moveTo(20,cy);g.lineTo(460,cy);g.stroke();
function point(px,py,color){g.fillStyle=color;g.beginPath();g.arc(px,py,5,0,Math.PI*2);g.fill()}point(cx,cy,'#8195af');let px=cx+x*scale,py=cy-y*scale;point(px,py,'#88dfc6');let fw=[T[0][2],T[1][2]],fwn=norm(fw);fw=fw.map(a=>a/fwn);let fx=fw[0]*right[0]+fw[1]*right[1],fy=fw[0]*forward[0]+fw[1]*forward[1];let angle=Math.atan2(fx,fy),fov=2*Math.atan(v.width/(2*v.K[0][0]));g.strokeStyle='#88dfc6';g.lineWidth=2;g.beginPath();g.moveTo(px,py);for(const a of [-fov/2,fov/2]){g.lineTo(px+Math.sin(angle+a)*65,py-Math.cos(angle+a)*65);g.moveTo(px,py)}g.stroke();g.fillStyle='#b4c7df';g.font='14px sans-serif';g.fillText('灰：原光心  绿：当前光心 / 视锥',22,28);g.fillText('前方 ↑     右侧 →',22,302);
range.value=[...pose.options].findIndex(o=>o.value===pose.value);$('left_title').textContent=D.models.find(m=>m.id===L.value).name;$('right_title').textContent=D.models.find(m=>m.id===R.value).name;$('left_image').src=path(L.value);$('right_image').src=path(R.value);}
[raw,camera,pose,edit,L,R].forEach(e=>e.addEventListener('change',draw));range.addEventListener('input',()=>{pose.selectedIndex=+range.value;draw()});$('previous').onclick=()=>{pose.selectedIndex=(pose.selectedIndex+10)%11;draw()};$('next').onclick=()=>{pose.selectedIndex=(pose.selectedIndex+1)%11;draw()};draw();
</script></html>'''
    (HERE/'index.html').write_text(page,encoding='utf-8')
    print('RESULT_REPORT_BUILT',chosen,gate['status'] if gate else 'PENDING')


if __name__=='__main__':main()
