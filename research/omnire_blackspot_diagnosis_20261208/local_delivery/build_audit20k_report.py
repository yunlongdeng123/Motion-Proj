from pathlib import Path
import json,shutil
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208');OUT=BASE/'audit20k'
data=json.loads((OUT/'audit_complete.json').read_text());views=[r for r in data['views'] if r['kind']=='official_loader']
for row in views:
    folder=OUT/'reference5k'/f'{row["raw"]}_{row["camera"]}';folder.mkdir(parents=True,exist_ok=True)
    shutil.copy2(BASE/'results/5k/native_factual'/f'{row["raw"]:03}_{row["camera"]}'/'rgb.png',folder/'rgb.png')
params=json.loads((OUT/'sources/affine20k_parameters.json').read_text())
gradient=json.loads((OUT/'affine_gradient_audit.json').read_text())
replay=json.loads((OUT/'resolution/resolution_complete.json').read_text())
stock_file=OUT/'sources/stock_entrypoints_ready.json'
stock=json.loads(stock_file.read_text()) if stock_file.exists() else None
official_file=OUT/'official_eval/official_eval_complete.json'
official=json.loads(official_file.read_text()) if official_file.exists() else None
background_file=OUT/'sources/user_background_training.json'
background=json.loads(background_file.read_text()) if background_file.exists() else None
stage_file=OUT/'stage_attribution/stage_attribution.json'
stages=json.loads(stage_file.read_text()) if stage_file.exists() else None
geometry_file=OUT/'near_sky_geometry/near_sky_geometry.json'
geometry=json.loads(geometry_file.read_text()) if geometry_file.exists() else None
plan=dict(status='REPRODUCTION_AUDIT_CPU_CANDIDATE_READY_NO_NEW_SCENE_TRAINING',
    context_id='15021599536622641101_556_150_576_150',scene='scene-065',variant='OmniRe-noSMPL',
    entrypoints=['original tools/train.py','original tools/eval.py'],render_resolution=[960,640],display_resolution=[480,320],
    branches=['pinned original e59bda4','isolated last-layer-only-zero affine initialization candidate from PR38'],
    data_checks=['original RGB and LiDAR coordinates','exact camera intrinsics/pose/exposure conventions','same-direction cross-camera sky exposure','sky and ego masks over real RGB'],
    smoke=['at least600 seconds actual GPU','finite forward/backward and all relevant gradient paths','image-dependent affine outputs learn','original-camera RGB and sky/opacity visual review','checkpoint save, evaluation, cold restore, sampler/RNG and next update','next-stage evaluation entry'],
    continuation='User independently resumed original25K-to40K training. This diagnosis neither changes nor stops it. Any new affine-fix run needs native-camera smoke first.',
    outputs=['RGB paired with actual same-frame image','sky RGB, Gaussian RGB, alpha and visibility contributions','checkpoint-bound visual review','full restart state and actual compute ledger'],
    diagnostic_scene_training_updates=0,cpu_synthetic_affine_updates=gradient['cpu_synthetic_affine_updates'],human_verdict=None)
plan['official_evaluation']=official
plan['stock_entrypoints']=stock
plan['user_background_training']=background
plan['blackspot_stage_attribution']=stages
plan['near_sky_geometry']=geometry
(OUT/'reproduction_plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
status=dict(headline='20K黑斑诊断：近场静态背景高斯造成天空暗化；用户另行安排的25K至40K续训保持运行。',last_logged_step_before_pause=29343,last_complete_checkpoint_step_before_pause=25000,diagnostic_auto_resume=False,keep_on=True,user_background_training=bool(background))
(OUT/'diagnosis_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
rows=''.join(f'<tr><td>{r["raw"]}</td><td>{["前视","左前视","右前视"][r["camera"]]}</td><td>{r["psnr"]:.2f}</td><td>{r["mean_opacity_on_true_sky"]*100:.2f}%</td></tr>' for r in views)
payload=json.dumps(views,ensure_ascii=False).replace('</','<\\/')
doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OmniRe 20K 基础复现核查</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0b141e;color:#e7eef8;font:16px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1480px;margin:auto;padding:30px 24px}h1{font-size:32px;margin:8px 0}h2{font-size:21px;margin:0 0 14px}.muted,figcaption{color:#9eb1c6}.state{color:#ffd087}section{background:#142335;border:1px solid #304a63;border-radius:12px;padding:22px;margin:20px 0}a{color:#9ed4ff}.controls{display:flex;gap:18px;flex-wrap:wrap}.controls label{display:grid;grid-template-columns:minmax(0,1fr);max-width:100%;gap:5px;color:#aec1d4}select{font:inherit;background:#20384d;border:1px solid #52708c;color:#e7eef8;padding:9px;border-radius:7px;min-width:0;max-width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0}img{width:100%;display:block;object-fit:contain}figcaption{font-size:14px;margin:8px 0}.flow{display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1fr;align-items:center;gap:12px}.flow div{padding:12px;background:#223d52;border-radius:8px;text-align:center}.flow span{color:#8cdbbc}table{width:100%;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #304a63;text-align:left}code{overflow-wrap:anywhere}.foot{color:#9eb1c6;font-size:13px}@media(max-width:780px){main{padding:22px 14px}h1{font-size:25px}section{padding:15px}.pair{grid-template-columns:1fr}.controls label{flex:1;min-width:120px}.flow{grid-template-columns:1fr}.flow span{justify-self:center;transform:rotate(90deg)}}
</style><main><p class="muted">scene-065 · OmniRe-noSMPL · 2026-12-08</p><h1>黑斑诊断与原生复现核查</h1><p class="state">固定20K诊断 · 用户后台续训独立运行 · 远端保持开机</p><p>20K 的散状黑斑明显减少，前视天空仍有侧边暗带。原生 960 渲染与直接 480 渲染均保留了该问题。</p>
<section><div class="flow" role="img" aria-label="20K权重和记录相机经过官方模型与数据加载，分别原生和低分辨率渲染后与实拍及分量核查"><div>20K 权重<br>记录相机</div><span>→</span><div>官方模型<br>官方数据加载</div><span>→</span><div>960 / 480<br>分辨率对照</div><span>→</span><div>实拍 / 不透明度<br>天空与高斯分量</div></div></section>
<section><a href="real_5k_20k.png"><img src="real_5k_20k.png" alt="同帧实拍、5K及20K记录机位比较，20K仍有天空暗带"></a><p class="muted">同帧实拍 / 5K / 20K · raw119 前视</p></section>
<section><div class="controls"><label>时刻<select id="raw"><option value="119">119</option><option value="194">194</option></select></label><label>相机<select id="camera"><option value="0">前视</option><option value="1">左前视</option><option value="2">右前视</option></select></label><label>左侧参考<select id="reference"><option value="gt">实拍 RGB</option><option value="5k">5K 训练机位</option></select></label><label>20K 分量<select id="mode"><option value="rgb">RGB</option><option value="opacity">总不透明度</option><option value="rgb_gaussians">高斯 RGB 贡献</option><option value="rgb_sky">环境图颜色</option><option value="rgb_sky_blend">环境图可见贡献</option></select></label></div></section>
<section><div class="pair"><figure><a id="leftLink"><img id="left" alt="实拍或5K训练机位"></a><figcaption id="leftCaption"></figcaption></figure><figure><a id="rightLink"><img id="right" alt="20K原生模型输出"></a><figcaption>20K · 官方记录机位，含相机微调 · 480渲染</figcaption></figure></div><p class="muted" id="numbers"></p></section>
<section><h2>原生分辨率复核</h2><a href="resolution_compare.png"><img src="resolution_compare.png" alt="5K与20K的480直接渲染、960渲染后缩小及抗锯齿诊断"></a><p>上排5K，下排20K。三列依次为直接480、原生960后缩到480、抗锯齿480诊断。黑斑和暗带均未被消除。</p><p><a href="resolution/20k/yaw+0/native960.png">20K 原生960图</a> · <a href="resolution/resolution_complete.json">加载器复核与分辨率记录</a></p></section>
<section><h2>天空与几何分量</h2><a href="components20k.png"><img src="components20k.png" alt="20K实拍、完整RGB、不透明度、高斯与环境分量"></a><p>20K 环境图自身仍有暗带，天空方向也有几何不透明度。此前限制环境颜色的合成对照使用5K权重；这里保留20K原生输出。</p><details><summary>六张训练机位数据</summary><table><thead><tr><th>时刻</th><th>相机</th><th>RGB PSNR / dB</th><th>天空平均不透明度</th></tr></thead><tbody>__ROWS__</tbody></table><p class="muted">这里的PSNR为480分辨率、未裁剪浮点RGB，对应拟合图；与官方960裁剪输出指标分开记录。不透明度在同帧天空掩码内统计。</p></details></section>
__ATTRIBUTION__
<section><h2>已确认：曝光校正没有按图像学习</h2><p>20K 权重中，597个图像嵌入、首层权重及偏置、末层权重全部为0，只有末层偏置发生更新。实际图像嵌入梯度也为0，逐图像曝光校正退化成同一个全局仿射变换。</p><p>上游 <a href="https://github.com/ziyc/drivestudio/pull/38">PR #38</a> 报告了同一初始化问题，建议只将最后一层初始化为0。独立候选已通过CPU梯度机制检查，未更新原场景权重。原配置直接续训会继续保留该零梯度结构。</p><p><a href="sources/affine20k_parameters.json">20K 参数审计</a> · <a href="affine_gradient_audit.json">CPU梯度记录</a> · <a href="repro_candidate/affine_gradient.patch">隔离修复差异</a></p></section>
<section><h2>原生复现顺序</h2><table><thead><tr><th>步骤</th><th>执行内容</th></tr></thead><tbody><tr><td>输入</td><td>保留当前原始日志，按官方处理链核对RGB、相机、LiDAR、天空掩码及同向天空曝光差异。</td></tr><tr><td>入口</td><td>原版训练/评测入口与曝光初始化修复候选分开，固定960输出。候选应从新初始化开始；加载旧权重会重新载入全零隐藏参数。</td></tr><tr><td>短程</td><td>至少10分钟真实GPU验证，覆盖模块梯度、逐图像曝光、原机位RGB、保存、冷恢复和下一步入口。</td></tr><tr><td>5K检查</td><td>同seed、数据及学习率，先只改变曝光初始化，检查天空不透明度、近场浮点、多摄RGB及横移回归。用户后台原配置续训独立保留。</td></tr></tbody></table><p><a href="reproduction_plan.json">复现检查合同</a> · <a href="input_masks/mask_audit.json">输入掩码复核</a> · <a href="sources/user_background_training.json">后台续训只读观测</a> · <a href="../index.html">既有5K视角工作台</a></p></section>
__OFFICIAL__
<section><details><summary>现场与执行记录</summary><p>此前暂停时，旧训练日志到step29343，完整可恢复检查点到25K。用户随后另行从25K续训至40K，本诊断不操作其进程或状态。本诊断新增场景训练更新为0；续训开始后的分量分析使用CPU。</p><p>原S1与固定参考扩散保持原版；A9保留，无编辑输入。CUDA补渲染首次因未使用正式环境的nvcc路径而失败，重试复用原训练环境后完成，失败日志保留。</p><p><a href="audit_complete.json">20K原机位与横移记录</a> · <a href="sources/state.json">此前暂停快照</a></p></details></section>
<p class="foot">免责声明：本轮为OmniRe-noSMPL。实拍天空替换是诊断参照，候选投影不等于逐核可见贡献，初始化点来源尚未追溯。曝光梯度故障已确认，其训练因果贡献及初始化修复后的场景画质仍需原生短程对照验证。当前结果不作方法优劣排名。</p></main>
<script>const VIEWS=__DATA__;const $=s=>document.querySelector(s);function draw(){const raw=Number($('#raw').value),cam=Number($('#camera').value),mode=$('#mode').value,ref=$('#reference').value;const row=VIEWS.find(v=>v.raw===raw&&v.camera===cam);const left=ref==='gt'?row.path+'/gt.png':'../results/5k/native_factual/'+String(raw).padStart(3,'0')+'_'+cam+'/rgb.png';const right=row.path+'/'+mode+'.png';$('#left').src=left;$('#leftLink').href=left;$('#right').src=right;$('#rightLink').href=right;$('#leftCaption').textContent=ref==='gt'?'同帧实拍 RGB':'5K · 官方训练机位';$('#numbers').textContent='20K · 天空平均几何不透明度 '+(row.mean_opacity_on_true_sky*100).toFixed(2)+'%';}for(const id of ['#raw','#camera','#reference','#mode'])$(id).onchange=draw;draw();</script></html>'''
attribution=''
if stages:
    r5,r20=stages['rows'];pct5=r5['dark_sky_fraction']*100;pct20=r20['dark_sky_fraction']*100
    attribution=f'<section><h2>黑斑来自高斯层的暗化</h2><a href="stage_attribution/sky_stage_comparison.png"><img src="stage_attribution/sky_stage_comparison.png" alt="5K与20K固定天空颜色、移除天空高斯层的CPU合成诊断"></a><p>119前视天空中，比实拍暗20灰阶以上的像素占比：5K {pct5:.2f}% → 20K {pct20:.2f}%。只替换天空颜色时，原黑斑仍在；仅移除天空区域的高斯合成后，原黑斑不再发黑，但天空偏亮。两层存在互相补偿。</p><p class="muted">五列：实拍、原图、仅使用实拍天空颜色、仅移除天空高斯合成、不透明度。实拍天空用于诊断；天空掩码内缩7像素。</p><p><a href="stage_attribution/stage_attribution.json">精确分量归因</a> · <a href="components_cpu/controlled_composition.png">119 / 194完整控制图</a></p></section>'
if geometry:
    s=geometry['actual_rendered_layer_statistics'];z=s['sky_ED_p10_p50_p90_m'][1];z20=geometry['twentyK_supported_sky_depth'][0]['sky_ED_p10_p50_p90_m'][1]
    attribution+=f'<section><h2>真实天空前存在近场背景浮点</h2><a href="near_sky_geometry/projected_sky_candidates.png"><img src="near_sky_geometry/projected_sky_candidates.png" alt="5K原机位天空内近场背景高斯候选的投影椭圆"></a><p>5K有效天空像素的可见高斯不透明度来自静态背景层，A9贡献为0。期望光学深度中位数{z:.2f}m，{s["sky_ED_under10m_fraction"]*100:.1f}%在10m内；20K同帧仍约{z20:.2f}m。</p><p>找到{geometry["candidate_count"]}个中心投影进入天空、相机深度小于10m的背景候选。图中椭圆表示投影标准差，按不透明度与面积选择350个展示。</p><p><a href="near_sky_geometry/gaussians_3d.html">三维中心、尺度与朝向</a> · <a href="near_sky_geometry/near_sky_geometry.json">几何与背景归属</a> · <a href="near_sky_geometry/near_sky_candidates.npz">候选数据</a></p></section>'
    attribution+='<section><h2>天空损失确实执行</h2><p>19500至20500共1001条训练记录均包含非零天空不透明度损失。官方配置为BCE、权重0.05；真实天空目标为不透明度0。问题发生在约束已经执行的情况下。</p><p><a href="stage_attribution/mask_training_evidence.json">配置与训练日志证据</a></p></section>'
extra=''
if official:
    extra+='<section><h2>官方评测入口复核</h2><p>原版do_evaluation与render_images已完成18张记录机位的960×640评测；保留真实图像ID和时刻，输出阶段保存PNG。新增场景训练更新为0。</p><p><a href="official_eval/119_0/rgbs.png">119前视原生960</a> · <a href="official_eval/official_eval_complete.json">18张评测记录</a></p></section>'
if stock:
    passed=all(c['help_returncode']==0 for c in stock['commands'])
    extra+='<section><h2>重新训练入口准备</h2><p>'+('原版与隔离曝光修复候选的官方训练命令均已通过CLI导入检查，未启动训练。' if passed else '官方训练入口仍有导入问题，未启动训练。')+'后续真实GPU短程仍需验证完整恢复及画质。</p><p><a href="sources/stock_entrypoints_ready.json">命令、环境与恢复要求</a></p></section>'
doc=doc.replace("'../results/5k/native_factual/'+String(raw).padStart(3,'0')+'_'+cam+'/rgb.png'", "'reference5k/'+raw+'_'+cam+'/rgb.png'")
doc=doc.replace(' · <a href="../index.html">既有5K视角工作台</a>','')
(OUT/'index.html').write_text(doc.replace('__ROWS__',rows).replace('__DATA__',payload).replace('__OFFICIAL__',extra).replace('__ATTRIBUTION__',attribution),encoding='utf-8')
print('AUDIT20K_REPORT_BUILT',len(views))
