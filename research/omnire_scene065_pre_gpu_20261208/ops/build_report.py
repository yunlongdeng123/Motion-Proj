"""CPU 交付工作台；结果仅从已完成验收的记录读取。"""
from pathlib import Path
import html,json
BASE=Path(__file__).resolve().parents[1]
def main():
    data=json.loads((BASE/'cpu_data_audit.json').read_text())
    queries=json.loads((BASE/'cpu_contract_audit.json').read_text())
    loader=json.loads((BASE/'cpu_loader_audit.json').read_text())
    contract=json.loads((BASE/'contract.json').read_text())
    points=f"{data['lidar_points']:,}";a9=data['a9']
    cards=f'''<div class="stat"><b>199 × 3</b><span>同日志三前视 · 597 张训练图</span></div>
    <div class="stat"><b>378</b><span>冻结同位姿查询 · 6 时刻 × 21 机位 × 3 摄</span></div>
    <div class="stat"><b>0</b><span>本轮训练更新 / GPU 渲染 / 扩散调用</span></div>'''
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmniRe · scene-065 CPU 准备</title><style>
:root{color-scheme:dark;--bg:#0b121b;--panel:#142131;--edge:#2e4357;--text:#e9f1fa;--muted:#9eb2c8;--accent:#83e1be;--warm:#f1c887}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1260px;margin:auto;padding:42px 28px 58px}h1{font-size:clamp(28px,4vw,44px);line-height:1.25;margin:12px 0 16px}h2{font-size:24px;margin:0 0 18px}h3{font-size:17px;margin:0 0 10px}p{margin:10px 0}a{color:#9bd4ff}code{font:13px/1.7 Consolas,monospace;overflow-wrap:anywhere}.eyebrow,.muted{color:var(--muted)}.badge{color:var(--accent);border:1px solid #397258;padding:5px 12px;border-radius:20px;font-size:13px}.lead{max-width:850px;color:#cbd9e7}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:28px 0}.stat,section{background:var(--panel);border:1px solid var(--edge);border-radius:16px}.stat{padding:20px}.stat b{display:block;color:var(--accent);font-size:32px;line-height:1.3}.stat span{font-size:14px;color:var(--muted)}section{padding:26px;margin-top:20px}.diagram{width:100%;height:auto;display:block;background:#0d1825;border-radius:12px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--edge);padding:13px 12px}th{color:#b8d0e8}td:first-child{white-space:nowrap}tr:last-child td{border:0}.good{color:var(--accent)}.pending{color:var(--warm)}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:16px}button,select{background:#20344a;border:1px solid #526d88;color:var(--text);font:inherit;padding:9px 14px;border-radius:8px}button{cursor:pointer}button:hover{background:#2a465f}.videos{display:grid;grid-template-columns:1fr 1fr;gap:16px}.videos figure{margin:0}video{display:block;width:100%;border-radius:10px;background:#000;aspect-ratio:3/2}figcaption{font-size:14px;color:var(--muted);margin:8px 0}.timeline{display:flex;gap:16px;align-items:center;margin-top:16px}input[type=range]{flex:1;min-width:100px;accent-color:var(--accent)}output{font-variant-numeric:tabular-nums;white-space:nowrap}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0b1724;padding:16px;border-radius:10px;font-size:13px}details{margin:16px 0}summary{cursor:pointer;color:#aedcfb}.links{display:flex;gap:20px;flex-wrap:wrap}.foot{color:var(--muted);font-size:13px;margin-top:30px}.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.step{background:#0c1926;border-radius:10px;padding:18px}.step b{color:var(--accent)}.id{font-size:13px;word-break:break-all}.small{font-size:14px}.checkgrid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:780px){main{padding:26px 16px 40px}section{padding:20px}.stats,.steps{grid-template-columns:1fr}.stat b{font-size:27px}.videos,.checkgrid{grid-template-columns:1fr}h2{font-size:21px}th,td{padding:10px 8px}.diagram{min-width:800px}}@media print{body{background:white;color:#111}section,.stat{break-inside:avoid;background:white;border-color:#ccc}.muted,.foot{color:#444}button,input,select{display:none}}
</style><main><header><span class="eyebrow">2026-12-08 · scene-065 · 原生三维拖影对照</span><h1>OmniRe 同场景验证准备</h1><span class="badge">CPU 准备完成</span><p class="lead">原始日志、官方配置、相机查询与恢复入口已整理。下一阶段直接检验：原生 OmniRe 离开实拍机位后，车辆边缘、杆件和路面是否出现同类拖影。</p></header>
<div class="stats">__CARDS__</div>
<section><h2>实验组件</h2><div class="scroll"><svg class="diagram" viewBox="0 0 1140 330" role="img" aria-label="原始日志进入官方OmniRe训练，生成检查点，经同位姿渲染输出深度、形状、零阶颜色和实例分量，旁路对照HorizonForge扩散成片">
<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9" fill="#83e1be"/></marker></defs>
<g font-family="Microsoft YaHei, sans-serif" font-size="17" fill="#e9f1fa" text-anchor="middle">
<rect x="25" y="50" width="210" height="110" rx="12" fill="#20374d"/><text x="130" y="89">同一 Waymo 日志</text><text x="130" y="119" font-size="14" fill="#b5c9dc">RGB · LiDAR · 标定 · 轨迹</text>
<rect x="280" y="50" width="215" height="110" rx="12" fill="#20374d"/><text x="387" y="84">官方 OmniRe 训练</text><text x="387" y="113" font-size="14" fill="#b5c9dc">背景 / 车辆 / 可变形节点</text><text x="387" y="141" font-size="14" fill="#b5c9dc">天空 · 曝光 · 位姿优化</text>
<rect x="540" y="50" width="195" height="110" rx="12" fill="#20374d"/><text x="637" y="93">5K → 完整 40K</text><text x="637" y="126" font-size="14" fill="#b5c9dc">可恢复权重与 Adam</text>
<rect x="780" y="50" width="180" height="110" rx="12" fill="#20374d"/><text x="870" y="93">同位姿原生渲染</text><text x="870" y="126" font-size="14" fill="#b5c9dc">RGB / 深度 / alpha</text>
<rect x="785" y="220" width="320" height="75" rx="12" fill="#16463d"/><text x="945" y="250">四项诊断 + S1 / HUGSIM 对照</text><text x="945" y="276" font-size="13" fill="#c1eadd">深度 · 高斯形状 · SH0 · 独立实例</text>
<rect x="280" y="220" width="350" height="75" rx="12" fill="#2b3447"/><text x="455" y="250">作者 OmniRe → 视频扩散 → 成片</text><text x="455" y="276" font-size="13" fill="#b5c9dc">用户提供的 HorizonForge 定性参考</text>
</g><g stroke="#83e1be" stroke-width="2" fill="none" marker-end="url(#arrow)"><path d="M235 105H277"/><path d="M495 105H537"/><path d="M735 105H777"/><path d="M870 160V215"/><path d="M630 257H779"/></g></svg></div></section>
<section><h2>同场景数据已锁定</h2><p class="id"><code>validation / 15021599536622641101_556_150_576_150</code></p><div class="scroll"><table><tr><th>项目</th><th>已完成内容</th></tr>
<tr><td>原始数据</td><td>199 个时刻，5 摄原始 JPEG 共 995 张；三前视训练使用 597 张，960 × 640。</td></tr>
<tr><td>几何输入</td><td>199 份官方格式首回波 LiDAR，合计 __POINTS__ 点；标定、ego 位姿、实例框和动态掩码通过 CPU 检查。</td></tr>
<tr><td>实例对应</td><td>白色 SUV A9：官方数据实例 __A9__，原始 track ID <code>NTjq-OhZ_97OMJ4xwJAxXg</code>。训练时记录实际规范空间实例顺序。</td></tr>
<tr><td>数据版本处理</td><td>v1.4.3 未提供 scene flow，相关通道标为未知；三前视天空掩码复用现有语义结果。人像 SMPL 拟合与模板资产待补。</td></tr>
<tr><td>源图核对</td><td>补充视频第 0 / 40 / 80 帧与当前日志 JPEG 缩放后 PSNR 为 38.53 / 36.49 / 36.59 dB，支持场景与时刻对应。</td></tr>
</table></div></section>
<section><h2>HorizonForge 成片参考</h2><div class="controls"><label for="case">样例</label><select id="case"><option value="ego_left">自车左转</option><option value="insert_truck">插入货车</option><option value="remove_vehicle">删除车辆</option></select><button id="play" type="button">播放</button><span class="muted small">共同区间：81 帧 · 8.1 秒</span></div>
<div class="videos"><figure><video id="original" muted playsinline preload="metadata" poster="materials/horizon_scene065_original_000.png" src="media/ego_left_original.mp4"></video><figcaption>原始实拍参考</figcaption></figure><figure><video id="ours" muted playsinline preload="metadata" poster="materials/horizon_scene065_ours_000.png" src="media/ego_left_ours.mp4"></video><figcaption>HorizonForge 编辑与视频扩散成片</figcaption></figure></div><div class="timeline"><input id="frame" aria-label="视频帧" type="range" min="0" max="80" value="0"><output id="time">第 0 / 80 帧</output></div>
<p class="small">HorizonForge 将三维编辑渲染交给视频扩散，利用时间先验改善成片一致性。<a href="https://arxiv.org/abs/2602.21333">论文</a> · <a href="https://horizonforge.github.io/">作者项目页</a></p></section>
<section><h2>冻结的 OmniRe 对照</h2><div class="scroll"><table><tr><th>项目</th><th>安排</th></tr>
<tr><td>官方实现</td><td>DriveStudio <code>e59bda4fa681f829dbb1d65f0de582b0f633c450</code>，原生核心源码保持原版。</td></tr>
<tr><td>训练合同</td><td><code>omnire_extended_cam.yaml</code>，seed 0。保留官方损失、学习率、增密 / 裁剪 / opacity reset、误差采样与曝光 / 位姿模块。597 图采用作者建议的扩展配置。<a href="https://github.com/ziyc/drivestudio#training">官方说明</a></td></tr>
<tr><td>可执行分支</td><td><b>OmniRe-noSMPL</b>：车辆和背景保留原生实现，行人走官方可变形节点。完整 SMPL 配置另存，检查真实人体模板与拟合输入后进入。</td></tr>
<tr><td>步数与权重</td><td>官方循环索引 0…40000，共 40001 次更新；在索引 5000 / 10000 / 20000 / 40000 保存完整状态。5K 是中途诊断，完整基线运行至官方预算。</td></tr>
<tr><td>相机与时序</td><td>raw 4 / 39 / 119 / 134 / 170 / 194，21 个原位、横移、偏航和绕视机位，三摄共 378 图，输出 480 × 320。查询关闭相机位姿再修正，曝光绑定原图索引。官方帧时序与曝光插值分支分别输出。</td></tr>
</table></div></section>
<section><h2>开卡后执行顺序</h2><div class="steps"><div class="step"><b>01 · 原生环境与 smoke</b><p class="small">完成 PyTorch3D / gsplat CUDA 编译。真实场景运行至少 600 秒，覆盖反向、拓扑变化、opacity reset、误差缓存与完整冷恢复。</p></div><div class="step"><b>02 · 5K 中途诊断</b><p class="small">先看原机位、±0.1 / 0.25 / 0.5 / 1 / 2 米横移；重点检查 raw119 / 194 的白车边缘、杆件与道路。</p></div><div class="step"><b>03 · 完整原生对照</b><p class="small">按官方 40K 合同得到权重；与现有 S1、三摄 5K、HUGSIM 做同位姿连续比较，再判断需要几何修复还是扩散修复。</p></div></div>
<div class="scroll"><table><tr><th>诊断</th><th>保存证据</th></tr><tr><td>深度检查</td><td>原位 / 横移 ±1m 光学深度、alpha、光学深度标准差；在实测支持域核对表面。</td></tr><tr><td>高斯形状</td><td>三维中心、标准差尺度、四元数、类别和 A9 标记，恢复协方差与椭球。</td></tr><tr><td>固定颜色</td><td>真正 SH0：高阶球谐系数置零，位置 / alpha / 深度保持相同。</td></tr><tr><td>独立实例</td><td>分别保存独立背景 / A9，以及完整遮挡关系下的可见贡献 alphaT，定位前景自身拖影与背景泄漏。</td></tr></table></div>
<details><summary>运行与恢复入口</summary><pre><code>R=/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208
bash "$R/ops/prepare_gpu_environment.sh"
"$R/env/bin/python" "$R/ops/gpu_engine.py" smoke --output "$R/runs/smoke_r1"
"$R/env/bin/python" "$R/ops/gpu_engine.py" formal --output "$R/runs/formal_r1" --stop-index 5000
"$R/env/bin/python" "$R/ops/render_queries.py" \\
  --checkpoint "$R/runs/formal_r1/full_005000.pt" \\
  --output "$R/renders/5k_native"</code></pre><p class="small">正式入口检查绑定代码、配置与数据的真实 smoke 回执。恢复使用完整 Adam、采样缓存、增密统计、随机状态和下一步索引；失败现场保留。</p></details></section>
<section><h2>CPU 验收</h2><div class="checkgrid"><div><h3 class="good">已通过</h3><p class="small">全量文件格式与同日志身份；官方三帧 Pixel / LiDAR 加载；378 视图投影与 __RAYS__ 条实际查询射线；CPU 小图 Adam 保存恢复后下一步采样、loss、权重完全相同。</p></div><div><h3 class="pending">GPU 阶段入口</h3><p class="small">CUDA 扩展编译、完整训练图冷恢复、真实新视角渲染、5K / 40K 权重与拖影判定。CPU 阶段没有自动启动控制器。</p></div></div><p class="small">远端 CPU 模式，半核配额；源码与已完成文件缓存保留，实例保持开机。</p><div class="links"><a href="contract.json">冻结合同</a><a href="cpu_data_audit.json">数据验收</a><a href="cpu_contract_audit.json">查询验收</a><a href="reference_audit.json">材料核对</a><a href="README.md">执行说明</a></div></section>
<p class="foot">免责声明：本轮仅完成 CPU 准备，尚无新的 OmniRe 训练权重或 GPU 渲染，不能判定其拖影已解决。HorizonForge 成片含视频扩散，所供材料没有独立原始 OmniRe 视频或精确编辑相机轨迹，只作定性参考；作者项目页当前未提供代码。OmniRe-noSMPL 与完整人体模型分别标注，全部 597 图为拟合集，原机位指标不与既有留出集混合排名。CPU 恢复检查使用小型真实计算图，CUDA 入口尚需真实 smoke 验收；原始 S1 与固定参考扩散均未更新。</p></main>
<script>
const left=document.querySelector('#original'),right=document.querySelector('#ours'),frame=document.querySelector('#frame'),time=document.querySelector('#time'),button=document.querySelector('#play'),videos=[left,right];let playing=false;
function pause(){videos.forEach(v=>v.pause());playing=false;button.textContent='播放'}
function seek(f){pause();videos.forEach(v=>v.currentTime=Math.min(8,f/10));frame.value=f;time.textContent=`第 ${f} / 80 帧`}
frame.addEventListener('input',()=>seek(Number(frame.value)));
button.addEventListener('click',async()=>{if(playing){pause();return}if(right.currentTime>=8.05)videos.forEach(v=>v.currentTime=0);try{await Promise.all(videos.map(v=>v.play()));playing=true;button.textContent='暂停'}catch(e){pause();button.textContent='重试播放'}});
right.addEventListener('timeupdate',()=>{const f=Math.min(80,Math.floor(right.currentTime*10));frame.value=f;time.textContent=`第 ${f} / 80 帧`;if(right.currentTime>=8.1)pause();if(playing&&Math.abs(left.currentTime-right.currentTime)>.12)left.currentTime=right.currentTime});right.addEventListener('ended',pause);
document.querySelector('#case').addEventListener('change',e=>{pause();videos.forEach((v,i)=>{v.poster='';v.src=`media/${e.target.value}_${i?'ours':'original'}.mp4`;v.load()});frame.value=0;time.textContent='第 0 / 80 帧'});
</script></html>'''
    doc=doc.replace('__CARDS__',cards).replace('__POINTS__',points).replace('__A9__',str(a9['dataset_id'])).replace('__RAYS__',str(queries['ray_checks']))
    mobile='<div class="mobile-flow" role="img" aria-label="同日志到官方训练、检查点、同位姿渲染及四项诊断">'
    for i,label in enumerate(['同日志 RGB / LiDAR / 标定','官方 OmniRe 场景图训练','5K → 完整 40K 检查点','同位姿原生渲染','深度 / 形状 / SH0 / 实例对照']):
        if i:mobile+='<span>↓</span>'
        mobile+='<div>'+label+'</div>'
    mobile+='<small>HorizonForge 扩散成片 → 定性参考</small></div>'
    doc=doc.replace('</svg></div></section>','</svg></div>'+mobile+'</section>',1)
    doc=doc.replace('.diagram{min-width:800px}',
        '.diagram{display:none}.mobile-flow{display:grid;gap:6px;text-align:center}.mobile-flow div{background:#20374d;padding:14px;border-radius:9px}.mobile-flow span{color:var(--accent)}.mobile-flow small{color:var(--muted);margin-top:12px}')
    doc=doc.replace('@media(max-width:780px)', '.mobile-flow{display:none}@media(max-width:780px)',1)
    (BASE/'index.html').write_text(doc,encoding='utf-8')
    print('REPORT_BUILT',BASE/'index.html')
if __name__=='__main__':main()
