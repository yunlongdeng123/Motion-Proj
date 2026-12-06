"""四项诊断交付：原始渲染、协方差3D查看器、可见贡献与结论。"""
from pathlib import Path
import json
import shutil
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from analyze_components import HERE, RAW, PREV, MODELS, RAWS, CASES, read, write, quant, colorize, contact


def save(path, x):
    Image.fromarray(np.rint(np.clip(x,0,1)*255).astype('uint8')).save(path)


def assets():
    all_images=[]
    for model in MODELS:
        dest=HERE/'images'/model;dest.mkdir(parents=True,exist_ok=True)
        for raw in RAWS:
            for case in CASES:
                stem=f'{raw:03}_{case}'
                kinds=['full','sh0','static_only','static_contribution','all_dynamic_contribution','environment',
                       'actor10_only','actor10_contribution','actor10_alpha','actor8_only','actor8_contribution',
                       'thick_road_mass','large_road_mass','elongated_road_mass']
                for k in kinds:
                    p=RAW/model/f'{stem}_{k}.png'
                    if p.exists():shutil.copy2(p,dest/p.name)
                full=np.load(RAW/model/f'{stem}_full.npz');static=np.load(RAW/model/f'{stem}_static_only.npz')
                actor=np.load(RAW/model/f'{stem}_actor10_only.npz')
                for name,z,key,hi in [('depth_full',full,'expected_depth_m',50),('depth_static',static,'expected_depth_m',50),
                                      ('depth_actor10',actor,'expected_depth_m',50),('std_full',full,'depth_std_m',3),
                                      ('std_actor10',actor,'depth_std_m',1.5)]:
                    colorize(z[key],z['alpha']>.5,0,hi,'magma' if name.startswith('std') else 'turbo').save(dest/f'{stem}_{name}.png')
                env=full['environment'].transpose(1,2,0)
                save(dest/f'{stem}_static_raw.png',static['raw_rgb'].transpose(1,2,0))
                save(dest/f'{stem}_static_env.png',(1-static['alpha'][...,None])*env)
                a=np.array(Image.open(dest/f'{stem}_full.png')).astype(float)/255
                b=np.array(Image.open(dest/f'{stem}_sh0.png')).astype(float)/255
                colorize(abs(a-b).mean(-1)*255,np.ones(a.shape[:2],bool),0,15,'magma').save(dest/f'{stem}_sh0_diff.png')
                mass=np.load(RAW/model/f'{stem}_shape_mass.npz')
                for k in ['static_alphaT','actor10_alphaT','thick_road_alphaT']:
                    colorize(mass[k],np.ones(mass[k].shape,bool),0,1,'magma').save(dest/f'{stem}_{k}.png')
            for group,kinds in [('decomposition',['full','static_only','actor10_only','static_contribution','actor10_contribution','static_env']),
                                ('sh0',['full','sh0','sh0_diff'])]:
                ims=[];captions=[]
                names=dict(full='完整场景',static_only='独立静态背景（含环境）',actor10_only='独立最近白车',
                    static_contribution='完整遮挡：静态可见贡献',actor10_contribution='完整遮挡：白车可见贡献',static_env='独立背景：环境透射项',
                    sh0='仅零阶球谐',sh0_diff='颜色差 0–15 灰阶')
                for k in kinds:
                    for c in CASES:
                        ims.append(dest/f'{raw:03}_{c}_{k}.png');captions.append(f'{c} · {names[k]}')
                contact(ims,captions,HERE/f'{group}_{model}_{raw}.jpg')
    all_images=[str(p.relative_to(HERE)).replace('\\','/') for p in (HERE/'images').rglob('*.png')]
    return all_images


def instance_metrics():
    result=[]
    for model in MODELS:
        for raw in RAWS:
            for case in CASES:
                stem=f'{raw:03}_{case}'
                a=np.load(RAW/model/f'{stem}_actor10_only.npz')
                full=np.load(RAW/model/f'{stem}_full.npz')
                static=np.load(RAW/model/f'{stem}_static_only.npz')
                mass=np.load(RAW/model/f'{stem}_shape_mass.npz')
                core=binary_erosion(a['alpha']>.95,iterations=2);fringe=(a['alpha']>.05)&(a['alpha']<.95)
                def means(mask):
                    return dict(n=int(mask.sum()),actor=float(mass['actor10_alphaT'][mask].mean()),
                        static=float(mass['static_alphaT'][mask].mean()),environment=float((1-full['alpha'][mask]).mean()),
                        other_dynamic=float((full['alpha']-mass['actor10_alphaT']-mass['static_alphaT'])[mask].mean()))
                env=full['environment'];raw_static=static['raw_rgb']
                sc=raw_static[:,core].mean();ec=((1-static['alpha'])*env)[:,core].mean()
                result.append(dict(model=model,raw=raw,case=case,actor10_core=means(core),actor10_fringe=means(fringe),
                    actor10_core_depth_std_m=quant(a['depth_std_m'][core]),actor10_fringe_depth_std_m=quant(a['depth_std_m'][fringe]),
                    independent_static_in_car_core_gray=dict(raw_geometry=float(sc*255),environment=float(ec*255),
                        environment_rgb_share=float(ec/max(sc+ec,1e-12)))))
    write(HERE/'instance_metrics.json',result)
    return result


def architecture():
    svg='''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="180" viewBox="0 0 1100 180"><defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#75d8bd"/></marker></defs><rect width="1100" height="180" rx="16" fill="#142333"/><g font-family="Microsoft YaHei,sans-serif" font-size="18" text-anchor="middle" fill="#e3edf7"><rect x="25" y="38" width="200" height="106" rx="10" fill="#21374a"/><text x="125" y="75">原 S1 / 三摄 5K</text><text x="125" y="108">相机 · 标定 · 时刻</text><rect x="285" y="38" width="220" height="106" rx="10" fill="#21374a"/><text x="395" y="75">冻结权重原生渲染</text><text x="395" y="108">原位 · 横移 ±1m</text><rect x="565" y="21" width="215" height="140" rx="10" fill="#21374a"/><text x="672" y="56">深度 / 高斯形状</text><text x="672" y="91">SH0 / 独立实例</text><text x="672" y="126">完整遮挡可见贡献</text><rect x="840" y="38" width="230" height="106" rx="10" fill="#21374a"/><text x="955" y="75">几何与外观归因</text><text x="955" y="108">3D 检查 / 对照图</text></g><g stroke="#75d8bd" stroke-width="3" marker-end="url(#a)"><path d="M230 90H275"/><path d="M510 90H555"/><path d="M785 90H830"/></g></svg>'''
    (HERE/'architecture.svg').write_text(svg,encoding='utf-8')


def diagnosis(inst):
    metrics={m:read(RAW/m/'metrics.json') for m in MODELS}
    mass={m:read(RAW/m/'shape_mass_metrics.json') for m in MODELS}
    combined=[]
    for m in MODELS:
        for row in metrics[m]['rows']:
            q=next(x for x in mass[m]['rows'] if x['raw']==row['raw'] and x['case']==row['case'])
            i=next(x for x in inst if x['model']==m and x['raw']==row['raw'] and x['case']==row['case'])
            combined.append(dict(model=m,raw=row['raw'],case=row['case'],sh0_mae_gray=row['sh0_mae_gray'],
                white_car_sh0_mae_gray=next(x for x in row['instances'] if x['actor']==10)['sh0_roi_mae_gray'],
                shape_mass=q,instance=i))
    shape=read(HERE/'shape_metrics.json')
    result=dict(task_id='S1-GEOMETRY-COMPONENTS-20261207',run_id='read_only_4_controls',status='DIAGNOSIS_COMPLETE',
        input_roles=dict(parent='original best S1 10K f2473563…82c428',control='archived full-scene three-camera added5K',
            raw=[119,194],camera='actual front',poses=['native','lateral -1m','lateral +1m'],all_actors_retained=True,
            rgb_teacher=False,measured_anchor='same-time box-filtered static LiDAR from previous diagnosis'),
        nearest_white_car=dict(actor=10,label='A9 白色SUV',front_distance_m=dict(raw119=8.7,raw194=8.5)),
        secondary_white_vehicle=dict(actor=8,label='右侧白色皮卡'),
        raster_passes=read(RAW/'gpu_complete.json')['raster_passes']+read(RAW/'shape_mass_complete.json')['raster_passes'],
        exact_png_replays=12,exact_full_float_replays=12,training_updates=0,diffusion_calls=0,policy_calls=0,
        sh0=dict(degrees=[0,0],shadow='unchanged',environment='unchanged',depth_and_alpha='bitwise equal'),
        rows=combined,shape_metrics=shape,depth_metrics=read(HERE/'depth_metrics.json'),
        findings=[
            dict(check='深度',result='道路支持域误差存在明显方向差异；均值深度接近实测时，射线内仍可有较宽的深度分布'),
            dict(check='高斯形状',result='三摄5K道路附近仍有厚/长高斯参与成像；白车多数高斯尺寸较小，极少数长核不能解释全部车体拖影'),
            dict(check='SH0',result='移除全部高阶球谐后主要拖影仍存在；几何和透明度不变，外观项影响以颜色/亮度为主'),
            dict(check='独立实例',result='白车侧缘拖影在独立白车层仍可见；三摄5K白车核心静态alphaT仅约0.04%–0.13%，独立背景原车核心投影的灰色RGB约66%–85%来自环境透射')],
        next_5k_priorities=['车辆已观测表面的实测深度、射线内深度集中度与背景颜色吸附检查',
            '道路法向厚度、正确表面可见贡献和可恢复分裂/裁剪',
            '环境图只接受可靠天空方向监督，并继续做曝光一致性'],
        scientific_result='补充归因，不启动新训练，不提升三摄5K为最佳基线',failure_ledger_refs=['S1-FULL-F01'],human_verdict=None)
    write(HERE/'diagnosis.json',result)
    return result


def html_report(d,images):
    first=next(x for x in d['rows'] if x['model']=='added5k' and x['raw']==119 and x['case']=='lat+1')
    core=first['instance']['actor10_core'];fringe=first['instance']['actor10_fringe']
    thick=first['shape_mass']['groups']['thick_road']['static_mass_share']
    env_share=first['instance']['independent_static_in_car_core_gray']['environment_rgb_share']
    table=''
    for raw in RAWS:
        for c in CASES:
            depth=next(x for x in d['depth_metrics'] if x['model']=='added5k' and x['raw']==raw and x['case']==c)
            row=next(x for x in d['rows'] if x['model']=='added5k' and x['raw']==raw and x['case']==c)
            table+=f'<tr><td>{raw}</td><td>{c}</td><td>{depth["road_error_m"]["p90"]:.3f} m</td><td>{depth["depth_std_m"]["p90"]:.3f} m</td><td>{row["sh0_mae_gray"]:.2f}</td><td>{row["instance"]["actor10_core"]["static"]*100:.2f}%</td></tr>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新视角四项诊断 · scene-065</title>
<style>:root{color-scheme:dark;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#0c1420;color:#e5edf6}*{box-sizing:border-box}body{margin:0}main{max-width:1500px;margin:auto;padding:30px 22px 60px}h1{font-size:30px;margin:4px 0 12px}h2{font-size:23px;margin:0 0 16px}p{line-height:1.75;color:#adbed0;margin:9px 0}a{color:#80d9c0}section{background:#142131;border:1px solid #2a4055;border-radius:16px;padding:22px;margin-top:24px}.lead{font-size:18px;color:#dce8f4}.badge{display:inline-block;border:1px solid #36536a;border-radius:20px;padding:5px 12px;margin:10px 8px 0 0;color:#99dec9}.toolbar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:16px 0}.toolbar label{display:flex;gap:9px;align-items:center;color:#acc2d7}select,button{font:inherit;background:#1d3043;color:#e5edf6;border:1px solid #4b6b85;border-radius:8px;padding:10px 12px;max-width:100%}button{cursor:pointer}.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}figure{margin:0;min-width:0}figcaption{color:#adc3d8;padding:8px 2px}img{width:100%;display:block;border-radius:8px}figure a{display:block}.diagram{overflow:auto}.diagram img{min-width:650px}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.stat{background:#1b3041;padding:18px;border-radius:10px}.stat b{display:block;font-size:25px;color:#a3e3ce}.stat span{color:#acc0d2;font-size:14px}.note{font-size:14px;color:#8da9bf}#plot{height:620px;width:100%}.table{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:11px 13px;border-bottom:1px solid #32485c;text-align:left}th{color:#9cbbd4;font-weight:500}summary{cursor:pointer;color:#a4c2dc}details img{margin:15px 0}.disclaimer{border-top:1px solid #2a4055;margin-top:26px;padding-top:18px;font-size:13px}code{overflow-wrap:anywhere;color:#add9e6}.legend{height:32px;display:flex;align-items:center;gap:12px;color:#a8bed2;font-size:13px}.bar{height:9px;width:180px;background:linear-gradient(90deg,#30123b,#466be3,#26c8d0,#a4fc3b,#f9ba38,#e4470b,#7a0403);border-radius:5px}.magma{background:linear-gradient(90deg,#000004,#3b0f70,#8c2981,#de4968,#fe9f6d,#fcfdbf)}@media(max-width:800px){main{padding:22px 12px}section{padding:16px}.grid3{grid-template-columns:1fr}.grid2{grid-template-columns:1fr}.stats{grid-template-columns:1fr}h1{font-size:25px}#plot{height:500px}.toolbar label{flex-wrap:wrap}select{font-size:15px}.diagram img{min-width:650px}}</style>
<main><h1>新视角四项诊断</h1><p>scene-065 · 无编辑原生场景 · raw119 / raw194 · 原机位与横移 ±1 米</p><p class="lead">道路表面厚度与白车自身的分层拖影同时存在。移除高阶球谐后，主要结构问题仍保留。</p><span class="badge">366 次只读 raster</span><span class="badge">12 张历史图逐像素复现</span><span class="badge">新增训练 0</span>
<div class="toolbar"><label>模型<select id="model"><option value="added5k">三摄完整场景 · 已有 5K</option><option value="s1">原最佳 S1 · 10K</option></select></label><label>时刻<select id="raw"><option value="119">raw119</option><option value="194">raw194</option></select></label><a href="../S1_novel_view_diagnosis_20261207/index.html">此前诊断与 5K 方案</a></div>
<div class="diagram"><img src="architecture.svg" alt="权重和同状态相机进入原生渲染，输出四组诊断，再进行几何与外观归因"></div>
<section><h2>1. 深度检查</h2><div class="toolbar"><label>图层<select id="depth_kind"><option value="depth_full">完整场景深度</option><option value="std_full">完整场景射线深度标准差</option><option value="depth_static">独立静态深度</option><option value="depth_actor10">独立白车深度</option><option value="std_actor10">独立白车射线深度标准差</option><option value="full">完整 RGB</option></select></label></div><div class="grid3" id="depth_grid"></div><div class="legend"><span id="depth_lo">0 m</span><span class="bar" id="depth_bar"></span><span id="depth_hi">50 m</span></div><p>深度采用透明度归一化的光学 z；标准差描述同一像素内不同高斯中心深度的分散程度。深色遮罩表示 α≤0.5。均值深度、深度分布与实测残差共同检查。</p><details><summary>RGB、深度、射线标准差与稀疏 LiDAR 对照</summary><img id="depth_contact" alt="三机位深度对照"></details></section>
<section><h2>2. 高斯中心、尺度与朝向</h2><div class="toolbar"><label>对象<select id="shape"><option value="road">道路附近高斯</option><option value="static">完整静态视锥</option><option value="actor10">最近白色 SUV · A9 / actor10</option><option value="actor8">右侧白色皮卡 · actor8</option></select></label><label>显示<select id="shape_style"><option value="both">中心与 2σ 椭球</option><option value="centers">仅中心</option><option value="axes">中心与主轴</option></select></label><button id="reset_plot">复位视角</button></div><div id="plot"></div><p class="note">单位：米。点为高斯中心；椭球半轴为真实 2σ，朝向来自实际四元数。展示大尺度、高长短比及固定随机样本，鼠标可旋转和缩放。</p><div class="grid3" id="mass_grid"></div><p>下图分别显示厚道路高斯（法向 σ&gt;5cm）、大尺度道路高斯（最大 σ&gt;0.5m）和高长短比道路高斯（&gt;10）的可见 αT；全部其他高斯与遮挡顺序保留。</p></section>
<section><h2>3. 只使用零阶球谐颜色</h2><div class="toolbar"><label>机位<select id="case"><option value="yaw+0">原机位</option><option value="lat-1">横移 −1m</option><option value="lat+1">横移 +1m</option></select></label></div><div class="grid3" id="sh_grid"></div><div class="legend"><span>颜色差 0</span><span class="bar magma"></span><span>15 灰阶</span></div><p id="sh_metrics"></p><p>静态与车辆同时设为 SH0，保留原阴影与环境图；12 组深度、透明度逐位相等。白车侧缘和道路拖影仍存在。</p></section>
<section><h2>4. 独立背景与最近白车</h2><div class="toolbar"><label>实例<select id="actor"><option value="actor10">白色 SUV · A9 / actor10</option><option value="actor8">右侧白色皮卡 · actor8</option></select></label><label>对照<select id="instance_kind"><option value="only">独立实例</option><option value="contribution">完整场景中的可见贡献</option><option value="static_only">独立静态背景（含环境）</option><option value="static_raw">独立静态高斯 RGB</option><option value="static_env">独立背景的环境透射项</option><option value="static_contribution">完整场景中的静态贡献</option><option value="static_alphaT">完整场景中的静态 αT</option></select></label></div><div class="grid3" id="instance_grid"></div><p>独立实例会移除其他高斯；可见贡献保留完整场景的遮挡。白车自身侧缘拖影在独立渲染中仍存在，独立背景中的车形灰块再分解为静态高斯与环境透射两项。</p><details><summary>完整六组分量对照</summary><img id="decomposition_contact" alt="RGB、独立背景、独立白车及可见贡献对照"></details></section>
<section><h2>诊断结果与下一步</h2><div class="stats"><div class="stat"><b>THICK</b><span>raw119 / +1m：厚道路核占静态可见质量</span></div><div class="stat"><b>CORE</b><span>白车高透明度核心：静态可见质量</span></div><div class="stat"><b>FRINGE</b><span>白车半透明边缘：静态可见质量</span></div></div><p>车辆侧缘拖影需要在车辆规范空间中修正表面、深度分布与附着的背景颜色；道路需要控制法向厚度，并让正确表面接管实际可见贡献。共享环境图需限制到可靠天空监督，避免作为前景和地面缺口的颜色容器。</p><div class="table"><table><thead><tr><th>时刻</th><th>机位</th><th>道路误差 P90</th><th>道路射线标准差 P90</th><th>SH0 全图差（灰阶）</th><th>白车核心静态 αT</th></tr></thead><tbody>TABLE</tbody></table></div><p>数值表：已有三摄 5K。原 S1 的全部对照可在上方切换，明细见 <a href="diagnosis.json">诊断 JSON</a>、<a href="shape_metrics.json">尺度与朝向统计</a>、<a href="instance_metrics.json">白车分解统计</a>。</p></section>
<p class="disclaimer">免责声明：当前检查覆盖两个回归时刻、前视与 ±1m 平移；新机位没有对应实拍 RGB 真值。道路误差只在稀疏静态 LiDAR 支持域归约，射线深度标准差不等同于单个高斯厚度。3D 中心统计按视锥计数，另以 αT 检查实际可见贡献；高长短比可用于正确的薄表面，不单凭该比值判错。独立背景暴露了原车遮挡区域，不能把其全部灰块直接等同于完整场景泄漏。图审为 Codex 观察，人工 verdict 保持空；本轮未实施新 5K 训练。</p></main>
<script src="plotly.min.js"></script><script src="geometry_data.js"></script><script src="viewer_data.js"></script><script>
const $=s=>document.getElementById(s),cases=['lat-1','yaw+0','lat+1'],labels=['横移 −1m','原机位','横移 +1m'];
function src(kind,c){return `images/${$('model').value}/${$('raw').value}_${c}_${kind}.png`}
function grid(id,kinds,cases0=cases,titles=labels){$(id).innerHTML=kinds.map((k,i)=>`<figure><figcaption>${titles[i]}</figcaption><a href="${src(k,cases0[i])}" target="_blank"><img src="${src(k,cases0[i])}" alt="${titles[i]}" loading="eager"></a></figure>`).join('')}
function update(){const m=$('model').value,r=$('raw').value,c=$('case').value,k=$('depth_kind').value;grid('depth_grid',cases.map(()=>k));$('depth_bar').className='bar'+(k.startsWith('std')?' magma':'');$('depth_lo').textContent=k==='full'?'RGB':'0 m';$('depth_hi').textContent=k.startsWith('std')?(k==='std_actor10'?'1.5 m':'3 m'):(k==='full'?'':'50 m');$('depth_contact').src=`depth_${m}_${r}.jpg`;grid('sh_grid',['full','sh0','sh0_diff'],[c,c,c],['原生高阶球谐','仅零阶球谐','平均绝对颜色差']);let row=DATA.rows.find(x=>x.model===m&&x.raw==r&&x.case===c);$('sh_metrics').textContent=`全图 MAE ${row.sh0_mae_gray.toFixed(2)} 灰阶；白车轮廓内 ${row.white_car_sh0_mae_gray.toFixed(2)} 灰阶。`;let ik=$('instance_kind').value;if(['only','contribution'].includes(ik))ik=$('actor').value+'_'+ik;grid('instance_grid',cases.map(()=>ik));$('decomposition_contact').src=`decomposition_${m}_${r}.jpg`;grid('mass_grid',['thick_road_mass','large_road_mass','elongated_road_mass'],[c,c,c],['法向 σ > 5cm · αT','最大 σ > 0.5m · αT','长短比 > 10 · αT']);updatePlot()}
function updatePlot(){let key=`${$('model').value}_${$('raw').value}_${$('shape').value}`,g=GEOMETRY[key],style=$('shape_style').value;if(!g)return;let traces=[];let centers=g.centers;traces.push({type:'scatter3d',mode:'markers',x:centers.map(p=>p[0]),y:centers.map(p=>p[1]),z:centers.map(p=>p[2]),marker:{size:1.6,color:'#6eaad7',opacity:.45},name:'高斯中心',hoverinfo:'skip'});if(style!=='centers'){let x=[],y=[],z=[],text=[];let circle=Array.from({length:25},(_,i)=>i*Math.PI/12);g.ellipsoid_centers.forEach((p,j)=>{let s=g.sigma_m[j],a=g.axes[j];let coords=style==='axes'?[[0],[1],[2]]:[[0,1],[0,2],[1,2]];coords.forEach(dims=>{let vv=style==='axes'?[-1,1]:circle;vv.forEach(t=>{let q=p.slice();for(let h=0;h<3;h++){q[h]+=style==='axes'?2*s[dims[0]]*a[h][dims[0]]*t:2*(s[dims[0]]*a[h][dims[0]]*Math.cos(t)+s[dims[1]]*a[h][dims[1]]*Math.sin(t))}x.push(q[0]);y.push(q[1]);z.push(q[2]);text.push(`row ${g.row_id[j]}<br>σ: ${s.map(v=>v.toFixed(3)).join(', ')} m<br>opacity ${g.opacity[j]}`)});x.push(null);y.push(null);z.push(null);text.push('')})});traces.push({type:'scatter3d',mode:'lines',x,y,z,text,hovertemplate:'%{text}<extra></extra>',line:{width:2,color:'#e4bd7f'},opacity:.65,name:style==='axes'?'2σ 主轴':'2σ 椭球'})}const car=$('shape').value.startsWith('actor');Plotly.react('plot',traces,{paper_bgcolor:'#142131',font:{color:'#c7d8e8'},margin:{l:0,r:0,t:8,b:0},showlegend:true,legend:{x:0,y:1},scene:{xaxis:{title:'右向 / m',gridcolor:'#30455a'},yaxis:{title:'前向 / m',gridcolor:'#30455a'},zaxis:{title:'上向 / m',gridcolor:'#30455a'},bgcolor:'#142131',aspectmode:'data',camera:{eye:car?{x:1.6,y:-1.8,z:1.1}:{x:1.0,y:-1.6,z:1.1}}},uirevision:key+'_'+style},{responsive:true,displaylogo:false,modeBarButtonsToRemove:['sendDataToCloud']})}
for(let id of ['model','raw','depth_kind','case','actor','instance_kind'])$(id).addEventListener('change',update);for(let id of ['shape','shape_style'])$(id).addEventListener('change',updatePlot);$('reset_plot').onclick=()=>Plotly.relayout('plot',{'scene.camera':{eye:{x:1.6,y:-1.8,z:1.1}}});update();
</script></html>'''
    page=page.replace('白车半透明边缘：静态可见质量','移除白车后的核心投影：环境项 RGB 比例')
    page=page.replace('THICK',f'{thick*100:.1f}%').replace('CORE',f'{core["static"]*100:.2f}%').replace('FRINGE',f'{env_share*100:.1f}%').replace('TABLE',table)
    page=page.replace("Plotly.react('plot',traces", "window.plotReady=Plotly.react('plot',traces")
    page=page.replace("title:'右向 / m'", "title:{text:'相机右向 / m'}").replace("title:'前向 / m'", "title:{text:'相机前向 / m'}").replace("title:'上向 / m'", "title:{text:'相机上向 / m'}")
    page=page.replace("camera:{eye:car?{x:1.6,y:-1.8,z:1.1}", "camera:{eye:car?(innerWidth<600?{x:2.3,y:-2.6,z:1.6}:{x:1.6,y:-1.8,z:1.1})")
    (HERE/'index.html').write_text(page,encoding='utf-8')
    (HERE/'viewer_data.js').write_text('window.DATA='+json.dumps(d,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    write(HERE/'image_paths.json',images)


def main():
    ims=assets();i=instance_metrics();d=diagnosis(i);architecture();html_report(d,ims)
    print('REPORT_READY',len(ims))


if __name__=='__main__':main()
