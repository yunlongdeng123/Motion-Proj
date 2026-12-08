"""只把已取回的真实原生渲染加入对照工作台。"""
from pathlib import Path
import json,math
BASE=Path('C:/Users/dengyunlong/Desktop/worldsim_cursor/deliverables/research/OmniRe_scene065_gpu_20261208')
def main():
    query=BASE.parent/'OmniRe_scene065_pre_gpu_20261208/query_packets.json'
    distances={}
    if query.exists():
        packets=json.loads(query.read_text())['packets']
        centres={(p['raw'],s['camera']):[s['T_omnire_from_camera'][i][3] for i in range(3)] for p in packets if p['case']=='yaw+0' for s in p['cameras']}
        distances={(p['raw'],p['case'],s['camera']):math.dist(centres[p['raw'],s['camera']],[s['T_omnire_from_camera'][i][3] for i in range(3)]) for p in packets for s in p['cameras']}
    stages=[]
    for key,label in [('smoke','工程smoke'),('5k','正式5K'),('25k','正式25K'),('40k','正式40K')]:
        root=BASE/'results'/key;manifest=root/'render_complete.json'
        if not manifest.exists():continue
        data=json.loads(manifest.read_text());views=[]
        for row in data['views']:
            p=root/row['path'];assert (p/'rgb.png').is_file()
            item=dict(raw=row['raw'],case=row['case'],camera=row['camera'],rgb=str((p/'rgb.png').relative_to(BASE)).replace('\\','/'))
            if (row['raw'],row['case'],row['camera']) in distances:item['displacement_m']=distances[row['raw'],row['case'],row['camera']]
            for mode in ['sh0','background_independent','a9_independent','background_visible','a9_visible']:
                if (p/(mode+'.png')).exists():item[mode]=str((p/(mode+'.png')).relative_to(BASE)).replace('\\','/')
            for mode in ['rgb_gaussians','rgb_sky','rgb_sky_blend','opacity','bounded_environment','no_environment']:
                file=BASE/'diagnostics'/key/f'{row["raw"]}_{row["case"]}_{mode}.png'
                if row['camera']=='CAM_FRONT' and file.exists():item[mode]=file.relative_to(BASE).as_posix()
            views.append(item)
        stages.append(dict(key=key,label=label,views=views))
    assert stages,'No actual OmniRe renders retrieved'
    payload=json.dumps(stages,ensure_ascii=False).replace('</','<\\/')
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OmniRe 原生新视角</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0b141e;color:#e6eef8;font:16px/1.6 "Microsoft YaHei",sans-serif}main{max-width:1460px;margin:auto;padding:32px 24px}h1{font-size:34px;margin:8px 0}h2{font-size:19px}.muted{color:#9fb5cc}.badge{color:#8ce0bb}section{padding:22px;background:#142335;border:1px solid #314b64;border-radius:14px;margin:20px 0}.controls{display:flex;gap:16px;flex-wrap:wrap}.controls label{display:grid;gap:6px;color:#9fb5cc}select,button{font:inherit;background:#20374e;color:#eef5fc;border:1px solid #4b6b89;border-radius:7px;padding:10px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0}img{width:100%;display:block;aspect-ratio:3/2;object-fit:contain;background:#060c13;border-radius:10px}figcaption{color:#9fb5cc;font-size:14px;margin:8px 0}a{color:#9bd7ff}.flow{display:flex;align-items:center;justify-content:center;gap:18px;flex-wrap:wrap}.flow div{background:#203b51;padding:12px 20px;border-radius:8px}.flow span{color:#8ce0bb}input{width:100%;accent-color:#8ce0bb}.foot{font-size:13px;color:#99adc3}code{overflow-wrap:anywhere}@media(max-width:780px){main{padding:22px 14px}h1{font-size:26px}.pair{grid-template-columns:1fr}.controls label{flex:1;min-width:125px}section{padding:16px}}
</style><main><p class="muted">scene-065 · 原始场景 · 2026-12-08</p><h1>OmniRe 原生新视角</h1><p class="badge" id="stageLabel"></p>
<section><div class="flow" role="img" aria-label="原始日志到OmniRe权重，经同位姿查询输出实际RGB与分量"><div>同日志 RGB / LiDAR</div><span>→</span><div>OmniRe 场景图与权重</div><span>→</span><div>同位姿原生渲染</div><span>→</span><div>RGB / 深度 / 实例诊断</div></div></section>
<section><div class="controls"><label>权重阶段<select id="stage"></select></label><label>时刻<select id="raw"></select></label><label>相机<select id="camera"></select></label><label>视角<select id="pose"></select></label><label>左侧分量<select id="mode"></select></label><label>右侧参考<select id="reference"><option value="hugsim">HUGSIM</option><option value="added5k">既有三摄5K</option><option value="s1">原S1最佳10K</option></select></label></div></section>
<section><div class="pair"><figure><a id="largeLeft"><img id="left" alt="OmniRe实际原生渲染"></a><h2 id="leftTitle"></h2><figcaption id="leftCaption"></figcaption></figure><figure><a id="largeRight"><img id="right" alt="同位姿历史参考"></a><h2 id="rightTitle"></h2><figcaption>同一相机 K 与物理位姿 · 已有诊断归档</figcaption></figure></div><p class="muted" id="poseInfo"></p><div class="controls"><button id="prev">上一视角</button><button id="next">下一视角</button></div></section>
<section><h2>核对入口</h2><p>原机位 / 小横移 / 大位移分别查看。完整 RGB、SH0、独立背景、A9 与遮挡贡献按实际生成文件开放。</p><p><a href="../OmniRe_scene065_pre_gpu_20261208/index.html">冻结合同与HorizonForge参考</a> · <a href="https://github.com/ziyc/drivestudio">官方实现</a></p></section>
<p class="foot">免责声明：工程smoke用于验证训练、恢复和渲染入口，正式5K为中途权重，均不替代完整原生预算结论。OmniRe-noSMPL保留官方车辆与背景实现，行人走可变形节点。当前默认采用官方帧索引车辆状态，历史参考的曝光时序约定另列；不存在新视角实拍真值时，不计算伪真值PSNR。HorizonForge的扩散成片仅作定性参考，原S1与固定参考扩散未改动。</p></main>
<script>const STAGES=__DATA__;const $=s=>document.querySelector(s);let current;
function opts(id,values,preferred){const e=$(id);e.innerHTML='';for(const [value,text] of values){const o=document.createElement('option');o.value=value;o.textContent=text;e.append(o)}if(preferred!==undefined&&[...e.options].some(x=>x.value==preferred))e.value=preferred}
function stage(){current=STAGES.find(s=>s.key==$('#stage').value);opts('#raw',[...new Set(current.views.map(v=>v.raw))].map(x=>[x,'raw '+x]),119);raw()}
function raw(){opts('#camera',[...new Set(current.views.filter(v=>v.raw==$('#raw').value).map(v=>v.camera))].map(x=>[x,x.replace('CAM_FRONT_LEFT','左前视').replace('CAM_FRONT_RIGHT','右前视').replace('CAM_FRONT','前视')]),'CAM_FRONT');camera()}
function camera(){const rows=current.views.filter(v=>v.raw==$('#raw').value&&v.camera==$('#camera').value);opts('#pose',rows.map(v=>[v.case,v.case]),rows.some(v=>v.case=='lat+1')?'lat+1':'yaw+0');pose()}
function row(){return current.views.find(v=>v.raw==$('#raw').value&&v.camera==$('#camera').value&&v.case==$('#pose').value)}
function pose(){const v=row();const names={rgb:'完整RGB',sh0:'零阶球谐',background_independent:'独立背景',a9_independent:'独立A9',background_visible:'背景可见贡献',a9_visible:'A9可见贡献'};opts('#mode',Object.keys(names).filter(k=>v[k]).map(k=>[k,names[k]]),'rgb');draw()}
function draw(){const v=row(),m=$('#mode').value,ref=$('#reference').value;$('#left').src=v[m];$('#largeLeft').href=v[m];const right='../S1_novel_view_diagnosis_20261207/results/'+ref+'/'+String(v.raw).padStart(3,'0')+'_'+v.case+'_'+v.camera+'.png';$('#right').src=right;$('#largeRight').href=right;$('#leftTitle').textContent='OmniRe-noSMPL · '+current.label;$('#rightTitle').textContent=$('#reference').selectedOptions[0].textContent;$('#leftCaption').textContent=$('#mode').selectedOptions[0].textContent+' · 官方帧索引状态';$('#poseInfo').textContent='raw '+v.raw+' / '+$('#camera').selectedOptions[0].textContent+' / '+v.case;$('#stageLabel').textContent=current.label+' · 实际渲染 '+current.views.length+' 视图'}
opts('#stage',STAGES.map(s=>[s.key,s.label]),STAGES.at(-1).key);$('#stage').onchange=stage;$('#raw').onchange=raw;$('#camera').onchange=camera;$('#pose').onchange=pose;$('#mode').onchange=draw;$('#reference').onchange=draw;$('#prev').onclick=()=>{const e=$('#pose');e.selectedIndex=(e.selectedIndex+e.options.length-1)%e.options.length;pose()};$('#next').onclick=()=>{const e=$('#pose');e.selectedIndex=(e.selectedIndex+1)%e.options.length;pose()};stage();</script></html>'''
    note=BASE/'analysis_fragment.html'
    if note.exists():doc=doc.replace('<section><h2>核对入口</h2>',note.read_text(encoding='utf-8')+'<section><h2>核对入口</h2>')
    doc=doc.replace('工程smoke用于验证训练、恢复和渲染入口，正式5K为中途权重，均不替代完整原生预算结论。','正式5K是中途权重，完整预算为官方扩展40K。')
    doc=doc.replace('不存在新视角实拍真值时，不计算伪真值PSNR。','OmniRe使用199时刻/597图全部拟合，S1三摄5K使用140时刻/420图；预算和训练划分不同，不作等预算算法排名。不存在新视角实拍真值时，不计算伪真值PSNR。')
    doc=doc.replace('../S1_novel_view_diagnosis_20261207/results/','references/')
    doc=doc.replace('OmniRe 场景图与权重','背景 / 车辆 / 天空<br>OmniRe 场景图')
    doc=doc.replace('<option value="hugsim">HUGSIM</option>','<option value="hugsim">HUGSIM</option><option value="omnire5k">OmniRe 5K</option>')
    doc=doc.replace("const right='references/'","const right=ref==='omnire5k'?'results/5k/'+v.raw+'/'+v.case+'/'+v.camera+'/rgb.png':'references/'")
    doc=doc.replace('<option value="omnire5k">OmniRe 5K</option>', '<option value="omnire5k">OmniRe 5K</option><option value="actualrgb">实拍 RGB · 原机位</option>')
    doc=doc.replace("const right=ref==='omnire5k'", "const right=ref==='actualrgb'?'results/5k/native_factual/'+String(v.raw).padStart(3,'0')+'_'+['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT'].indexOf(v.camera)+'/gt.png':ref==='omnire5k'")
    doc=doc.replace("function pose(){const v=row();", "function pose(){const v=row();const gt=$('#reference option[value=actualrgb]');gt.disabled=v.case!=='yaw+0';if(gt.disabled&&$('#reference').value==='actualrgb')$('#reference').value='hugsim';")
    doc=doc.replace('input{width:100%;accent-color:#8ce0bb}', 'input{width:100%;accent-color:#8ce0bb}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #314b64;text-align:left}caption{text-align:left;color:#9fb5cc}')
    doc=doc.replace('.controls label{display:grid;gap:6px;', '.controls label{display:grid;grid-template-columns:minmax(0,1fr);max-width:100%;gap:6px;')
    doc=doc.replace('select,button{font:inherit;', 'select{min-width:0;max-width:100%}select,button{font:inherit;')
    doc=doc.replace("const names={rgb:'完整RGB',", "const names={rgb_gaussians:'高斯 RGB 贡献',rgb_sky:'环境图颜色',rgb_sky_blend:'环境图可见贡献',opacity:'总不透明度',rgb:'完整RGB',")
    doc=doc.replace("const names={rgb_gaussians:","const names={bounded_environment:'环境颜色限制到[0,1] · 诊断',no_environment:'去除环境贡献 · 诊断',rgb_gaussians:")
    doc=doc.replace('原S1最佳10K','原 S1：D＋影域修正 · 10K').replace('既有三摄5K','S1 三前视联合 · 5K')
    doc=doc.replace('function camera(){',"function poseLabel(c){return c==='yaw+0'?'原机位':c.startsWith('lat')?'横移 '+c.slice(3)+'m':c.startsWith('yaw')?'原地转头 '+c.slice(3)+'°':'绕车 '+c.slice(5)+'°'}function camera(){")
    doc=doc.replace('rows.map(v=>[v.case,v.case])','rows.map(v=>[v.case,poseLabel(v.case)])')
    doc=doc.replace("+' / '+v.case;$('#stageLabel')","+' / '+poseLabel(v.case)+(Number.isFinite(v.displacement_m)?' · 光心位移 '+v.displacement_m.toFixed(3)+'m':'');$('#stageLabel')")
    BASE.mkdir(parents=True,exist_ok=True);(BASE/'index.html').write_text(doc.replace('__DATA__',payload),encoding='utf-8')
    print('ACTUAL_RENDER_VIEWER_BUILT',[(x['key'],len(x['views'])) for x in stages])
if __name__=='__main__':main()
