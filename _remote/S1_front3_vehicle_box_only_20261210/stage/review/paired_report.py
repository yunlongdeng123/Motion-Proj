"""Compare complete, identically keyed held-out frames and render a local-file viewer."""
import argparse
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_bytes())


def build(folder):
    arms={arm:read(folder/arm/'manifest.json') for arm in ('control','trial')}
    assert arms['control']['binding']['step']==arms['trial']['binding']['step']
    indexed={arm:{(r['raw'],r['camera']):r for r in result['rows']} for arm,result in arms.items()}
    expected={(r,c) for r in range(4,199,5) for c in ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')}
    assert all(set(v)==expected and len(arms[k]['rows'])==len(expected) for k,v in indexed.items())
    geometry={arm:read(folder/f'geometry_{arm}.json')['regions']['central'] for arm in arms}
    out=[]
    for key in sorted(expected):
        a,b=[indexed[arm][key] for arm in ('control','trial')]
        assert a['actual_sha256']==b['actual_sha256'] and a['valid_pixels']==b['valid_pixels']
        for arm,row in [('control',a),('trial',b)]:
            assert (folder/arm/row['image']).is_file() and (folder/arm/row['actual']).is_file()
        out.append(dict(raw=key[0],camera=key[1],actual='trial/'+b['actual'],control='control/'+a['image'],trial='trial/'+b['image'],
            control_db=a['valid_psnr_db'],trial_db=b['valid_psnr_db'],delta_db=b['valid_psnr_db']-a['valid_psnr_db'],
            control_region=a.get('artifact_region',a.get('background_region')),trial_region=b.get('artifact_region',b.get('background_region'))))
    summary={}
    for camera in ['all','CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']:
        subset=[r for r in out if camera=='all' or r['camera']==camera]
        summary[camera]={k:statistics.mean(r[k] for r in subset) for k in ('control_db','trial_db','delta_db')}
        summary[camera].update(views=len(subset),improved=sum(r['delta_db']>0 for r in subset),regressed=sum(r['delta_db']<0 for r in subset))
    result=dict(step=arms['trial']['binding']['step'],training_checkpoint={k:v['binding']['source_checkpoint_sha256'] for k,v in arms.items()},
                geometry=geometry,summary=summary,rows=out)
    payload=json.dumps(result,ensure_ascii=False,allow_nan=False)
    (folder/'paired_scores.json').write_text(payload+'\n',encoding='utf-8')
    html='''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>S1 三摄车辆框 · 逐帧对比</title>
<style>:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0c1721;color:#e1edf3;font:16px/1.6 "Segoe UI","Microsoft YaHei UI",sans-serif}main{max-width:1280px;margin:auto;padding:24px}h1{font-size:clamp(23px,4vw,36px)}a{color:#8ce0d3}.flow{display:flex;align-items:center;flex-wrap:wrap;gap:9px}.flow span,select{background:#203646;border:1px solid #435e70;border-radius:6px;padding:5px 9px}.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:14px 0}img{width:100%;height:auto;display:block}label{display:inline-block;margin:8px 10px 0 0}table{border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #395367;padding:5px 10px}#region{white-space:pre-wrap}select{color:inherit;font:inherit}p{margin:10px 0}.scroll{overflow:auto}@media(max-width:700px){main{padding:12px}.images{grid-template-columns:1fr}figure{margin:5px 0}}</style>
<main><h1 id="title"></h1><div class="flow"><span>原始 S1 静态种子</span>→<span>采集帧扩张车辆框</span>→<span>相同三摄日程</span>→<span>117 张留出图</span></div>
<label>时刻 <select id="raw"></select></label><label>相机 <select id="cam"><option value="CAM_FRONT">正前</option><option value="CAM_FRONT_LEFT">左前</option><option value="CAM_FRONT_RIGHT">右前</option></select></label>
<div class="images"><figure><figcaption>实拍</figcaption><img id="actual" alt="实拍整帧"></figure><figure><figcaption>三摄 S1 基线</figcaption><img id="control" alt="基线整帧"></figure><figure><figcaption>仅增加采集帧车辆框过滤</figcaption><img id="trial" alt="车辆框过滤整帧"></figure></div><p id="scores"></p><p id="region"></p>
<div class="scroll"><table><thead><tr><th>有效像素 PSNR</th><th>基线</th><th>车辆框版</th><th>差值</th><th>上升 / 下降</th></tr></thead><tbody id="groups"></tbody></table></div><p id="near"></p><a href="paired_scores.json">逐图指标与诊断区域</a></main>
<script>const d=__DATA__,el=id=>document.getElementById(id);el('title').textContent='三摄 S1 · '+d.step/1000+'K 逐帧对比';for(let i=4;i<199;i+=5)el('raw').add(new Option('raw'+String(i).padStart(3,'0'),i));el('raw').value=39;el('cam').value='CAM_FRONT_LEFT';
function update(){const r=d.rows.find(x=>x.raw==el('raw').value&&x.camera==el('cam').value);for(const k of ['actual','control','trial'])el(k).src=r[k];el('scores').textContent='有效像素 PSNR　'+r.control_db.toFixed(2)+' → '+r.trial_db.toFixed(2)+' dB';const a=r.control_region,b=r.trial_region;el('region').textContent=!a?'':a.strong_magenta_pixels!==undefined?'诊断区强品红像素　'+a.strong_magenta_pixels+' → '+b.strong_magenta_pixels+'　区域 MAE　'+a.region_mae_gray.toFixed(2)+' → '+b.region_mae_gray.toFixed(2):'诊断区 MAE　'+a.mae.toFixed(2)+' → '+b.mae.toFixed(2)+'　有深度位置 MAE　'+a.measured_mae.toFixed(2)+' → '+b.measured_mae.toFixed(2);}
el('cam').onchange=update;el('raw').onchange=update;update();const labels={all:'全部',CAM_FRONT:'正前',CAM_FRONT_LEFT:'左前',CAM_FRONT_RIGHT:'右前'};for(const [k,s] of Object.entries(d.summary)){const row=el('groups').insertRow();for(const v of [labels[k],s.control_db.toFixed(2),s.trial_db.toFixed(2),s.delta_db.toFixed(2),s.improved+' / '+s.regressed])row.insertCell().textContent=v}el('near').textContent='raw039 左前中央 5 m 内静态可见权重　'+[d.geometry.control,d.geometry.trial].map(g=>(100*g.static_nearer_than_5m_alpha_t).toFixed(2)+'%').join(' → ');</script></html>'''
    (folder/'index.html').write_text(html.replace('__DATA__',payload),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    build(p.parse_args().folder)
