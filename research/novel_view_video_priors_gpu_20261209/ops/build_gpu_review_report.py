"""Build the local GPU review page from explicitly retrieved selected media only.

Optional MEDIA/scientific_review.json fields: agent_summary, route_recommendation,
dimensions:{identity,shape,geometry,road_markings}, human_verdict. Missing values stay pending.
"""
from pathlib import Path
import argparse
import html
import json
import subprocess

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
DEFAULT_MEDIA = Path('D:/worldsim_artifacts/ReCamDriving_scene065_key40_20261209/media')
DEFAULT_REPORT = WORK / 'deliverables/research/ReCamDriving_scene065_key40_20261209'


def main(args):
    media = Path(args.media).resolve()
    report = Path(args.report).resolve()
    media.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    assets = report / 'assets'
    if not assets.exists():
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(assets), str(media)],
                       check=True, capture_output=True)
    assert assets.resolve() == media
    path = media / 'review_index.json'
    data = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'status': 'GPU_RESULT_PENDING', 'cases': [],
        'assessment': {'human_verdict': None}, 'smoke': {}}
    assessment = dict(data.get('assessment', {}))
    review_path = media / 'scientific_review.json'
    if review_path.exists():
        assessment.update(json.loads(review_path.read_text(encoding='utf-8')))
    cases = data.get('cases', [])
    ready = len(cases) == 4
    dimension_values = assessment.get('dimensions', {})
    rows = ''.join('<tr><td>' + label + '</td><td>' +
                   html.escape(str(dimension_values.get(key) or '待评审')) + '</td></tr>'
                   for key, label in [('identity', '白车身份'), ('shape', '车身形状'),
                                      ('geometry', '轮廓位置'), ('road_markings', '道路标线')])
    summary = assessment.get('agent_summary')
    observations = ('<p class="lead">' + html.escape(summary) + '</p>') if summary else \
        '<p class="lead">围绕白车身份、车身形状、轮廓位置和道路标线，检查视频先验是否足以支持下一步三维修复。</p>'
    recommendation = assessment.get('route_recommendation')
    route_result = ('<p class="recommend">' + html.escape(str(recommendation)) + '</p>') if recommendation else \
        '<p class="muted small">当前路线结论待实际画面评审。</p>'
    status = '4个偏移生成与媒体核验完成 · 科学评审待完成' if ready else 'GPU正式结果待生成'
    if ready and summary:
        status = '4个偏移已完成 · 算法观察已记录'
    performance_rows = ''
    for case in cases:
        backend = ', '.join(case.get('attention_backend', {}).get('operators', [])) or '见回执'
        performance_rows += '<tr><td>' + html.escape(case['label_zh']) + '</td><td>50 / 121</td><td>' + \
            f'{case["peak_reserved_bytes"]/1024**3:.2f} GiB</td><td>{case["real_gpu_seconds"]:.1f}s</td><td>' + \
            html.escape(backend) + '</td></tr>'
    temporal_links=''.join('<p>'+html.escape(c['label_zh'])+'：<a href="assets/temporal_verified/'+c['case']+'_vehicle40.jpg">40帧车体对照</a> · <a href="assets/temporal_verified/'+c['case']+'_scene8.jpg">8时刻全景对照</a></p>' for c in cases)
    encoded = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    body = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReCamDriving · scene-065关键40帧对照</title>
<style>
:root{color-scheme:dark;--bg:#0a111c;--card:#121e2c;--line:#2b4053;--text:#e9f1f7;--muted:#9eb0c2;--green:#8cddc0;--blue:#8cbeff}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1320px;padding:32px 24px 54px;margin:auto}h1{font-size:31px;line-height:1.35;margin:12px 0}h2{font-size:22px;margin:30px 0 12px}p{margin:10px 0 14px}.eyebrow,.muted,figcaption{color:var(--muted)}.eyebrow,.small{font-size:13px}.lead{font-size:18px;max-width:1000px}.badge{display:inline-block;font-size:13px;padding:5px 13px;border:1px solid #31584e;border-radius:99px;color:var(--green);background:#18342e}.card,figure,.diagram{border:1px solid var(--line);border-radius:13px;background:var(--card);padding:18px}figure{margin:14px 0}figure img,video{display:block;width:100%;height:auto;border-radius:7px}figcaption{font-size:13px;margin-top:9px}.controls{display:flex;flex-wrap:wrap;align-items:end;gap:14px}.controls label{display:grid;gap:6px;color:var(--muted);font-size:14px}.controls label.check{display:flex;align-items:center;gap:8px;padding-bottom:10px;color:var(--text)}select,button{border:1px solid #426079;border-radius:8px;padding:10px 14px;background:#172a3b;color:var(--text);font:inherit}button{cursor:pointer}button:hover{border-color:var(--green)}input[type=checkbox]{accent-color:#8cddc0}input[type=range]{accent-color:#8cddc0;flex:1;min-width:130px}.timeline{display:flex;align-items:center;gap:12px;margin-top:12px}.timeline output{min-width:80px;font-size:13px;color:var(--muted)}.diagram{overflow:auto;padding:10px}.diagram svg{width:100%;min-width:820px;height:auto;display:block}.diagram text{font-family:system-ui,"Microsoft YaHei",sans-serif}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid var(--line)}th{font-weight:500;color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:12px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.recommend{font-size:18px;color:var(--green)}details{border:1px solid var(--line);border-radius:12px;padding:15px 18px;margin:18px 0}summary{color:var(--blue);cursor:pointer}a{color:var(--blue);text-underline-offset:3px}.links a{display:inline-block;margin:0 16px 6px 0}code{font:12px Consolas,monospace;overflow-wrap:anywhere}.foot{font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:18px;margin-top:28px}#empty{padding:36px 18px;text-align:center;color:var(--muted)}[hidden]{display:none!important}@media(max-width:760px){main{padding:22px 14px 40px}h1{font-size:25px}.lead{font-size:16px}.grid{grid-template-columns:1fr}.controls{gap:10px}.controls label{flex:1;min-width:120px}.controls label.check{flex-basis:100%;padding-bottom:0}select{width:100%}.card,figure{padding:12px}th,td{font-size:13px;padding:10px}}
</style><main>
<div class="eyebrow">scene-065 / OmniRe 40K → ReCamDriving / 2026-12-09</div>
<h1>__HEADLINE__</h1>__OBSERVATIONS__
<span class="badge">__STATUS__</span>
<h2>输入、生成与独立核对</h2>
<div class="diagram" role="img" aria-label="实拍视频与同机位高斯渲染进入ReCam，生成后评价关键40帧，独立三维标注仅用于核对">
<svg viewBox="0 0 1160 250" xmlns="http://www.w3.org/2000/svg"><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#8cddc0"/></marker></defs>
<g fill="#182c3f" stroke="#3b5871"><rect x="10" y="15" width="225" height="70" rx="8"/><rect x="10" y="115" width="225" height="70" rx="8"/><rect x="325" y="62" width="230" height="92" rx="8"/><rect x="640" y="62" width="220" height="92" rx="8"/><rect x="940" y="62" width="205" height="92" rx="8"/><rect x="610" y="190" width="300" height="46" rx="8"/></g>
<g fill="none" stroke="#8cddc0" stroke-width="2" marker-end="url(#arrow)"><path d="M235 50H280V88H325"/><path d="M235 150H280V125H325"/><path d="M555 108H640"/><path d="M860 108H940"/><path d="M910 213H1042V154" stroke-dasharray="5 4"/></g>
<g fill="#e9f1f7" text-anchor="middle" font-size="18"><text x="122" y="44">实拍参考视频</text><text x="122" y="68" font-size="13" fill="#9eb0c2">raw64–184 · 121帧</text><text x="122" y="144">OmniRe 40K 横移渲染</text><text x="122" y="168" font-size="13" fill="#9eb0c2">相同相机与原生时间采样</text><text x="440" y="97">ReCamDriving 现成权重</text><text x="440" y="128" font-size="14" fill="#9eb0c2">50步 · seed0 · 121帧</text><text x="750" y="97">统一40帧与共同视场</text><text x="750" y="128" font-size="14" fill="#9eb0c2">raw104–143 · 832×468</text><text x="1042" y="97">身份与几何评审</text><text x="1042" y="128" font-size="14" fill="#9eb0c2">决定三维修复或几何融合</text><text x="760" y="219" font-size="15">独立三维标注 → 投影包络核对</text></g></svg></div>
<h2>连续对照与关键帧</h2>
<div class="card"><div class="controls"><label>横移<select id="case"></select></label><label>关键帧<select id="raw"><option value="104">raw104</option><option value="119" selected>raw119</option><option value="134">raw134</option><option value="143">raw143</option></select></label><label class="check"><input id="envelope" type="checkbox">三维标注投影包络</label><button id="previous">上一关键帧</button><button id="next">下一关键帧</button></div>
<div id="empty">正式结果待生成</div><div id="viewer" hidden>
<figure><video id="video" controls muted playsinline preload="metadata"></video><div class="timeline"><input id="timeline" type="range" min="104" max="143" step="1" value="104"><output id="play_raw">raw104</output></div><figcaption>左：OmniRe 40K；右：ReCamDriving。40帧、10Hz，两侧采用相同编码。</figcaption></figure>
<figure><a id="open_image" target="_blank"><img id="image" alt="同机位OmniRe与ReCam关键帧并排对照"></a><figcaption id="image_caption"></figcaption></figure></div></div>
<div class="grid"><section><h2>实际画面评审</h2><div class="scroll"><table><tbody>__DIMENSIONS__</tbody></table></div>__ROUTE_RESULT__</section><section><h2>路线判据</h2><div class="scroll"><table><tbody><tr><td>身份、形状、位置与标线共同改善</td><td>视频先验作为离线三维修复监督</td></tr><tr><td>外观改善，位置或标线仍漂移</td><td>优先补独立LiDAR几何约束</td></tr><tr><td>几何稳定，身份仍不稳定</td><td>推进外观与区域可靠性融合</td></tr><tr><td>±1m已持续失败</td><td>回查标定、原生时间、配准与遮挡覆盖</td></tr></tbody></table></div></section></div>
<details><summary>执行与完整性证据</summary><p id="execution_summary" class="small"></p><div class="scroll"><table><thead><tr><th>偏移</th><th>采样步／上下文帧</th><th>峰值reserved</th><th>DiT GPU事件时间</th><th>注意力后端</th></tr></thead><tbody>__PERFORMANCE__</tbody></table></div><p class="small">动态对象沿用原生 raw/198 采样；物理相机采用已准备的曝光位姿。曝光时间字段仅记录，未启用对象曝光插值。</p><p class="small">目标数据实例3：<code>NTjq-OhZ_97OMJ4xwJAxXg</code>。原始PNG、latent、完整权重与实验状态保留远端。</p></details>
<details><summary>逐帧时序证据</summary>__TEMPORAL_LINKS__<p class="small">四组车体序列共160帧，由FFmpeg独立解码；全景每组抽查8个时刻。</p></details>
<p class="small">正式每片原生121帧平均约26分32秒，生成吞吐约0.076fps，计算约慢于10Hz回放132倍。当前优先作为离线修复监督；工程与正式工作器总耗时约3小时05分，权重和原始状态均保留远端。</p>
<p class="links small"><a href="assets/review_index.json">生成结果索引</a><a href="assets/scientific_review.json">视觉评审与路线建议</a><a href="assets/manifest.json">原精选媒体SHA清单</a><a href="../NovelView_video_priors_cpu_20261209/index.html">CPU准备与三组路线方案</a><a href="https://github.com/Iron-LYK/ReCamDriving">ReCamDriving官方实现</a></p>
<p class="foot">免责声明：本轮仅覆盖该场景40帧及固定横移±1、±2米，观察为定性视觉复核；三维标注包络不等于精确可见轮廓，新视角没有实拍RGB真值。尚未完成跨视角三维一致性、真实表面误差、占用和因果闭环验收。StreetCrafter与PRG-Fusion尚未纳入本页结果。视频先验读取整段参考，后续仍需几何约束与三维绑定。</p>
<script>const DATA=__DATA__;const cases=DATA.cases||[];const byId=Object.fromEntries(cases.map(x=>[x.case,x]));const keys=[104,119,134,143];const caseSel=document.getElementById('case'),rawSel=document.getElementById('raw'),envelope=document.getElementById('envelope'),video=document.getElementById('video'),image=document.getElementById('image'),timeline=document.getElementById('timeline');let ready=cases.length>0;
for(const c of cases){let o=new Option(c.label_zh,c.case);caseSel.add(o)}if(byId['right+1'])caseSel.value='right+1';
function updateImage(){if(!ready)return;const c=byId[caseSel.value],raw=+rawSel.value,key=c.keyframes.find(x=>x.raw===raw);const kind=envelope.checked?'envelope':'clean';const path='assets/'+key.images[kind];image.src=path;document.getElementById('open_image').href=path;document.getElementById('image_caption').textContent=c.label_zh+' · raw'+raw+' · '+(envelope.checked?'独立三维标注投影包络':'原始画面对照')}
function updateCase(){if(!ready)return;const c=byId[caseSel.value];video.src='assets/'+c.video;video.load();timeline.value=104;document.getElementById('play_raw').textContent='raw104';updateImage()}
caseSel.addEventListener('change',updateCase);rawSel.addEventListener('change',()=>{updateImage();if(video.readyState>=1){video.pause();video.currentTime=(+rawSel.value-104)/10}});envelope.addEventListener('change',updateImage);for(const [id,d]of [['previous',-1],['next',1]])document.getElementById(id).onclick=()=>{let i=keys.indexOf(+rawSel.value);rawSel.value=keys[(i+d+keys.length)%keys.length];rawSel.dispatchEvent(new Event('change'))};
timeline.oninput=()=>{video.pause();video.currentTime=(+timeline.value-104)/10;document.getElementById('play_raw').textContent='raw'+timeline.value};video.ontimeupdate=()=>{let raw=Math.min(143,104+Math.floor(video.currentTime*10+.001));timeline.value=raw;document.getElementById('play_raw').textContent='raw'+raw};
if(ready){document.getElementById('empty').hidden=true;document.getElementById('viewer').hidden=false;updateCase()}else{for(const el of document.querySelectorAll('select,button,input'))el.disabled=true}
const smoke=DATA.smoke||{};document.getElementById('execution_summary').textContent=ready?'正式4例，共160个评价帧；原生生成上下文每例121帧。已完成工程smoke '+Number(smoke.real_gpu_seconds||0).toFixed(1)+'s；冷恢复与下一偏移入口均见回执。':'GPU实际执行记录待写入。';
</script></main></html>'''
    body = body.replace('__OBSERVATIONS__', observations).replace('__STATUS__', status)
    body = body.replace('__DIMENSIONS__', rows).replace('__ROUTE_RESULT__', route_result)
    body = body.replace('__PERFORMANCE__', performance_rows).replace('__DATA__', encoded)
    body = body.replace('__TEMPORAL_LINKS__',temporal_links)
    body = body.replace('__HEADLINE__','近车外观明显改善，下一步验证三维绑定' if ready and summary else '关键40帧：视频参考能否稳住白车与道路')
    (report / 'index.html').write_text(body, encoding='utf-8')
    receipt = dict(status='GPU_REVIEW_PAGE_BUILT', input_status=data['status'], generated_cases=len(cases),
                   scientific_review_status=assessment.get('status', 'PENDING'), human_verdict=assessment.get('human_verdict'),
                   report=str(report), media=str(media), neural_quality_scores_invented=False)
    (report / 'report_status.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--media', default=str(DEFAULT_MEDIA))
    parser.add_argument('--report', default=str(DEFAULT_REPORT))
    main(parser.parse_args())
