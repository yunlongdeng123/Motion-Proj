"""构建 OmniRe 同机位横移工作台与深度对照。"""
from pathlib import Path
import json
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path('C:/Users/dengyunlong/Desktop/worldsim_cursor')
REPORT = WORK / 'deliverables/research/OmniRe_lateral_25k_20261208'
MAIN = WORK / 'deliverables/research/OmniRe_scene065_gpu_20261208'
PREVIOUS = WORK / 'deliverables/research/S1_novel_view_diagnosis_20261207'
DATA = Path('D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208/lateral25k')
FONT = 'C:/Windows/Fonts/msyh.ttc'
LATERAL = [-2, -1, -.5, -.25, -.1, 0, .1, .25, .5, 1, 2]
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def case(value):
    return f'lat{value:+g}' if value else 'yaw+0'


def publish_renders():
    manifest = read(DATA / 'render_complete.json')
    assert len(manifest['views']) == 198 and manifest['checkpoint_step'] == 25000
    paths = []
    for row in manifest['views']:
        destination = REPORT/'images/25k'/f'{row["raw"]:03}_{row["case"]}_{row["camera"]}.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA / row['path'] / 'rgb.png', destination)
        paths.append(destination.relative_to(REPORT).as_posix())
    (REPORT/'records').mkdir(exist_ok=True)
    for name in ['render_complete.json', 'parallel_capacity_passed.json', 'factual_native.json', 'sparse_depth_metrics.json']:
        shutil.copy2(DATA/name, REPORT/'records'/name)
    for raw in [4, 39, 119, 134, 170, 194]:
        for cam in range(3):
            destination = REPORT/'images/observed'/f'{raw:03}_{CAMERAS[cam]}.png'
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(DATA/'native_factual'/f'{raw:03}_{cam}'/'gt.png', destination)
            paths.append(destination.relative_to(REPORT).as_posix())
    return manifest, paths


def contacts():
    font = ImageFont.truetype(FONT, 17)
    for raw in [119, 194]:
        for sign, label in [(1, 'positive'), (-1, 'negative')]:
            values = [0, sign*.25, sign*.5, sign, sign*2]
            sheet = Image.new('RGB', (1600, 512), '#111e2c')
            draw = ImageDraw.Draw(sheet)
            for row, stage in enumerate(['5k', '25k']):
                for col, value in enumerate(values):
                    view = case(value)
                    source = MAIN/'results/5k'/str(raw)/view/'CAM_FRONT/rgb.png' if stage == '5k' else REPORT/'images/25k'/f'{raw:03}_{view}_CAM_FRONT.png'
                    im = Image.open(source).convert('RGB').resize((320, 213), Image.Resampling.LANCZOS)
                    x, y = col*320, row*256
                    sheet.paste(im, (x, y+43))
                    title = '原机位' if value == 0 else f'横移 {value:+g}m'
                    draw.text((x+8, y+10), f'OmniRe {stage.upper()} · {title}', font=font, fill='#dceafa')
            sheet.save(REPORT/f'lateral_{raw}_{label}.png')


def depth_plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    labels = FontProperties(fname=FONT)
    old = WORK/'_remote/S1_novel_view_diagnosis_20261207/raw'
    series = [
        ('原 S1 10K', read(old/'s1/metrics.json')['rows'], '#bd9ef3'),
        ('S1 三摄 5K', read(old/'added5k/metrics.json')['rows'], '#7facd9'),
        ('OmniRe 5K', read(WORK/'_remote/OmniRe_scene065_gpu_20261208/sparse_depth_5k.json')['rows'], '#deac78'),
        ('OmniRe 25K', read(DATA/'sparse_depth_metrics.json')['rows'], '#7de0bd')]
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=170)
    fig.patch.set_facecolor('#111e2c')
    curves = []
    for name, rows, color in series:
        for ax, metric, title in zip(axes, ['road_depth', 'static_depth'], ['道路支撑', '静态支撑']):
            y = []
            for value in LATERAL:
                chosen = [r for r in rows if r['raw'] in [119, 194] and r['case'] == case(value)
                          and r['camera'] == 'CAM_FRONT']
                assert len(chosen) == 2, (name, value, len(chosen))
                y.append(float(np.median([r[metric]['p90_m'] for r in chosen])))
            ax.plot(LATERAL, y, '-o', markersize=3, color=color, label=name)
            curves.append(dict(model=name, metric=metric, lateral_m=LATERAL, median_frame_p90_m=y))
            ax.set_title(title, fontproperties=labels)
            ax.set_xlabel('横移 / 米', fontproperties=labels)
            ax.set_ylabel('深度偏差 P90 / 米', fontproperties=labels)
            ax.set_facecolor('#111e2c')
            ax.grid(alpha=.15)
    for ax in axes:
        ax.legend(prop=labels, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT/'depth_curve.png', facecolor=fig.get_facecolor())
    plt.close(fig)
    write(REPORT/'depth_curves.json', dict(raw=[119, 194], values=curves))


def architecture():
    (REPORT/'architecture.svg').write_text('''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="140" viewBox="0 0 1080 140"><defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#78d8bb"/></marker></defs><rect width="1080" height="140" rx="14" fill="#142638"/><g fill="#dceafb" font-size="17" text-anchor="middle" font-family="Microsoft YaHei,sans-serif"><rect x="20" y="30" width="210" height="80" rx="9" fill="#20394c"/><text x="125" y="62">冻结 25K 完整检查点</text><text x="125" y="88">官方模型与颜色响应</text><rect x="290" y="30" width="210" height="80" rx="9" fill="#20394c"/><text x="395" y="62">固定 K 与物理机位</text><text x="395" y="88">六时刻 · 三摄 · 横移</text><rect x="560" y="30" width="210" height="80" rx="9" fill="#20394c"/><text x="665" y="62">原生前向渲染</text><text x="665" y="88">198 RGB · 66 深度场</text><rect x="830" y="30" width="230" height="80" rx="9" fill="#20394c"/><text x="945" y="62">同机位交互比较</text><text x="945" y="88">道路 · 车辆 · 杆件</text></g><g stroke="#78d8bb" stroke-width="3" marker-end="url(#a)"><path d="M235 70H280"/><path d="M505 70H550"/><path d="M775 70H820"/></g></svg>''', encoding='utf-8')


def viewer(manifest):
    source_packets = read(WORK/'deliverables/research/OmniRe_scene065_pre_gpu_20261208/query_packets.json')['packets']
    packets = [p for p in source_packets if p['case'] == 'yaw+0' or p['case'].startswith('lat')]
    rows = read(DATA/'sparse_depth_metrics.json')['rows']
    payload = dict(packets=packets, metrics=rows, checkpoint=manifest, lateral_m=LATERAL)
    (REPORT/'viewer_data.js').write_text('window.DATA='+json.dumps(payload, ensure_ascii=False, separators=(',', ':'))+';', encoding='utf-8')
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OmniRe 25K 横移检查</title><style>
:root{color-scheme:dark;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#0b1520;color:#e2edf8}*{box-sizing:border-box}body{margin:0}main{max-width:1490px;margin:auto;padding:28px 22px 52px}h1{font-size:30px;margin:3px 0 12px}h2{font-size:21px;margin:0 0 12px}p{color:#a6bdd0;line-height:1.75}a{color:#82d9c0}.toolbar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:20px 0}.toolbar label{display:flex;align-items:center;gap:9px;color:#a6bdd0}select,button{background:#1c3143;border:1px solid #4c6a81;border-radius:8px;color:#e2edf8;padding:10px 12px;font:inherit;max-width:100%;min-width:0}button{cursor:pointer}section{padding:21px;background:#132334;border:1px solid #2e4559;border-radius:14px;margin:22px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{min-width:0;margin:0}img{width:100%;display:block;border-radius:8px}figcaption{padding:10px 0;color:#c8dbed}.pose{color:#85dfc1}.slider{display:grid;grid-template-columns:auto 1fr auto;align-items:center;gap:14px;margin-top:12px}input{width:100%;accent-color:#80dfc0}.diagram{overflow:auto}.diagram img{min-width:600px}details{margin:18px 0}summary{color:#adcae1;cursor:pointer}details img{margin-top:15px}.small{font-size:14px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #31495f;text-align:left}th{color:#a2c0d6;font-weight:500}.table{overflow:auto}.foot{margin-top:28px;border-top:1px solid #31495f;padding-top:17px;font-size:13px}@media(max-width:780px){main{padding:20px 12px}section{padding:15px}.pair{grid-template-columns:1fr}h1{font-size:25px}.toolbar label{flex-wrap:wrap}.slider{gap:8px}button{font-size:14px;padding:9px}}
</style><main><h1>OmniRe 25K 横移检查</h1><p>scene-065 · 6 个时刻 · 三前视相机 · 原位与横移 ±0.1 / 0.25 / 0.5 / 1 / 2 米</p><div class="diagram"><img src="architecture.svg" alt="冻结检查点和固定机位经过原生渲染，得到横移图像与深度对照"></div>
<div class="toolbar"><label>时刻<select id="raw"></select></label><label>相机<select id="camera"><option value="CAM_FRONT">前视</option><option value="CAM_FRONT_LEFT">左前视</option><option value="CAM_FRONT_RIGHT">右前视</option></select></label><label>横移<select id="pose"></select></label></div>
<div class="toolbar"><label>左侧<select id="left_model"></select></label><label>右侧<select id="right_model"></select></label></div>
<section><div class="pair"><figure><a id="left_link"><img id="left_img" alt="左侧同机位渲染"></a><figcaption id="left_caption"></figcaption></figure><figure><a id="right_link"><img id="right_img" alt="右侧同机位渲染"></a><figcaption id="right_caption"></figcaption></figure></div><p class="pose" id="pose_info"></p><div class="slider"><button id="previous">上一机位</button><input id="slider" type="range" min="0" max="10" value="9" aria-label="横移机位"><button id="next">下一机位</button></div></section>
<section><h2>训练阶段对照</h2><details open><summary>raw119 正向横移</summary><img src="lateral_119_positive.png" alt="5K和25K同机位正向横移比较"></details><details><summary>raw119 负向横移</summary><img src="lateral_119_negative.png" alt="5K和25K同机位负向横移比较"></details><details><summary>raw194 正向横移</summary><img src="lateral_194_positive.png" alt="另一时刻正向横移比较"></details><details><summary>raw194 负向横移</summary><img src="lateral_194_negative.png" alt="另一时刻负向横移比较"></details><p id="finding"></p></section>
<section><h2>共同稀疏支撑上的深度偏差</h2><img src="depth_curve.png" alt="道路和静态支撑随横移的深度偏差曲线"><p>raw119 与 raw194 各自计算 P90，再取两帧中位数。道路和静态支撑沿用此前诊断。</p><div class="table"><table><thead><tr><th>当前前视机位</th><th>道路 P90</th><th>静态 P90</th><th>道路 α≥0.95</th></tr></thead><tbody id="depth_table"></tbody></table></div></section>
<p><a href="../OmniRe_scene065_gpu_20261208/index.html">OmniRe 训练工作台</a> · <a href="../S1_novel_view_diagnosis_20261207/index.html">此前新机位诊断</a> · <a href="records/parallel_capacity_passed.json">并行容量记录</a></p>
<p class="foot">免责声明：OmniRe-noSMPL 使用199时刻/597图拟合，25K为中途检查点。历史 S1 三摄5K使用140拟合时刻，训练预算及划分不同。物理相机 K 与位姿相同，OmniRe车辆沿用原生帧索引状态，历史参考采用曝光时序。新机位缺少实拍 RGB 真值，稀疏 LiDAR 深度检查受支撑覆盖和遮挡影响。图审由 Codex 完成，人工 verdict 保持空。</p></main><script src="viewer_data.js"></script><script>
const $=id=>document.getElementById(id),values=DATA.lateral_m;const models={omnire25:'OmniRe · 25K',omnire5:'OmniRe · 5K',added5k:'S1 三摄 · 5K',s1:'原 S1 · 10K',hugsim:'HUGSIM · 同场景',actual:'实拍 · 原机位'};
function caseName(v){return v===0?'yaw+0':'lat'+(v>0?'+':'')+v}
function path(model){const raw=$('raw').value,cam=$('camera').value,c=$('pose').value,pad=raw.padStart(3,'0');if(model==='omnire25')return `images/25k/${pad}_${c}_${cam}.png`;if(model==='actual')return `images/observed/${pad}_${cam}.png`;if(model==='omnire5')return `../OmniRe_scene065_gpu_20261208/results/5k/${raw}/${c}/${cam}/rgb.png`;return `../S1_novel_view_diagnosis_20261207/results/${model}/${pad}_${c}_${cam}.png`}
function draw(){const raw=+$('raw').value,c=$('pose').value,p=DATA.packets.find(x=>x.raw===raw&&x.case===c),idx=values.findIndex(x=>caseName(x)===c);$('slider').value=idx;for(const side of ['left','right']){const sel=$(side+'_model'),actual=sel.querySelector('option[value=actual]');actual.disabled=c!=='yaw+0';if(actual.disabled&&sel.value==='actual')sel.value=side==='left'?'omnire25':'omnire5';const src=path(sel.value);$(side+'_img').src=src;$(side+'_link').href=src;$(side+'_caption').textContent=models[sel.value]+' · '+$('camera').selectedOptions[0].textContent}const lat=values[idx];$('pose_info').textContent=`raw${raw} · ${lat===0?'原机位':'横移 '+(lat>0?'+':'')+lat+'m'} · 光心位移 ${p.centre_displacement_m.toFixed(3)}m`;const row=DATA.metrics.find(x=>x.raw===raw&&x.case===c);$('depth_table').innerHTML=row?`<tr><td>raw${raw} / ${c}</td><td>${row.road_depth.p90_m.toFixed(3)} m</td><td>${row.static_depth.p90_m.toFixed(3)} m</td><td>${(row.road_alpha95_fraction*100).toFixed(1)}%</td></tr>`:'<tr><td colspan="4">共同深度支撑位于 raw119 与 raw194</td></tr>'}
for(const raw of [4,39,119,134,170,194])$('raw').add(new Option('raw'+raw,raw));$('raw').value='119';for(const v of values)$('pose').add(new Option(v===0?'原机位':'横移 '+(v>0?'+':'')+v+'m',caseName(v)));$('pose').value='lat+1';for(const side of ['left','right']){for(const [key,name]of Object.entries(models))$(side+'_model').add(new Option(name,key));$(side+'_model').value=side==='left'?'omnire25':'omnire5';$(side+'_model').onchange=draw}for(const id of ['raw','camera','pose'])$(id).onchange=draw;$('slider').oninput=()=>{$('pose').value=caseName(values[+$('slider').value]);draw()};function move(d){$('slider').value=Math.max(0,Math.min(10,+$('slider').value+d));$('slider').oninput()}$('previous').onclick=()=>move(-1);$('next').onclick=()=>move(1);draw();
</script></html>'''
    review = REPORT/'visual_review.json'
    if review.exists():
        headline = read(review)['headline']
        html = html.replace('<p id="finding"></p>', '<p id="finding">'+headline+'</p>')
    (REPORT/'index.html').write_text(html, encoding='utf-8')


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest, paths = publish_renders()
    contacts()
    depth_plot()
    architecture()
    viewer(manifest)
    write(REPORT/'image_paths.json', paths)
    print('LATERAL_REPORT_READY', len(paths))


if __name__ == '__main__':
    main()
