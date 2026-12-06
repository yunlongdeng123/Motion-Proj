"""独立CPU归约与可离线查看的诊断/5K方案。"""
from pathlib import Path
import hashlib
import html
import json
import shutil
import statistics

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]
WORK = HERE.parents[2]
RAW = WORK / '_remote/S1_novel_view_diagnosis_20261207/raw'
OLD = HERE.parent / 'S1_full_scene_retrain_20261206'
FONT = 'C:/Windows/Fonts/msyh.ttc'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('dark_background')
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), dpi=160)
    fig.patch.set_facecolor('#101b29')
    colors = {'s1': '#c7a8ff', 'added5k': '#83e2c6'}
    for model, label in [('s1', 'Original S1'), ('added5k', 'Front3 5K')]:
        data = load(RAW / model / 'metrics.json')['rows']
        for ax, metric, title in zip(axs, ['road_depth', 'static_depth'], ['Road depth', 'Static depth']):
            x, y = [], []
            for value in [-2, -1, -.5, -.25, -.1, 0, .1, .25, .5, 1, 2]:
                case = f'lat{value:+g}' if value else 'yaw+0'
                rows = [r for r in data if r['raw'] != 170 and r['camera'] == 'CAM_FRONT' and r['case'] == case]
                x.append(value)
                y.append(np.median([r[metric]['p90_m'] for r in rows]))
            ax.plot(x, y, '-o', markersize=3.5, color=colors[model], label=label)
            ax.set_facecolor('#101b29')
            ax.set_title(title + ': median of five frame P90s')
            ax.set_xlabel('Lateral displacement (m)')
            ax.set_ylabel('Depth error (m)')
            ax.grid(alpha=.14)
            ax.axvspan(-.25, .25, color='#83e2c6', alpha=.07)
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / 'depth_curve.png', facecolor=fig.get_facecolor())
    plt.close(fig)
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 15)
    cases = ['yaw+0', 'lat+0.25', 'lat+0.5', 'lat+1', 'lat+2']
    for raw in [119, 194]:
        sheet = Image.new('RGB', (1600, 2 * 255), '#101b29')
        draw = ImageDraw.Draw(sheet)
        for row, (model, label) in enumerate([('added5k', '三摄5K'), ('hugsim', 'HUGSIM')]):
            for col, case in enumerate(cases):
                im = Image.open(RAW / model / f'{raw:03}_{case}_CAM_FRONT.png').convert('RGB').resize((320, 213), Image.Resampling.LANCZOS)
                x, y = col * 320, row * 255
                sheet.paste(im, (x, y + 42))
                draw.text((x + 8, y + 9), f'{label} · ' + ('原位' if case == 'yaw+0' else case.replace('lat+', '+') + 'm'), font=font, fill='#e5edf8')
        sheet.save(HERE / f'lateral_{raw}.png')
    sheet = Image.new('RGB', (960, 362), '#101b29')
    draw = ImageDraw.Draw(sheet)
    for col, (label, path) in enumerate([
            ('正常新机位渲染', RAW / 'added5k/119_lat+0.5_CAM_FRONT.png'),
            ('固定原位颜色 · 几何不变', RAW / 'added5k/controls/119_lat+0.5_CAM_FRONT_base_colour.png')]):
        sheet.paste(Image.open(path), (col * 480, 42))
        draw.text((col * 480 + 12, 10), label, font=font, fill='#e5edf8')
    sheet.save(HERE / 'colour_control.png')
    sheet = Image.new('RGB', (1080, 6 * 270), '#101b29')
    draw = ImageDraw.Draw(sheet)
    cases = ['yaw+0', 'lat+0.5', 'lat+1']
    for row, raw in enumerate([4, 39, 119, 134, 170, 194]):
        for col, case in enumerate(cases):
            im = Image.open(RAW / 'added5k' / f'{raw:03}_{case}_CAM_FRONT.png')
            im = im.resize((360, 240), Image.Resampling.LANCZOS)
            x, y = col * 360, row * 270
            sheet.paste(im, (x, y + 30))
            draw.text((x + 8, y + 6), f'raw{raw:03} / {case}' + (' / 拟合帧' if raw == 170 else ''), font=small, fill='#e5edf8')
    sheet.save(HERE / 'six_frame_review.png')


def analyze():
    result = {}
    for model in ['s1', 'added5k']:
        obj = load(RAW / model / 'metrics.json')
        rows = obj['rows']
        assert len(rows) == 378
        replay = obj['archived_replay']
        assert len(replay) == 198 and max(r['max_gray'] for r in replay) == 0
        front = [r for r in rows if r['camera'] == 'CAM_FRONT' and r['raw'] != 170]
        bands = []
        for distance in [0, .1, .25, .5, 1, 2]:
            selected = [r for r in front if (distance == 0 and r['case'] == 'yaw+0') or
                        (r['case'].startswith('lat') and abs(r['lateral_m']) == distance)]
            bands.append(dict(lateral_abs_m=distance, frames_and_signs=len(selected),
                median_static_p90_m=float(np.median([r['static_depth']['p90_m'] for r in selected])),
                median_road_p90_m=float(np.median([r['road_depth']['p90_m'] for r in selected])),
                sparse_static_support_pixels=sum(r['static_depth']['n'] for r in selected)))
        yaw = []
        for angle in [1, 3, 5, 15]:
            selected = [r for r in front if r['case'] in [f'yaw+{angle}', f'yaw-{angle}']]
            yaw.append(dict(abs_yaw_deg=angle, median_overlap_mae_gray=float(np.median([r['yaw_overlap_mae_gray'] for r in selected])),
                            max_overlap_mae_gray=max(r['yaw_overlap_mae_gray'] for r in selected)))
        controls = obj['appearance_controls']
        c = [r for r in controls if r['raw'] != 170 and r['case'] in ['lat-0.5', 'lat+0.5']]
        result[model] = dict(lateral_bands=bands, yaw=yaw, archived_exact_replays=len(replay),
            actual_camera_max_centre_error_m=max(r['requested_source_centre_error_m'] for r in rows),
            max_model_pose_element_error=max(r['actual_model_pose_max_error'] for r in rows),
            colour_control_05m_median_mae_gray=float(np.median([r['base_colour_mae_gray'] for r in c])),
            colour_control_05m_max_mae_gray=max(r['base_colour_mae_gray'] for r in c),
            colour_control_05m_max_fraction_over_10gray=max(r['over_10gray_fraction'] for r in c))
    h = load(RAW / 'hugsim/metrics.json')
    assert len(h['rows']) == 378
    reused = [r for r in h['rows'] if 'archived_replay_max_gray' in r]
    assert len(reused) == 198 and max(r['archived_replay_max_gray'] for r in reused) == 0
    result.update(task_id='S1-NOVEL-VIEW-20261207', status='DIAGNOSIS_COMPLETE_PLAN_PROPOSED',
        gpu_main_renders=1134, appearance_control_renders=84, static_contribution_renders=84,
        optimizer_updates=0, diffusion_calls=0, policy_forwards=0, pose_packets=126,
        probe_raws=[4, 39, 119, 134, 170, 194], heldout_metric_raws=[4, 39, 119, 134, 194],
        hugsim_archived_exact_replays=len(reused), sky_overlap=load(RAW / 'sky_overlap.json')['summary'],
        sky_exposure=load(RAW / 'sky_exposure.json')['summaries'],
        visual_assessment=dict(reviewer='Codex', human_verdict=None,
            reviewed_raws=[119, 194],
            local_range='10–25cm整体结构与原机位接近',
            onset='约50cm开始近车/细杆局部拖影；正负方向不对称',
            far_range='1–2m道路边缘、近车分层与细杆复制明显加重',
            sky='大色块在原机位已有，横移/转头后更显著',
            references=['lateral_119.png', 'lateral_194.png', 'six_frame_review.png']),
        findings=[
            dict(kind='已验证', subject='相机更新链', finding='实际相机随请求正确移动；历史同位姿渲染像素完全一致'),
            dict(kind='已验证', subject='纯转头', finding='重合视野保持较好单应一致性；转头与相机平移产生不同的退化'),
            dict(kind='已验证', subject='横移', finding='深度支持域误差随偏移整体增大；图像退化集中于近车、细杆和道路边缘'),
            dict(kind='已验证', subject='视角相关颜色', finding='冻结原机位颜色后的渲染仍有主要分层/拉伸，颜色变化量较小'),
            dict(kind='已验证', subject='跨摄像头颜色', finding='真实同刻天空重叠存在显著颜色差，右前视的固定色偏校正能在其他拟合时刻复现改善'),
            dict(kind='已验证', subject='车辆三维监督', finding='三摄5K使用的lidar_fast主动剔除车框内点，深度loss只用于instance==0；车辆有RGB和盒内形状正则，缺本阶段实测车面深度监督'),
            dict(kind='设计推断', subject='几何与可见贡献', finding='需修正既有三维表面/遮挡与过大支撑，同时解决共享天空的颜色响应；固定拓扑和旧几何锚定的具体因果贡献留待新方法对照')],
        execution_scope='本轮只读诊断；新训练器尚未实现，5K正式实验未启动',
        failure_ledger_refs=['S1-FULL-F01'])
    write(HERE / 'diagnosis.json', result)
    return result


def publish_images():
    for model in ['s1', 'added5k', 'hugsim']:
        dest = HERE / 'results' / model
        dest.mkdir(parents=True, exist_ok=True)
        for source in (RAW / model).glob('*.png'):
            target = dest / source.name
            if not target.exists():
                try:
                    target.hardlink_to(source)
                except OSError:
                    shutil.copy2(source, target)
        if (RAW / model / 'controls').exists():
            (dest / 'controls').mkdir(exist_ok=True)
            for p in (RAW / model / 'controls').glob('*.png'):
                target = dest / 'controls' / p.name
                if not target.exists():
                    try:
                        target.hardlink_to(p)
                    except OSError:
                        shutil.copy2(p, target)


def report(d):
    b = d['added5k']['lateral_bands']
    table = ''.join(f'<tr><td>{r["lateral_abs_m"]:g} m</td><td>{r["median_road_p90_m"]:.3f} m</td><td>{r["median_static_p90_m"]:.3f} m</td></tr>' for r in b)
    payload = dict(packets=load(RAW / 'packets.json')['packets'], diagnosis=d)
    write(HERE / 'viewer_data.json', payload)
    diagram = '''<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="280" viewBox="0 0 1140 280"><defs><marker id="a" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="#82dfc5"/></marker></defs><rect width="1140" height="280" rx="12" fill="#101b29"/><g fill="#1c3045" stroke="#4b6784" stroke-width="1.5"><rect x="20" y="24" width="210" height="82" rx="9"/><rect x="20" y="165" width="210" height="82" rx="9"/><rect x="278" y="71" width="205" height="130" rx="9"/><rect x="532" y="71" width="206" height="130" rx="9"/><rect x="788" y="71" width="180" height="130" rx="9"/><rect x="1008" y="71" width="112" height="130" rx="9"/></g><g stroke="#82dfc5" stroke-width="2" fill="none" marker-end="url(#a)"><path d="M230 65L255 65L255 110L278 110"/><path d="M230 206L255 206L255 160L278 160"/><path d="M483 135H532"/><path d="M738 135H788"/><path d="M968 135H1008"/></g><g fill="#e5edf8" font-family="Microsoft YaHei, sans-serif" text-anchor="middle" font-size="18"><text x="125" y="57">最佳原 S1 · 10K</text><text x="125" y="85" font-size="14">权重初始化 / 保留原版</text><text x="125" y="197">真实三摄 + LiDAR</text><text x="125" y="226" font-size="14">fit140 / 实际曝光位姿</text><text x="380" y="105">颜色与三维准备</text><text x="380" y="139" font-size="15">相机响应 / 共享天空</text><text x="380" y="172" font-size="15">局部表面 / 车辆支撑</text><text x="635" y="105">新机位约束 · 5K</text><text x="635" y="139" font-size="15">4100 真实 RGB 步骤</text><text x="635" y="172" font-size="15">900 虚拟几何步骤</text><text x="878" y="105">固定验收</text><text x="878" y="139" font-size="15">原机位 / ±1m / 转头</text><text x="878" y="172" font-size="15">同位姿 HUGSIM</text><text x="1064" y="119">权重</text><text x="1064" y="153">诊断图</text><text x="1064" y="183" font-size="13">恢复入口</text></g><text x="635" y="250" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="14" fill="#9fb4cb">本图是待执行 5K 方案；当前仅完成只读诊断</text></svg>'''
    (HERE / 'architecture.svg').write_text(diagram, encoding='utf-8')
    sky = d['sky_overlap']['CAM_FRONT_RIGHT']
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新机位退化诊断与5K方案</title><style>
:root{color-scheme:dark;--bg:#0b121c;--panel:#142131;--line:#31465e;--fg:#e4edf9;--muted:#a0b4cb;--green:#83e2c6}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.75 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1280px;margin:auto;padding:32px 24px 64px}h1{font-size:clamp(27px,4.4vw,40px);line-height:1.3}h2{font-size:24px;margin:32px 0 12px}h3{font-size:18px;margin:15px 0 8px}p{margin:10px 0}.muted,small{color:var(--muted)}a{color:var(--green);overflow-wrap:anywhere}.tag{display:inline-block;border:1px solid var(--line);padding:4px 12px;border-radius:20px;color:var(--green)}.panel{padding:18px;border:1px solid var(--line);border-radius:13px;background:var(--panel)}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.value{display:block;font-size:27px;color:var(--green);font-weight:650}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin-bottom:16px}label{display:flex;flex-direction:column;gap:5px;font-size:14px;color:var(--muted)}select,button{background:#1b2d42;border:1px solid #48617d;border-radius:7px;padding:9px 12px;color:var(--fg);font:inherit}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.view img{width:100%;display:block;aspect-ratio:3/2;object-fit:contain;background:#0b111a;border-radius:8px}.view h3{margin:6px 0 8px}.range{display:flex;align-items:center;gap:10px;margin-top:16px}.range input{width:100%;accent-color:var(--green)}.wide{display:block;width:100%;height:auto;border-radius:10px}.diagram{overflow:auto}.diagram img{display:block;width:100%;min-width:760px}.table{overflow:auto;border:1px solid var(--line);border-radius:11px}table{width:100%;border-collapse:collapse;min-width:520px}th,td{text-align:left;padding:12px 14px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);background:#17283b}tr:last-child td{border:0}ul,ol{padding-left:23px}li{margin:7px 0}code{overflow-wrap:anywhere}.links{display:flex;gap:16px;flex-wrap:wrap;margin-top:15px}.note{margin-top:34px;padding:15px 18px;border-left:3px solid #d6b08c;color:#b3c1d1;background:#14202c;font-size:14px}.facts{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:14px}@media(max-width:700px){main{padding:23px 14px 45px}.cards,.facts{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}.panel{padding:13px}.controls{gap:8px}.value{font-size:23px}select{max-width:100%}}@media(max-width:430px){.cards,.facts{grid-template-columns:1fr}h2{font-size:22px}}
</style><main><span class="tag">2026-12-07 · scene-065 · 全部车辆保留</span><h1>原机位附近较稳，横移后局部几何逐步暴露</h1>
<p>重点帧119/194在<b>10–25厘米</b>横移时整体结构接近原机位；约<b>50厘米</b>起出现近车、细杆与道路边缘拖影，<b>1–2米</b>更明显。相机更新链正确生效；固定原机位颜色后，主要分层和拉伸仍在。下一轮应围绕<b>三维表面、可见贡献与新机位约束</b>设计训练，并单独统一跨相机颜色。</p>
<div class="cards"><div class="panel"><small>同位姿原生图</small><b class="value">1,134 张</b><small>原S1 / 三摄5K / HUGSIM</small></div><div class="panel"><small>最大光心传递误差</small><b class="value">1.54 µm</b><small>实际矩阵与请求矩阵核对</small></div><div class="panel"><small>旧图逐像素复现</small><b class="value">594 张</b><small>三个后端各198张，差值0</small></div><div class="panel"><small>本轮训练更新</small><b class="value">0</b><small>新5K处于方案阶段</small></div></div>
<h2>同机位、同状态对照</h2><div class="panel"><div class="controls"><label>时刻<select id="raw"><option>4</option><option>39</option><option selected>119</option><option>134</option><option value="170">170 · 拟合帧</option><option>194</option></select></label><label>相机<select id="camera"><option value="CAM_FRONT">前视</option><option value="CAM_FRONT_LEFT">左前视</option><option value="CAM_FRONT_RIGHT">右前视</option></select></label><label>扫描<select id="mode"><option value="lateral">横移</option><option value="yaw">纯转头</option><option value="orbit">绕车压力组</option></select></label><label>机位<select id="case"></select></label><label>左侧<select id="left"><option value="hugsim">HUGSIM</option><option value="added5k">三摄完整场景5K</option><option value="s1">最佳原S1</option></select></label><label>右侧<select id="right"><option value="added5k">三摄完整场景5K</option><option value="s1">最佳原S1</option><option value="hugsim">HUGSIM</option></select></label></div><div class="grid"><div class="view"><h3 id="left_title"></h3><img id="left_img" alt="左侧同位姿渲染"></div><div class="view"><h3 id="right_title"></h3><img id="right_img" alt="右侧同位姿渲染"></div></div><div class="range"><button id="prev">上一机位</button><input type="range" id="slider" min="0" max="10" value="8"><button id="next">下一机位</button></div><p id="pose" class="muted"></p></div>
<h2>退化从哪里开始</h2><img class="wide" src="lateral_119.png" alt="raw119原位至横移2米的同位姿对照"><p class="muted">raw119：三摄5K与HUGSIM。原位、+0.25、+0.5、+1、+2米。</p><details><summary>查看 raw194 与六时刻对照</summary><img class="wide" src="lateral_194.png" alt="raw194横移对照"><img class="wide" src="six_frame_review.png" alt="六时刻新机位图审"></details>
<img class="wide" src="depth_curve.png" alt="稀疏LiDAR支持域深度误差随横移增加的曲线"><div class="table"><table><tr><th>横移绝对值</th><th>道路深度P90中位数</th><th>静态深度P90中位数</th></tr>''' + table + '''</table></div><p class="muted">三摄5K，五个回归时刻；正负方向共同归约。曲线保留偏移方向；raw170拟合帧单列。这里评价静态实测支持域，近车质量由同位姿图像检查。</p>
<h2>诊断结果</h2><div class="table"><table><tr><th>检查</th><th>证据</th><th>判断</th></tr>
<tr><td>相机是否固定</td><td>126组机位、三摄实际矩阵核验；最大光心误差1.54微米；历史594图像素差0</td><td>请求的机位已正确进入三个后端。</td></tr>
<tr><td>纯转头</td><td>三摄5K重合域MAE：1°约1.0、3°约1.6、15°约4.6灰阶</td><td>原视野内容大体保持；新增方向中的天空接缝和背景问题会进入画面。</td></tr>
<tr><td>横移</td><td>道路支持域P90中位数由原位0.121m增至0.5m偏移0.210m、1m偏移0.565m</td><td>局部附近可用，随着视差增大，表面与遮挡问题逐步显露。</td></tr>
<tr><td>视角相关颜色</td><td>±0.5m固定原位颜色，三摄5K与正常渲染的MAE中位数0.396灰阶，主要拖影仍在</td><td>视角相关颜色变化不足以解释结构分层和拉长。</td></tr>
<tr><td>车辆三维监督</td><td>旧三摄LiDAR缓存剔除标注车内点；旧深度损失仅instance==0</td><td>该5K阶段缺少直接实测车面约束。新缓存从原始TFRecord独立提取车辆点。</td></tr>
<tr><td>天空颜色</td><td>已知快门比与左/右色差相关0.999/0.852；fit内部70/70曝光重放：左14.44→3.00，右35.01→2.95灰阶</td><td>共享天空需要统一相机与曝光响应，否则三摄会提供相互冲突的颜色目标。</td></tr>
</table></div>
<img class="wide" src="colour_control.png" alt="横移半米时正常颜色和固定原位颜色的诊断对照"><p class="muted">raw119横移+0.5m。右图固定每个高斯在原机位的颜色；三维位置、形状、遮挡排序与天空保持当前新机位状态。</p>
<h2>下一轮5K：训练什么</h2><div class="diagram"><img src="architecture.svg" alt="三摄真实输入和最佳S1经过颜色与几何准备、新机位约束5K及固定验收输出权重"></div>
<p><b>正式起点：</b>用户指定最佳原S1：D＋影域修正10K，重新初始化Adam；已有三摄5K作为固定对照。正式新增5,000更新，完成后获得新的完整权重。</p>
<div class="facts"><div class="panel"><h3>1. 相机响应与共享天空</h3><p>用fit140的同刻天空及可靠静态对应点拟合相机颜色与已知快门响应。统一色域后初始化共享环境图；新机位按实体相机ID和物理时刻使用冻结响应。</p></div><div class="panel"><h3>2. 道路与细结构</h3><p>可靠道路采用局部薄面。约束实际遮住正确表面的旧高斯贡献，修正深度与自由空间冲突；按实测证据拆分过大支撑，保留杆件、树干独立几何。</p></div><div class="panel"><h3>3. 车辆已观测表面</h3><p>从原始TFRecord重新提取fit140车辆LiDAR：当前缓存已剔除车内点。按采集时刻轨迹融合规范空间支撑，记录运动不确定度；投至曝光时刻约束已观测车面、尺度与遮挡。</p></div><div class="panel"><h3>4. 新机位进入训练目标</h3><p>真实RGB与小位移虚拟机位交替优化。虚拟步骤使用可靠表面、自由空间和可见贡献；增密/裁剪可改变拓扑，最后1,500步固定拓扑细化。</p></div></div>
<h2>正式5K的完整安排</h2><div class="table"><table><tr><th>步骤</th><th>训练安排</th><th>实际计数</th></tr><tr><td>CPU准备 / 第0步</td><td>冻结fit140与177评价图；拟合相机响应、初始化天空与几何支撑、导出第0步图像；记录初始化本身带来的变化</td><td>优化更新0</td></tr><tr><td>真实GPU smoke</td><td>至少600秒，覆盖真实/虚拟分支、增密/裁剪、完整保存与冷恢复、下一步重放及评价入口</td><td>工程开销独立记账</td></tr><tr><td>1–500</td><td>天空、相机响应和可靠道路可见权重初始对齐</td><td>500真实视图步骤</td></tr><tr><td>501–3500</td><td>完整背景及车辆已观测几何/外观；600–3400每100步增密/裁剪；相机响应冻结</td><td>2400真实 + 600虚拟几何</td></tr><tr><td>3501–5000</td><td>固定拓扑，继续几何/颜色细化与原机位保护</td><td>1200真实 + 300虚拟几何</td></tr><tr><td>固定评价</td><td>0/1K/2.5K/5K保存；177真实图与六时刻机位扫描；同状态HUGSIM对照</td><td>评价前向单列</td></tr></table></div>
<p>每步一个训练相机的一次联合前向/反向与一次Adam更新，共<b>4,100真实视图＋900虚拟几何视图＝5,000训练前向</b>。位置学习率2e−5→2e−6；静态含道路上限180万、动态105万。完整采样、损失、学习率、拓扑与恢复合同见 <a href="plan_5k.json">plan_5k.json</a>。</p>
<h2>5K如何验收</h2><ol><li><b>原机位保护：</b>两个评价组分别检查；前视全图/背景PSNR相对原S1回退≤0.2dB，LPIPS增加≤0.005；侧摄相对原S1提升≥3dB，同时相对已有三摄5K回退≤0.2dB。</li><li><b>主工作范围：</b>横移±1m、转头±15°；±0.1/0.25m检查局部连续性，±0.5/1m检查路面、细杆与已观测车面。2m及绕车单列压力组。</li><li><b>几何目标：</b>主范围内道路稀疏支持域P90≤0.5m、静态P90≤0.75m；正确道路贡献≥80%，错误贡献≤15%，道路α≥0.95覆盖≥95%。</li><li><b>转头与天空：</b>1–5°重合域MAE≤2.5灰阶，15°≤5灰阶；校正响应后的已支持天空额外边界跳变≤8灰阶。</li><li><b>权重与图像一起交付：</b>完整/精简权重、相机响应、天空支持图、拓扑/Adam/RNG完整恢复和同位姿浏览器；5K结束按冻结门限判定。</li></ol>
<p>预计新方法smoke约10分钟，正式5K约30–60分钟，完整评价和整理约15–30分钟；实际时间和工程重放独立记录。</p>
<div class="links"><a href="diagnosis.json">诊断数值</a><a href="plan_5k.json">完整5K方案</a><a href="plan_audit.json">方案CPU核对</a><a href="../S1_full_scene_retrain_20261206/index.html">上一轮5K及原始门限</a><a href="https://arxiv.org/html/2412.01718v1#S3.SS2">HUGSIM局部地面与密度控制</a><a href="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/">3DGS官方方法</a></div>
<p class="note">免责声明：本轮完成只读诊断，新增5K训练器及新方法smoke尚未实现或执行。新机位没有对应实拍RGB真值，深度指标取同刻实测稀疏支持域，主归约五个回归时刻；图审距离是该场景样本范围，raw170拟合帧单列。相机传递核验不等于实拍标定绝对无误；固定拓扑与旧几何锚定的因果贡献仍需对照。天空支持图只表示无限远方向支持；HUGSIM参考采用原场景/地面各30K与自身车辆资产，未作同预算排名。原S1可能见过20增量留出；人工verdict保持null。</p>
</main><script>const DATA=__DATA__;const E=id=>document.getElementById(id);const names={s1:'最佳原 S1',added5k:'三摄完整场景 · 5K',hugsim:'HUGSIM · 同场景'};const groups={lateral:['lat-2','lat-1','lat-0.5','lat-0.25','lat-0.1','yaw+0','lat+0.1','lat+0.25','lat+0.5','lat+1','lat+2'],yaw:['yaw-15','yaw-5','yaw-3','yaw-1','yaw+0','yaw+1','yaw+3','yaw+5','yaw+15'],orbit:['orbit-15','orbit+15']};function choices(){let cases=groups[E('mode').value];E('case').innerHTML=cases.map(x=>`<option value="${x}">${x==='yaw+0'?'原机位':x.replace('lat','横移 ').replace('yaw','转头 ').replace('orbit','绕车 ')}</option>`).join('');E('case').value=E('mode').value==='lateral'?'lat+0.5':cases[0];E('slider').max=cases.length-1;update()}function update(){let raw=+E('raw').value,c=E('camera').value,cs=E('case').value;for(let side of ['left','right']){let b=E(side).value;E(side+'_title').textContent=names[b];E(side+'_img').src=`results/${b}/${String(raw).padStart(3,'0')}_${cs}_${c}.png`}let p=DATA.packets.find(p=>p.raw===raw&&p.case===cs);let T=p.cameras.find(v=>v.camera===c).T_source_world_from_camera;let base=DATA.packets.find(p=>p.raw===raw&&p.case==='yaw+0').cameras.find(v=>v.camera===c).T_source_world_from_camera;let displacement=Math.hypot(T[0][3]-base[0][3],T[1][3]-base[1][3],T[2][3]-base[2][3]);E('pose').textContent=`实际光心位移 ${displacement.toFixed(3)} m · 当前状态与全部车辆位姿固定${raw===170?' · 本时刻属于拟合帧':''}`;E('slider').value=groups[E('mode').value].indexOf(cs)}for(let id of ['raw','camera','case','left','right'])E(id).onchange=update;E('mode').onchange=choices;E('slider').oninput=()=>{E('case').value=groups[E('mode').value][+E('slider').value];update()};for(let [id,s] of [['prev',-1],['next',1]])E(id).onclick=()=>{let a=groups[E('mode').value],i=a.indexOf(E('case').value);E('case').value=a[(i+s+a.length)%a.length];update()};choices();</script></html>'''
    page = page.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('</', '<\\/'))
    (HERE / 'index.html').write_text(page, encoding='utf-8')


def main():
    publish_images()
    d = analyze()
    make_figures()
    report(d)
    write(HERE / 'data_sources.json', dict(raw_root=str(RAW), raw_receipt=str(WORK / '_remote/S1_novel_view_diagnosis_20261207/evidence_receipt.json'),
        frozen_parent_sha256='f2473563ab4110b77e722c85d05610e768b5b76a604d54f6aa6b74851f82c428',
        executed_native_gpu_source_sha256=load(RAW / 'native_complete.json')['source_sha256'],
        reproducible_sources=[str(p.relative_to(HERE)) for p in (HERE / 'ops').glob('*.py')],
        all_actors_kept=True, human_verdict=None))
    print('REPORT_BUILT', HERE)


if __name__ == '__main__':
    main()
