"""Assemble the native-camera comparison and the CPU seed coverage report."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "deliverables/research"
OUT = RESEARCH / "S1_front3_seed_coverage_20261210"
MEDIA = Path("D:/worldsim_artifacts")
BASE = "S1_front3_10k_20261209"
SCREEN = "S1_front3_hugsim_screen_20261210"
CAMS = {"CAM_FRONT": "正前视", "CAM_FRONT_LEFT": "左前视", "CAM_FRONT_RIGHT": "右前视", "all": "三摄合计"}


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare():
    result = {}
    for step in (5000, 10000):
        d = f"step_{step:06d}"
        paths = [MEDIA / arm / "review" / d / "metrics.json" for arm in (BASE, SCREEN)]
        sources = [read(path) for path in paths]
        native = [{(r["raw"], r["camera"]): r for r in s["heldout"]["rows"]} for s in sources]
        before, after = native
        assert set(before) == set(after) == {(r, c) for r in range(4, 199, 5) for c in list(CAMS)[:3]}
        rows = []
        for key in sorted(before):
            a, b = before[key], after[key]
            assert a["valid_pixels"] == b["valid_pixels"]
            x, y = a["valid_psnr_db"], b["valid_psnr_db"]
            rows.append(dict(raw=key[0], camera=key[1], s1=x, screened=y, delta=y-x))
        groups = {}
        previous = read(RESEARCH / SCREEN / d / "metrics.json")
        for c in CAMS:
            cohort = [r for r in rows if c == "all" or r["camera"] == c]
            diffs = [r["delta"] for r in cohort]
            groups[c] = dict(views=len(diffs), s1=mean(r["s1"] for r in cohort),
                             screened=mean(r["screened"] for r in cohort), mean=mean(diffs), median=median(diffs),
                             worse=sum(x < 0 for x in diffs), better=sum(x > 0 for x in diffs))
            assert abs(groups[c]["mean"] - previous["holdout"][c]["delta"]) < 1e-9
        result[str(step)] = dict(source_sha256=list(map(sha, paths)),
            checkpoint_sha256=[s["checkpoint_sha256"] for s in sources], groups=groups, rows=rows)
    p = OUT / "paired_rgb.json"
    p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def table(headers, rows):
    top = "".join(f"<th scope='col'>{escape(x)}</th>" for x in headers)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>"


def images(raw):
    name = f"{raw:03d}_CAM_FRONT_LEFT.png"
    gt = Path("../S1_multiview_A9_20261204/evidence_P0/data/images") / name
    metrics = read(RESEARCH / SCREEN / "step_010000/metrics.json")
    row = next(r for r in metrics["rows"] if (r["raw"],r["camera"]) == (raw,"CAM_FRONT_LEFT"))
    entries = [(gt.as_posix(), OUT / gt, "实拍", {39:"98515172f08549d06c7402ed725891a14c67dcece54881aae9dc86573634db0a",
               119:"eaaed28066dda7bb513110ee51bab5bc1d662fc9e99bcda4a2d84d1eb0ca3a74"}[raw])]
    for arm, k, label in [(BASE,"control","三摄 S1 · 10K"), (SCREEN,"screened","完整筛选 · 10K")]:
        path = MEDIA / arm / "review/step_010000" / name
        entries.append((path.as_uri(), path, label, row["sha256"][k]))
    cards = []
    for link, path, label, expected in entries:
        assert sha(path) == expected
        rect = {39:"29.1667%;top:28.125%;width:28.75%;height:29.0625%",119:"54.5833%;top:45.625%;width:30.2083%;height:11.5625%"}[raw]
        cards.append(f"<figure><a class='photo' href='{link}'><img src='{link}' alt='raw{raw:03d} 左前视 {label}' width='480' height='320'><i aria-hidden='true' style='left:{rect}'></i></a><figcaption>{label}</figcaption></figure>")
    return "<div class='photos'>"+"".join(cards)+"</div>"


def build(policy):
    pair = compare()
    fixed = read(OUT / "seed_coverage.json")
    route = read(OUT / "route_coverage.json")
    native = read(OUT / "native_surface.json")
    assert route["original_coverage_sha256"] == sha(OUT / "seed_coverage.json")
    for receipt, key, filename in [(fixed,"audit_sha256","seed_coverage.py"),(native,"audit_sha256","native_surface.py"),
                                   (route,"source_sha256","route_coverage.py")]:
        assert receipt[key] == sha(OUT / filename)
    a, b = pair["5000"]["groups"], pair["10000"]["groups"]
    rgb_rows = [[label, f"{a[c]['s1']:.2f} → {a[c]['screened']:.2f}", f"{a[c]['mean']:+.2f}",
                 f"{b[c]['s1']:.2f} → {b[c]['screened']:.2f}",f"{b[c]['mean']:+.2f}",
                 f"{b[c]['worse']} / {b[c]['views']}"] for c, label in CAMS.items()]
    rgb_table = table(["相机","5K 原 S1 → 筛选","5K 差值","10K 原 S1 → 筛选","10K 差值","10K 回退图数"], rgb_rows)
    candidates = [
        ("原方案 · 起点 100 m",fixed,"core","core"),
        ("起点 100 m · 均匀补点",fixed,"double_uniform",None),
        ("起点 100 m · 按训练图缺口补点",fixed,"double_fit_gaps",None),
        ("起点 100 m · 全部合格点",fixed,"all_verified","fixed_all"),
        ("沿训练轨迹 100 m · 按训练图缺口补点",route,"route_gaps","route_gaps"),
        ("沿训练轨迹 100 m · 分区后按缺口补点",route,"route_tile_gaps","route_tile_gaps"),
        ("沿训练轨迹 100 m · 全部合格点",route,"route_all","route_all")]
    policy_name = next(label for label, _, key, _ in candidates if key == policy)
    focus = route["focus_raw119_left"]
    cov_rows = []
    for label, data, key, focus_key in candidates:
        n = data["candidates"][key]
        pct = [f"{100*data['heldout'][c][key]/data['heldout'][c]['measured_pixels']:.1f}%" for c in CAMS]
        count = focus[focus_key] if focus_key else 0
        assert focus["fixed_all"] == 0
        cov_rows.append([label, f"{n.get('rows',n.get('count')):,}", *pct, f"{count} / {focus['measured']}"])
    coverage = table(["范围和选点方式","初始点","正前","左前","右前","三摄合计","raw119 背景"],cov_rows)
    early = next(r for r in route["by_view"] if (r["raw"], r["camera"]) == (39,"CAM_FRONT_LEFT"))
    early_fixed = next(r for r in fixed["by_view"] if (r["raw"], r["camera"]) == (39,"CAM_FRONT_LEFT"))
    patch = native["stats"]["old_only_two_fit_times"]
    low, high = focus["fixed_origin_xy_minmax_m"]
    z0,z1 = focus["measured_zyx_camera_z_minmax_m"]
    p = fixed["data"]
    report = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 静态种子 · 回退与补点验证</title><style>
:root{{color-scheme:dark;--bg:#0b151e;--panel:#14242e;--line:#334855;--text:#e9f0f3;--muted:#b3c3cc;--accent:#96daca}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif}}
main{{max-width:1280px;margin:auto;padding:32px 26px 56px}}h1{{font-size:clamp(26px,3.4vw,42px);margin:2px 0 8px}}h2{{font-size:24px;margin:28px 0 8px}}h3{{font-size:18px;margin:18px 0 6px}}p{{margin:7px 0 12px}}a{{color:var(--accent)}}nav,.muted{{color:var(--muted);font-size:.94rem}}nav{{margin-bottom:12px}}
.flow{{display:flex;align-items:center;flex-wrap:wrap;gap:7px;padding:12px;border:1px solid var(--line);border-radius:8px}}.flow span{{background:#1b323e;border-radius:5px;padding:6px 10px}}.flow b{{color:var(--accent)}}
.scroll{{overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{text-align:right;white-space:nowrap;padding:7px 10px;border-bottom:1px solid var(--line)}}td:first-child,th:first-child{{text-align:left}}thead{{background:#233743}}tbody tr:last-child td{{border:0}}
.photos{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}}figure{{margin:0;border:1px solid var(--line);border-radius:7px;overflow:hidden;background:var(--panel)}}figcaption{{padding:5px 9px}}.photo{{position:relative;display:block}}.photo img{{display:block;width:100%;height:auto}}.photo i{{position:absolute;border:1px dashed #ffe08c;pointer-events:none}}@media(max-width:650px){{main{{padding:18px 13px 35px}}.photos{{grid-template-columns:1fr}}h2{{font-size:21px}}}}
</style><main><nav><a href="../{SCREEN}/index.html">返回 5K / 10K 训练报告</a></nav>
<h1>S1 的回退发生在哪里，哪些点值得补回</h1>
<p>原三摄 S1 在部分远景保留了更好的细节。建议保留 HUGSIM 的回波筛选，修改以起点为中心的取点范围，并把点数预算移到深度核验之后。原三摄 S1 和完整筛选 10K 各保留作对照。</p>
<div class="flow" role="img" aria-label="拟合帧首回波经动态排除、跨帧静态核验，按相机实际覆盖选点并送入 S1，留出帧用于验收">
<span>160 个拟合时刻的首回波</span><b>→</b><span>采集帧扩张框与自车排除</span><b>→</b><span>跨时刻体素与 0.30 m 深度核验</span><b>→</b><span>沿训练轨迹选点、补齐覆盖</span><b>→</b><span>S1 训练与三摄留出评价</span></div>
<h2>相同步数的原机位画质</h2><p>同一场景、三摄各 160 张训练图与各 39 张留出图。表内是留出图有效像素的逐图 PSNR 均值，单位 dB。差值为完整筛选减原三摄 S1。</p>{rgb_table}
<p>5K 有 {a['all']['worse']} 张图回退。10K 的平均变化为 {b['all']['mean']:+.3f} dB，逐图变化中位数为 {b['all']['median']:+.3f} dB。10K 的 raw054 左前视由 25.25 降至 22.02 dB，raw039 右前视由 16.42 升至 22.61 dB。<a href="paired_rgb.json">117 张逐图配对</a></p>
<h2>两个相反的实例</h2><h3>raw119 左前视 · 信号灯右侧背景</h3>{images(119)}
<p>框内 {focus['measured']} 个实测像素的相机深度为 {z0:.1f}–{z1:.1f} m，距第一帧自车的水平距离为 {low:.1f}–{high:.1f} m。原三摄 S1 有 {patch['seeds']} 个初始点在至少两个训练时刻得到深度确认，又命中这里的 {patch['pixels']} 个留出像素。完整筛选版在同一小块的同像素深度匹配为零。这 {patch['pixels']} 个像素的 10K 平均 RGB 绝对误差由 {patch['rgb_mae_8bit']['s1']:.2f} 升至 {patch['rgb_mae_8bit']['screened']:.2f} 灰阶，原 S1 在其中 {patch['pixels_with_better_s1_rgb']} 个像素更接近实拍。框在看过整图后选取。<a href="native_surface.json">原种子与 RGB 复核</a></p>
<h3>raw039 左前视 · 中央遮挡</h3>{images(39)}
<p>10K 时，框内 5 m 以内静态高斯的平均可见贡献由 0.872 降至 0，渲染深度中位数由 3.25 升至 48.40 m，稀疏 LiDAR 中位数为 69.14 m。raw049 固定区域的 5K 强紫色像素为原三摄 S1 454、严格车框版 1,195、完整筛选版 0。10K 原三摄 S1 与完整筛选版均为 0。<a href="../{SCREEN}/step_010000/geometry_receipt.json">遮挡分层</a> · <a href="../{SCREEN}/step_005000/index.html">5K 路口整图</a></p>
<h2>把筛选规则和采样预算分开复核</h2>
<p>冻结实现从起点 100 m 内的 {p['inside_100m']:,} 个候选中等间隔取 {p['budget_before_color']:,} 个，再用三摄深度筛选、赋色。取消这道预抽样，多出 {p['extra_verified']:,} 个通过相同规则的体素，其中 {p['extra_two_capture_background']:,} 个为非地面点。原有 {p['matched_original_colors_votes_and_capture_counts']:,} 个点的颜色、投影票数和跨帧计数逐点一致。三个已追溯的伪影回波仍在采集帧的扩张框内被排除。</p>
<p>原 S1 从 458,898 个静态高斯起步，完整筛选版从 122,279 个起步。完整筛选版的第 0 步尺度与透明度检查删除了 0 个。两版的种子初始颜色和地面来源也有差别。下面的几何复算固定这些规则，仅改变哪些合格点获得名额。</p>
<p>下表用 117 张留出图的 1,756,925 个有效 LiDAR 像素评价初始几何。命中要求种子中心投到同一像素且光轴深度差小于 0.30 m。候选排序只看训练图。各等预算补点方案都保留当前 122,279 个种子，新增点各有至少两个训练时刻的深度确认。分区方案以 5 m 水平网格按候选数分配名额，再优先选择能覆盖训练深度空缺的点。</p>{coverage}
<p>同为 244,558 点，按训练图缺口补点时，改为沿轨迹取点能在 raw119 背景恢复 {focus[policy]} / {focus['measured']} 个实测像素，固定起点为 0。预算也因此重新分配。raw039 左前视全图命中由固定起点补点的 {early_fixed['double_fit_gaps']:,} 个降至沿轨迹补点的 {early[policy]:,} 个，仍高于当前版本的 {early['core']:,} 个。<a href="seed_coverage.json">固定起点复算与逐图覆盖</a> · <a href="route_coverage.json">沿轨迹复算与逐图覆盖</a></p>
<h2>下一轮怎样训练</h2>
<p>首选「{policy_name}」的 244,558 点候选。采集时的动态框、跨时刻体素、训练图深度核验和真实 RGB 赋色继续使用。只调整静态种子的范围与预算，沿用三摄 S1 的划分、采样、损失、增密和步数，从零训练以便比较。</p>
<p>在 5K 同时检查 raw049 紫色像素、raw039 左前视近处静态遮挡、raw119 左前视背景，以及 117 张图按相机的逐图变化。在 10K 与两套既有权重同机位复核，特别核对回退最大的 raw054 正前与左前视。<a href="../{BASE}/index.html">原三摄 S1</a> · <a href="../{SCREEN}/index.html">完整筛选 S1</a></p>
<p class="muted"><strong>免责声明</strong>　本次新增验证使用 CPU 比较初始几何。候选方案的 5K / 10K 渲染画质，以及逐个训练后高斯对误差的因果贡献，仍需实测。</p></main></html>"""
    (OUT/"index.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["route_gaps","route_tile_gaps"], required=True)
    build(parser.parse_args().policy)
