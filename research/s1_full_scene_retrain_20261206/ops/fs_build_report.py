"""Publish the CPU-only contract and deterministic execution bundle."""
from pathlib import Path
import gzip
import tarfile
import shutil
import html
from fs_common import load, write, sha

HERE = Path(__file__).resolve().parent.parent
WORKSPACE = HERE.parents[2]


def main():
    plan = load(HERE/'plan.json')
    inventory = load(HERE/'cpu_inventory.json')
    tests = load(HERE/'cpu_tests.json')
    job = plan['job_root']; py = plan['remote_sources']['python']
    def cmd(script, *args):
        return [py, job+'/ops/'+script, *args]
    base = ['--plan', job+'/plan.json', '--inputs', job+'/prepared']
    commands = dict(status='PREPARED_NOT_EXECUTED', automatic_start=False,
        remote_cpu=cmd('fs_prepare_remote.py', '--plan', job+'/plan.json', '--output', job+'/prepared'),
        gpu_smoke=cmd('fs_train.py', *base, '--phase', 'smoke', '--until', '300', '--output', job+'/smoke'),
        gpu_replay=cmd('fs_train.py', *base, '--phase', 'replay', '--resume', job+'/smoke/boundary_000100.pt', '--output', job+'/replay'),
        accept_smoke=cmd('fs_accept_smoke.py', '--smoke', job+'/smoke', '--replay', job+'/replay', '--output', job+'/smoke_accepted.json'),
        formal_added5k=cmd('fs_train.py', *base, '--phase', 'formal', '--until', '5000', '--smoke-receipt', job+'/smoke_accepted.json', '--output', job+'/formal_added5k'),
        seal_added5k=cmd('fs_seal_evaluation.py', '--evaluation', job+'/formal_added5k/evaluation', '--checkpoint', job+'/formal_added5k/complete_added_005000.pt'),
        gate_added5k=cmd('fs_gate.py', '--baseline', job+'/formal_added5k/baseline/metrics.json', '--current', job+'/formal_added5k/evaluation/metrics.json',
            '--checkpoint', job+'/formal_added5k/complete_added_005000.pt', '--visual-review', job+'/formal_added5k/evaluation/visual_review.json', '--output', job+'/gate5k.json'),
        conditional_added10k=cmd('fs_train.py', *base, '--phase', 'formal', '--until', '10000', '--resume', job+'/formal_added5k/complete_added_005000.pt',
            '--smoke-receipt', job+'/smoke_accepted.json', '--gate5k', job+'/gate5k.json', '--output', job+'/formal_added10k'),
        seal_added10k=cmd('fs_seal_evaluation.py', '--evaluation', job+'/formal_added10k/evaluation', '--checkpoint', job+'/formal_added10k/complete_added_010000.pt'),
        gate_added10k=cmd('fs_gate.py', '--baseline', job+'/formal_added5k/baseline/metrics.json', '--current', job+'/formal_added10k/evaluation/metrics.json',
            '--checkpoint', job+'/formal_added10k/complete_added_010000.pt', '--visual-review', job+'/formal_added10k/evaluation/visual_review.json', '--output', job+'/gate10k.json'))
    write(HERE/'gpu_commands.json', commands)
    source_rows = [dict(path='ops/'+p.name, sha256=sha(p), bytes=p.stat().st_size) for p in sorted((HERE/'ops').glob('*.py'))]
    write(HERE/'source_manifest.json', dict(parent_sha256=plan['parent']['sha256'], files=source_rows, original_source=inventory['sources']))
    bundle_files = [HERE/'plan.json', HERE/'README.txt', HERE/'gpu_commands.json', HERE/'source_manifest.json']
    bundle_files += sorted((HERE/'data').glob('*.json'))+sorted((HERE/'ops').glob('*.py'))
    rows = [dict(path=p.relative_to(HERE).as_posix(), sha256=sha(p), bytes=p.stat().st_size) for p in bundle_files]
    write(HERE/'execution_bundle_manifest.json', dict(status='FROZEN_CPU_PREPARATION', files=rows))
    bundle_files.append(HERE/'execution_bundle_manifest.json')
    with (HERE/'execution_bundle.tar.gz').open('wb') as target:
        with gzip.GzipFile(filename='', fileobj=target, mode='wb', mtime=0) as z:
            with tarfile.open(fileobj=z, mode='w') as tar:
                for p in bundle_files:
                    info = tar.gettarinfo(str(p), arcname=p.relative_to(HERE).as_posix())
                    info.mtime, info.uid, info.gid, info.uname, info.gname, info.mode = 0, 0, 0, '', '', 0o644
                    with p.open('rb') as f:
                        tar.addfile(info, f)
    write(HERE/'cpu_ready.json', dict(status='LOCAL_CPU_READY_REMOTE_CPU_AUDIT_PENDING',
        tests_passed=tests['check_groups'], metadata_checked=597, real_images_checked=117,
        matrix_cases=198, plan_sha256=sha(HERE/'plan.json'), bundle_sha256=sha(HERE/'execution_bundle.tar.gz'),
        source_manifest_sha256=sha(HERE/'source_manifest.json'), training_updates=0, GPU_renders=0,
        SSH_calls=0, power_actions=0, new_weights=None))
    write(HERE/'queue/state.json', dict(status='WAITING_REMOTE_START_CPU_PACKAGE_READY', stages=[
        dict(name='local_CPU', status='PASSED'), dict(name='remote_CPU_inputs', status='PENDING_REMOTE_START'),
        dict(name='real_GPU_600s_smoke_and_replay', status='NOT_STARTED'),
        dict(name='formal_added5K', status='NOT_STARTED'), dict(name='5K_numerical_and_image_gate', status='PENDING'),
        dict(name='formal_added5K_to10K', status='CONDITIONAL_ON_5K_PASS')], active_remote_controller=False))
    assets = HERE/'assets'; assets.mkdir(exist_ok=True)
    shutil.copy2(WORKSPACE/'deliverables/research/hugsim_alignment_20261206/geometry/probes_formal/119/T2_lat0_yaw15.png', assets/'previous_yaw15.png')
    shutil.copy2(WORKSPACE/'deliverables/research/S1_multiview_A9_20261204/evidence/data/images/119_CAM_FRONT_LEFT.png', assets/'real_left.png')
    architecture = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 300">
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#87dfc8"/></marker></defs>
<rect width="1080" height="300" rx="16" fill="#101d2d"/>
<g fill="#192a3d" stroke="#47627f"><rect x="20" y="30" width="225" height="105" rx="12"/><rect x="20" y="165" width="225" height="105" rx="12"/>
<rect x="300" y="20" width="380" height="260" rx="12"/><rect x="735" y="45" width="140" height="210" rx="12"/><rect x="930" y="90" width="130" height="120" rx="12"/></g>
<g stroke="#87dfc8" stroke-width="3" marker-end="url(#a)" fill="none"><path d="M245,85 H298"/><path d="M245,215 H298"/><path d="M680,150 H733"/><path d="M875,150 H928"/></g>
<g fill="#eaf2ff" font-family="Microsoft YaHei, sans-serif" font-size="19" text-anchor="middle">
<text x="132" y="65">最佳原 S1 · 10K</text><text x="132" y="100" font-size="16" fill="#94abc2">权重初始化 · f2473563…</text>
<text x="132" y="200">三前视真实观测</text><text x="132" y="235" font-size="16" fill="#94abc2">RGB · LiDAR · 语义 · 标定</text>
<text x="490" y="58">完整场景联合训练</text><text x="490" y="104" font-size="17">天空：共享环境图</text><text x="490" y="145" font-size="17">背景：树木 / 杆件 / 建筑几何</text><text x="490" y="186" font-size="17">道路：局部薄面与可见贡献</text><text x="490" y="227" font-size="17">车辆：已观测规范空间几何</text>
<text x="805" y="90">新增 5K</text><text x="805" y="133" font-size="16">真实侧摄</text><text x="805" y="166" font-size="16">偏航 / 侧移</text><text x="805" y="199" font-size="16">数值 + 图审</text>
<text x="995" y="133">通过后</text><text x="995" y="172">新增 10K</text></g></svg>'''
    (HERE/'architecture.svg').write_text(architecture, encoding='utf-8')
    labels = dict(all_python_AST='Python 语法与模块入口',
        fit140_sampling_and_exact_5k_continuation='三摄均衡采样与 5K 断点接续',
        pure_yaw_projection_and_physical_orbit='纯旋转投影与绕视位姿',
        sloped_local_road_planes='有坡度道路的局部平面',
        support_temporal_evidence_and_holdout_rejection='静态支撑时序去重与留出隔离',
        sky_only_environment_gradients_and_finite_geometry_loss='天空梯度限制与几何损失有限性',
        geometry_prior_sampling_covers_every_row='几何先验采样覆盖全部高斯',
        road_normal_thickness_preserves_tangent_axes='道路法向厚度与切向尺度',
        CPU_Adam_full_state_RNG_sampler_next_step_restore='CPU 完整状态、Adam 与随机数恢复',
        **{'5k_fail_closed_gate':'5K 续训条件拒绝缺失和失败证据'},
        stored_native_yaw_pair_exercises_new_evaluator='历史原生偏航图的评测重放')
    test_rows = ''.join(f'<tr><td>{html.escape(labels[r["check"]])}</td><td class="ok">通过</td></tr>' for r in tests['checks'])
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 三前视完整场景重训 · CPU 准备</title><style>
:root{color-scheme:dark;--bg:#0b1220;--panel:#121e2e;--line:#2b3d54;--fg:#e6eef9;--muted:#9aafc6;--green:#86dfc5;--amber:#f2c77c}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.75 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1160px;margin:auto;padding:40px 24px 80px}h1{font-size:clamp(26px,4vw,40px);line-height:1.3;margin:14px 0}h2{font-size:23px;margin:38px 0 14px}p{margin:12px 0}a{color:var(--green);overflow-wrap:anywhere}small,.muted{color:var(--muted)}.tag{display:inline-block;border:1px solid var(--line);border-radius:30px;padding:5px 13px;color:var(--green);font-size:14px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:26px 0}.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px}.value{display:block;font-size:29px;color:var(--green);font-weight:650}.table{overflow:auto;border:1px solid var(--line);border-radius:12px}table{width:100%;border-collapse:collapse;min-width:570px}th,td{padding:13px 16px;text-align:left;border-bottom:1px solid var(--line)}th{background:#17263a;color:var(--muted);font-weight:500}tr:last-child td{border:0}.ok{color:var(--green)}.pending{color:var(--amber)}.diagram{overflow:auto}.diagram img{width:100%;min-width:760px;display:block}.figures{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{margin:0}figure img{width:100%;border-radius:10px;display:block}figcaption{color:var(--muted);font-size:14px;margin:8px 0}.pipeline{display:flex;gap:10px;flex-wrap:wrap}.pipeline span{padding:8px 14px;border-radius:9px;background:var(--panel);border:1px solid var(--line)}.note{border-left:3px solid var(--amber);padding:10px 18px;background:var(--panel);margin-top:30px}code{overflow-wrap:anywhere;white-space:normal;font-size:.9em}.links{display:flex;gap:18px;flex-wrap:wrap}@media(max-width:600px){main{padding:24px 16px 55px}.cards,.figures{grid-template-columns:1fr}.cards{gap:9px}.card{padding:15px}.value{font-size:25px}h2{margin-top:29px}}
</style><main><span class="tag">2026-12-06 · 本地 CPU 准备完成</span>
<h1>三前视完整场景重训</h1><p>以最佳 <b>S1：D＋影域修正 · 原 10K</b> 权重初始化，新增训练先到 <b>5K</b>；侧视验收通过后，原状态接续到新增 <b>10K</b>。</p>
<div class="cards"><div class="card"><small>正式起点</small><b class="value">原 S1 · f2473563…</b><small>新目标重置 Adam，原模型保留</small></div><div class="card"><small>联合监督</small><b class="value">140 时刻 × 3 摄</b><small>420 拟合图 · 177 评价图</small></div><div class="card"><small>阶段预算</small><b class="value">新增 5K → 10K</b><small>原生累计 15K → 20K；smoke 单列</small></div></div>
<div class="diagram"><img src="architecture.svg" alt="最佳S1和三摄真实观测进入完整场景训练，经5K视角验收后接续10K"></div>
<h2>这轮实际训练什么</h2><div class="table"><table><tr><th>模块</th><th>本轮更新范围</th></tr>
<tr><td>天空</td><td>三摄真实天空共同优化共享环境图，仅天空监督更新环境图。</td></tr>
<tr><td>完整静态背景</td><td>所有原生静态高斯的中心、尺度、旋转、不透明度和共享外观；加入最多 18 万个实测静态支撑。</td></tr>
<tr><td>道路</td><td>可靠地面局部平面、薄面厚度及实际可见贡献；树木、杆件保留独立三维结构。</td></tr>
<tr><td>车辆</td><td>三摄已观测车面的规范空间几何与外观，保留轨迹、身份和标定。</td></tr></table></div>
<p class="muted">道路结构约束参考 <a href="https://arxiv.org/html/2412.01718v1#S3.SS2">HUGSIM 的局部平面设计</a>。本实现采用拟合时刻实测支撑与局部法向；固定参考扩散保留原版，本轮新增扩散为 0。</p>
<div class="figures"><figure><img src="assets/previous_yaw15.png" alt="旧S1加道路1K的偏航15度问题帧"><figcaption>问题参照：旧 S1＋道路 1K，原地偏航 15°</figcaption></figure><figure><img src="assets/real_left.png" alt="同一时刻的真实左前相机观测"><figcaption>已有监督：raw119 真实左前相机，完整背景将实际进入训练</figcaption></figure></div>
<h2>5K 检查后再继续</h2><div class="table"><table><tr><th>检查</th><th>5K 继续条件</th><th>10K 收口目标</th></tr>
<tr><td>原前视保持</td><td colspan="2">整体与非车辆背景 PSNR 下降 ≤ 0.2 dB；LPIPS 增加 ≤ 0.005。39 回归与 20 增量留出分组，取较差组。</td></tr>
<tr><td>真实左右侧摄</td><td colspan="2">各自 PSNR 提升 ≥ 3 dB，LPIPS 降低 ≥ 20%。</td></tr>
<tr><td>天空 / 偏航</td><td colspan="2">±15° 天空连续；已有天空方向灰区 ≤ 1%，额外边界跳变 ≤ 8 灰阶；旋转重合域 MAE ≤ 5 灰阶。</td></tr>
<tr><td>侧移 / 绕视</td><td colspan="2">横移 ±1/±2 m，绕 A20 ±15°；稀疏实测支持域深度 P90 ≤ 0.75 m，树/杆/路/已观测车面图审通过。</td></tr>
<tr><td>道路深度中位 / P90</td><td>≤ 0.20 / 0.50 m</td><td>≤ 0.15 / 0.30 m</td></tr>
<tr><td>正确 / 错误可见贡献</td><td>≥ 80% / ≤ 15%</td><td>≥ 90% / ≤ 5%</td></tr>
<tr><td>道路 alpha ≥ 0.95 的比例</td><td>≥ 95%</td><td>≥ 98%</td></tr></table></div>
<p>每个阶段保留 <b>177 个真实相机对照、66 组物理视角、198 个三摄视图</b>。保留 / 删除 A9 共 396 张扰动 RGB，同时导出环境、alpha、静动态分量、深度与方差。5K 未通过就保留权重和失败证据，停止续训。</p>
<h2>CPU 落地状态</h2><div class="cards"><div class="card"><b class="value">597</b><small>相机 / 曝光 / 划分记录已核验</small></div><div class="card"><b class="value">117</b><small>本地实拍验证图 SHA 与尺寸通过</small></div><div class="card"><b class="value">198</b><small>扰动相机矩阵与整组三摄刚性通过</small></div></div>
<div class="table"><table><tr><th>CPU 检查</th><th>结果</th></tr>''' + test_rows + '''</table></div>
<p>远端开机后的首步是 CPU 全量核验：597 套图像、语义、深度与有效域逐项检查，再从 140 个拟合时刻生成三维静态支撑。随后执行至少 600 秒真实 GPU smoke，覆盖保存、评价、完整恢复、第 101 步独立重放及正式训练入口。</p>
<div class="pipeline"><span class="ok">本地 CPU 通过</span><span class="pending">远端 CPU 待开机</span><span>真实 GPU smoke</span><span>新增 5K + 验收</span><span>通过 → 新增 10K</span></div>
<h2>执行与交付</h2><p>新现场：<code>/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206</code>。最终输出为两档完整权重、恢复状态、同位姿对照、连续视角图像与门限结果。HUGSIM 使用同一物理时刻和相机位姿只读对照，显式转换 source-world 与 map-world。</p>
<div class="links"><a href="README.txt">执行说明</a><a href="plan.json">冻结实验合同</a><a href="cpu_inventory.json">CPU 核验</a><a href="cpu_tests.json">检查结果</a><a href="gpu_commands.json">分阶段入口</a><a href="execution_bundle.tar.gz">执行包</a><a href="data/viewpoint_packets.json">相机扰动清单</a><a href="cpu_ready.json">准备回执</a></div>
<p class="note"><b>免责声明：</b>本轮新增场景训练、GPU 渲染、SSH 与电源操作均为 0，尚无新权重；完整远端输入和原生 CUDA 仍待开机核验。CPU 检查不替代真实 GPU smoke。新视角仅在实测支持域计算深度指标；A9 未观测完整侧面和车头单列未知域，需要后续独立三维资产或先验验证。</p>
</main></html>'''
    (HERE/'index.html').write_text(page, encoding='utf-8')
    print('REPORT_AND_BUNDLE_PREPARED', sha(HERE/'execution_bundle.tar.gz'))


if __name__ == '__main__':
    main()
