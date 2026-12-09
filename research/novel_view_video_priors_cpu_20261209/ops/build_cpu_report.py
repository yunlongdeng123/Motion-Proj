"""Small route-decision report; media are stored on D:, weights remain remote."""
from pathlib import Path
import html
import json
import re
import shutil
import subprocess

WORK=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
REPORT=WORK/'deliverables/research/NovelView_video_priors_cpu_20261209'
MEDIA=Path('D:/worldsim_artifacts/NovelView_video_priors_cpu_20261209/media')


def read(name,default=None):
    p=HERE/'evidence'/name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    assets=REPORT/'assets'
    if not assets.exists():
        subprocess.run(['cmd','/c','mklink','/J',str(assets),str(MEDIA)],check=True,capture_output=True)
    assert assets.resolve()==MEDIA.resolve()
    evidence=REPORT/'evidence';evidence.mkdir(exist_ok=True)
    for p in (HERE/'evidence').glob('*'):
        assert p.stat().st_size<300000 and p.suffix in ['.json','.log']
        shutil.copyfile(p,evidence/p.name)
    shutil.copyfile(HERE/'route_contract.json',REPORT/'route_contract.json')
    scene=read('scene_cpu_ready.json');audit=read('inputs_cpu_audit.json');geo=read('geometry_probes_cpu.json')
    strict=read('strict_cpu_weight_load.json');native=read('native_preprocess_cpu.json');state=read('final_cpu_status.json')
    revisions=read('source_revisions.json',[])
    mirror=read('runtime_mirror_switch.json',{})
    ready=bool(strict and native and state and state['status']=='CPU_READY_GPU_SMOKE_PENDING')
    status='ReCam CPU 准备完成 · GPU smoke 待执行' if ready else 'CPU 输入已核验 · 运行环境收尾中'
    fraction=[r['valid_fraction'] for r in geo['records']]
    coverage=f'{min(fraction)*100:.1f}%–{max(fraction)*100:.1f}%'
    source_rows=''.join(f'<tr><td>{html.escape(r["name"])}</td><td><code>{r["commit"]}</code></td></tr>' for r in revisions)
    test_log=HERE/'evidence/official_cpu_tests.log'
    test_summary=re.search(r'\d+ passed[^\r\n]*',test_log.read_text()) if test_log.exists() else None
    checks=[('实拍与时间轴','121帧上下文，评估 raw104–143 共40帧，10Hz'),
            ('同机位条件','484个相机查询，160个关键帧查询；旋转保持不变'),
            ('物理位姿复核',f'与既有同位姿查询最大差 {scene["prior_physical_pose_max_error"]:.2e}'),
            ('共同视场',f'832×468；三套内参的投影映射最大差 {audit["common_projection_max_error_px"]:.2e}px'),
            ('白车锁定','数据实例3 · NTjq-OhZ_97OMJ4xwJAxXg；160个评估查询均有投影'),
            ('实测几何','3个时刻×4个偏移；五帧点云聚合，车辆按各自轨迹补偿'),
            ('公开权重','ReCamDriving + Wan VAE，远端 SHA 校验通过'),
            ('官方 CPU 测试',test_summary.group(0) if test_summary else '待完成'),
            ('真实权重 CPU 加载',strict['status'] if strict else '待运行环境安装完成'),
            ('原生逐帧预处理与视频读取',native['status'] if native else '待运行环境安装完成'),
            ('CPU 内存边界','无卡模式2GiB；逐帧核验，原生整段堆叠与GPU推理一并验收')]
    check_rows=''.join(f'<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>' for a,b in checks)
    body=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>scene-065 · 新视角视频先验与路线选择</title>
<style>
:root{color-scheme:dark;--bg:#0a111c;--card:#121e2c;--line:#2b3f52;--text:#e9f0f6;--muted:#9aafc0;--green:#8cddc0;--blue:#8cbeff;--amber:#f1ce88}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:36px 24px 56px}h1{font-size:32px;line-height:1.3;margin:12px 0}h2{font-size:23px;margin:34px 0 12px}h3{font-size:18px;margin:0 0 10px}p{margin:8px 0 14px}.eyebrow,.muted,figcaption{color:var(--muted)}.eyebrow{font-size:13px;letter-spacing:.06em}.lead{font-size:19px;max-width:930px}.badge{display:inline-block;color:var(--green);background:#18342e;border:1px solid #31584e;border-radius:99px;padding:5px 13px;font-size:13px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.card,figure,.diagram{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px}figure{margin:16px 0}figure img,video{display:block;width:100%;height:auto;border-radius:8px}figcaption{font-size:13px;margin-top:10px}.number{color:var(--green);font-size:13px}strong{color:#f6f9fc}a{color:var(--blue);text-underline-offset:3px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{border-bottom:1px solid var(--line);padding:13px 12px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:500}.scroll{overflow:auto;border:1px solid var(--line);border-radius:12px}code,pre{font:12px/1.6 Consolas,monospace;overflow-wrap:anywhere}.diagram{padding:12px;overflow:auto}.diagram svg{display:block;min-width:760px;width:100%;height:auto}.diagram text{font-family:system-ui,"Microsoft YaHei",sans-serif}details{border:1px solid var(--line);border-radius:12px;padding:15px 18px;margin:15px 0}summary{cursor:pointer;color:var(--blue)}pre{white-space:pre-wrap;color:var(--muted)}.foot{border-top:1px solid var(--line);padding-top:20px;margin-top:30px;font-size:13px;color:var(--muted)}.split{display:grid;grid-template-columns:1fr 1fr;gap:16px}.small{font-size:14px}.route td:first-child{min-width:180px}.sources a{margin-right:18px;display:inline-block}.architecture-title{color:var(--muted);font-size:13px;margin:0 0 8px}.ok{color:var(--green)}@media(max-width:760px){main{padding:24px 16px 40px}h1{font-size:26px}.grid,.split{grid-template-columns:1fr}.lead{font-size:17px}th,td{padding:10px;font-size:13px}.card{padding:17px}.diagram{padding:8px}}
</style><main>
<div class="eyebrow">scene-065 / OmniRe 40K / 2026-12-09</div>
<h1>先判断视频参考是否足够，再决定几何融合投入</h1>
<p class="lead">优先跑 ReCamDriving。用白车附近40帧检查身份、车身形状、轮廓位置和标线；只有位置或结构仍不稳定时，再引入独立 LiDAR 条件和区域融合。</p>
<span class="badge">__STATUS__</span>
<h2>三组实验，三个不同决策</h2>
<div class="grid">
<article class="card"><div class="number">01 · 先执行</div><h3>ReCamDriving</h3><p>实拍视频 + OmniRe 40K 横移渲染。</p><p class="small">验证完整外观参考能否稳住同一辆白车，并同时保持位置和道路结构。成功后作为离线三维修复教师。</p></article>
<article class="card"><div class="number">02 · 几何诊断</div><h3>StreetCrafter</h3><p>彩色实测 LiDAR + 实拍参考图。</p><p class="small">验证独立几何证据能否改善车辆位置、轮廓及道路。使用纯噪声初始化，关闭目标帧潜变量钉死和高斯渲染引导。</p></article>
<article class="card"><div class="number">03 · 后续融合</div><h3>PRG-Fusion</h3><p>高斯 + LiDAR + 保留／修复／生成区域。</p><p class="small">在前两组结果支持融合路线后再投入。官方约70GB显存；还需从本场景提取可靠性标签。</p></article>
</div>
<h2>组件与数据流</h2>
<div class="diagram" role="img" aria-label="实拍、OmniRe和激光雷达分别进入视频先验模型，统一评价40帧，再决定三维修复路线">
<svg viewBox="0 0 1100 300" xmlns="http://www.w3.org/2000/svg"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#8cddc0"/></marker></defs>
<g fill="#172a3b" stroke="#39566f"><rect x="15" y="24" width="230" height="72" rx="9"/><rect x="15" y="114" width="230" height="72" rx="9"/><rect x="15" y="204" width="230" height="72" rx="9"/><rect x="340" y="24" width="235" height="72" rx="9"/><rect x="340" y="114" width="235" height="72" rx="9"/><rect x="340" y="204" width="235" height="72" rx="9"/><rect x="670" y="77" width="205" height="145" rx="9"/><rect x="940" y="96" width="145" height="108" rx="9"/></g>
<g stroke="#8cddc0" stroke-width="2" fill="none" marker-end="url(#arrow)"><path d="M245 60H340"/><path d="M245 150H290V80H340"/><path d="M245 240H310V150H340"/><path d="M245 60H275V132H340"/><path d="M245 150H285V224H340"/><path d="M245 240H340"/><path d="M575 60H620V112H670"/><path d="M575 150H670"/><path d="M575 240H620V186H670"/><path d="M875 150H940"/></g>
<g fill="#e9f0f6" font-size="18" text-anchor="middle"><text x="130" y="54">原始实拍视频</text><text x="130" y="77" font-size="13" fill="#9aafc0">固定白车身份参考</text><text x="130" y="144">OmniRe 40K</text><text x="130" y="167" font-size="13" fill="#9aafc0">同机位横移渲染</text><text x="130" y="234">实测 LiDAR + 轨迹</text><text x="130" y="257" font-size="13" fill="#9aafc0">车辆运动补偿</text><text x="457" y="54">ReCamDriving</text><text x="457" y="77" font-size="13" fill="#9aafc0">视频参考 + 高斯条件</text><text x="457" y="144">StreetCrafter</text><text x="457" y="167" font-size="13" fill="#9aafc0">稀疏几何 + 外观参考</text><text x="457" y="234">PRG-Fusion</text><text x="457" y="257" font-size="13" fill="#9aafc0">高斯 + LiDAR + 区域标签</text><text x="772" y="108">同一40帧评价</text><text x="772" y="143" font-size="15">身份 · 形状</text><text x="772" y="172" font-size="15">位置 · 道路</text><text x="772" y="202" font-size="13" fill="#9aafc0">±1m → ±2m</text><text x="1012" y="133">路线选择</text><text x="1012" y="162" font-size="14">三维修复教师</text><text x="1012" y="185" font-size="14">几何约束／融合</text></g></svg></div>
<h2>固定关键片段</h2>
<div class="scroll"><table><thead><tr><th>项目</th><th>本轮安排</th><th>接入要点</th></tr></thead><tbody>
<tr><td>共同评价</td><td>raw104–143，40帧，10Hz</td><td>右移 −1、+1、−2、+2m；先看±1m</td></tr>
<tr><td>ReCamDriving</td><td>真实上下文 raw64–184，共121帧</td><td>现成权重固定121帧；只导出关键40帧，不做199帧拼接</td></tr>
<tr><td>StreetCrafter</td><td>104–128、119–143 两个25帧窗口</td><td>重叠10帧单独检查一致性；两窗口均以实拍图提供外观</td></tr>
<tr><td>PRG-Fusion</td><td>后续使用 raw78–170，共93帧</td><td>保留官方原生时长；共同评价仍为40帧</td></tr>
<tr><td>相机与播放</td><td>统一物理相机、裁剪内参及10Hz</td><td>ReCam正号为向右，与旧横移命名相反；默认24fps导出改为10fps</td></tr>
</tbody></table></div>
<div class="split"><figure><video controls muted playsinline preload="metadata" src="assets/source_key40.mp4"></video><figcaption>真实输入 · raw104–143 · 40帧。GPU阶段使用匹配上下文。</figcaption></figure><figure><img src="assets/119_track_catalog.png" alt="实拍raw119及独立三维轨迹投影，目标白车编号3"><figcaption>目标锁定为白车3；同时保留附近2、11等干扰车辆，检查身份是否串换。</figcaption></figure></div>
<h2>独立几何输入已有实测支撑</h2>
<figure><img src="assets/lidar_geometry_probes.jpg" alt="CPU投影的独立激光雷达几何，raw119左右横移一米"><figcaption>CPU 几何预览 · 左右横移1m。黑色为无实测投影；展示用3像素点放大，保存的原始投影为1像素。</figcaption></figure>
<p class="small">三个关键时刻已完成12个偏移探针。五帧扫描先将各车辆变换到自身规范坐标，再放到目标时刻；全图有效投影占比 __COVERAGE__。这些点能提供车辆和道路的结构锚点，纹理补全仍交给实拍参考与生成先验。</p>
<h2>如何影响后续技术路线</h2>
<div class="scroll"><table class="route"><thead><tr><th>关键观测</th><th>路线决策</th><th>下一步投入</th></tr></thead><tbody>
<tr><td>ReCam身份、形状、位置和标线同时改善</td><td>视频先验作为离线三维修复教师</td><td>增加跨视角一致性后，修正高斯几何与外观；保留三维状态和物理查询</td></tr>
<tr><td>外观好看，但车辆位置或标线仍漂移</td><td>优先补独立几何约束</td><td>推进StreetCrafter；把实测深度、遮挡边界和轨迹作为约束</td></tr>
<tr><td>LiDAR稳住位置，但车辆身份仍不稳</td><td>外观与几何需要融合</td><td>先做轻量区域融合验证；证据支持后再投入PRG级资源</td></tr>
<tr><td>两组在±1m已共同失败</td><td>先回查输入与重建结构</td><td>定位标定、曝光时序、点云配准和遮挡支撑，再决定是否微调</td></tr>
</tbody></table></div>
<p class="small">验收按四项分别记录：身份切换与重复车身；车体碎裂和运动归一化轮廓抖动；相对三维标注／LiDAR的偏离；标线断裂与横跳。逐帧检查身份，关键时刻固定为104、119、134、143；三组输出映射到相同832×468视场。</p>
<h2>CPU 落地核验</h2><div class="scroll"><table><tbody>__CHECKS__</tbody></table></div>
<details><summary>GPU阶段入口与停止条件</summary><p class="small">先渲染原生832×480条件，再做至少600秒真实GPU smoke，覆盖121帧编解码、50步采样、显存、输出保存、完整固定seed冷重放和下一偏移入口。正式队列受smoke回执约束；中断片段在新目录重放，完整片段校验后复用。</p><pre>远端：/root/autodl-tmp/_wsjob/NovelView_video_priors_20261209
现有 OmniRe 环境：ops/render_video_conditions.py
独立 ReCam 环境：ops/run_recam_keyclip.py --offset 1 --stage engineering
正式合同：route_contract.json
当前GPU推理：0；场景训练：0；扩散训练：0</pre></details>
<details><summary>公开实现与版本</summary><div class="scroll"><table><tbody>__REVISIONS__</tbody></table></div><p class="small">StreetCrafter 原生接口默认可锁定首帧潜变量；对照配置要求 cond_indices=[]、禁用 sample_guidance，正式接入时验证。PRG公开仓库提供区域标签读取，场景可靠性提取仍需适配；公开demo的区域权重与<a href="https://arxiv.org/html/2609.06948v1">论文</a>表述不同，后续按固定代码版本单列。</p></details>
<p class="sources small"><a href="https://github.com/Iron-LYK/ReCamDriving">ReCamDriving 官方实现</a><a href="https://github.com/zju3dv/street_crafter">StreetCrafter 官方实现</a><a href="https://github.com/Pre-cici/PRG-Fusion/blob/03ee9cc4c85e67f6ecf91512ca670080f3156d4d/docs/inference.md">PRG 输入与显存要求</a><a href="route_contract.json">冻结实验合同</a><a href="evidence/inputs_cpu_audit.json">CPU核验回执</a><a href="../OmniRe_lateral_40k_20261209/index.html">OmniRe40K基线</a></p>
<p class="foot">免责声明：本页完成CPU准备与输入诊断，尚无生成模型效果结论，实际显存适配待GPU smoke；2GiB无卡配额下原生整段载入触发过OOM，121帧已改用逐帧原生预处理核验，完整堆叠与主机内存检查留待GPU模式。LiDAR探针使用帧级轨迹补偿及前视颜色，正式StreetCrafter投影和三摄着色仍待适配。新视角没有实拍RGB真值，三维投影框为包络而非精确可见轮廓，稀疏实测支撑不代表完整表面。三个方法的骨干及训练集不同，结果用于路线判断；整段视频参考读取未来帧，修复成功还需跨视角一致性与三维绑定，才能推进因果闭环接口。</p>
</main></html>'''
    body=body.replace('__STATUS__',status).replace('__COVERAGE__',coverage).replace('__CHECKS__',check_rows).replace('__REVISIONS__',source_rows)
    (REPORT/'index.html').write_text(body,encoding='utf-8')
    proof=dict(status='CPU_REPORT_BUILT',cpu_preparation_complete=ready,media_store=str(MEDIA),
               route_scope=dict(raw=[104,143],frames=40,offsets_right_m=[-1,1,-2,2]),
               neural_generation_results=None,remote_only_weights=True)
    (REPORT/'report_status.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))


if __name__=='__main__':main()
