from pathlib import Path
from statistics import mean
from graph import architecture,grouped
import json
def read(k):return json.loads(Path(k+'.json').read_bytes())
def fmt(v):
    if isinstance(v,float):return f'{v:.4f}'
    return str(v)
def table(head,rows):
    header=''.join(f'<th scope="col">{x}</th>' for x in head.split('/'))
    return '<div class="pan"><table><thead><tr>'+header+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{fmt(v)}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def link(name,title):return f'<a href="{name}">{title}</a>'
p=read('evaluation')['results'];a=read('appearance');o=read('arena_run1')['runs'];t=read('check_run1')['traces']
d=read('dynamics_actual')['runs'];m=read('matched_summary')
q=read('closed_live01')['runs']
w=read('window_live01')['runs']
short=w['track_guard']['2s']
off=w['track_guard_off']
open_=w['track_guard_open']
labels={'actual':'实拍','s1':'S1 原生','recam':'ReCam','guard':'结构保护','mix':'等权混合'}
rows=[];openrows=[]
for k,title in labels.items():
    f=p[k]['paired'];v=o[k]['scores']
    if k!='actual':
        rows.append([title,a[k]['psnr_db'],a[k]['native_ts'],f['de1_m']['mean'],f['de1_m']['p90'],f['de3_m']['mean'],t[k]['moving']['mean_m'],t[k]['slow']['mean_m']])
    openrows.append([title,p[k]['log_deviation']['de1_m']['mean'],v['nc'],v['dac'],v['ttc'],v['c'],v['ep'],v['pdms']])
groups={f'{i:03d}–{min(i+19,198):03d}':[mean(p[k]['paired']['per_frame_1s'][i:i+20]) for k in ('s1','recam','guard')] for i in range(0,199,20)}
dynames=['实拍原计划','末端输出差分','当前速度直行','历史速度直行','历史速度 + 实拍输入的 UniAD 朝向','历史速度 + S1 输入的 UniAD 朝向']
drows=[[name,v['de1_m']['mean'],v['de3_m']['mean'],v['scores']['nc'],v['scores']['c'],v['scores']['pdms']] for name,v in zip(dynames,d.values())]
assert len(drows)==len(d)==6
cnames={'raw':'单帧','track':'跟踪','track_guard':'跟踪与保护','native_track_guard':'原生图与保护','track_guard_brake':'制动干预','track_guard_off':'失效保护','track_guard_open':'失效后继续'}
assert set(cnames)==set(q)
crows=[]
for key,name in cnames.items():
    v=q[key]
    crows.append([name,'故障' if v['fault_injection'] else '正常',v['anchors'],v['scores']['pdms'],v['rc'],v['ads'],v['final_gap_m'],'无' if v['episode_collision_s']==None else v['episode_collision_s']])
assert read('status')['n']==1008 and m['n']==243 and len(m['first_second_each'])==81
sources=read('research_sources')
repos=sources['repositories']
paper=sources['article'];wl="https://github.com/worldbench/WorldLens/tree/"+repos['worldbench/WorldLens']['commit']
da=read('arena_run1')['origin']
html='''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>scene-065 · 三目前视的规划一致性</title>
<style>
*{box-sizing:border-box}body{background:#0a121a;color:#dae6ed;font:16px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}main{max-width:1024px;padding:44px 30px;margin:auto}h1,h2{line-height:1.35;color:#f4f9fc}h1{font-size:clamp(27px,5vw,40px);margin:12px 0}h2{font-size:23px;margin:40px 0 10px;border-top:1px solid #31404f;padding-top:26px}p{margin:12px 0}strong,small,a{color:#65dcbd}small{font:600 13px/1.4 monospace;letter-spacing:.08em}a{text-decoration:underline;text-underline-offset:3px}figure{margin:24px 0 0;display:grid;grid-template-columns:repeat(4,1fr);gap:14px 29px}figure span{background:#102535;border:1px solid #315468;border-radius:6px;text-align:center;padding:10px 4px;position:relative}figure span:not(:nth-child(4n)):after{content:"→";color:#77b9cf;position:absolute;left:100%;width:29px}figure span:nth-child(4n){color:#74e9ca;background:#0f2c2d;border-color:#296952}.pan{overflow:auto;border:1px solid #294250;border-radius:8px}table{font-size:14px;text-align:right;width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:10px 12px;border-bottom:1px solid #213342}th{color:#a9c5d7;background:#152633;font-weight:500}td:first-child,th:first-child{text-align:left}td:last-child{color:#7ae4c9}td:first-child{font-weight:600;color:white}tr:hover{background:#142530}.aux{font-size:14px;color:#a6b9c8}svg{display:block;width:100%;min-width:620px;margin-top:14px}.legend{font-size:14px;word-spacing:1em}.chart{overflow:auto}.foot{margin-top:28px;padding-top:18px;border-top:1px solid #294250} @media(max-width:630px){main{padding:28px 14px}body{font-size:15px}figure{font-size:12px;gap:8px 14px}figure span{display:flex;align-items:center;justify-content:center}figure span:not(:nth-child(4n)):after{width:14px}h2{font-size:21px}}
</style></head><body><main>'''
html+=f'''<small>SCENE-065　/　WORLDLENS　/　2026.12.12</small>
<h1>三目前视的规划一致性</h1>
<p>同一段 19.8 秒的行车记录中，ReCam 将 UniAD 相对实拍的 1 秒规划差从 <strong>0.243 米降至 0.098 米</strong>。改善集中在低速排队时段。实拍输入下，UniAD 计划与实驶仍相差 2.441 米。</p>
{architecture()}
<h2>原机位 · 199 个时刻</h2>
<p>三个前视相机共 597 幅图。各组共享运动信息、标定、直行指令和黑色后视图。将 10 Hz 记录拆为五条分别重置的 2 Hz 历史。依照 {link(paper,'WorldLens 式 15')}，先计算合成与实拍规划在 0.5 秒和 1 秒处的平面距离，再取平均。</p>
{table('输入/PSNR · dB/时序分数/1 秒差 · m/P90 · m/3 秒差 · m/行驶 · m/低速 · m',rows)}
<p class="aux">表中 1 秒差、P90 和 3 秒差均为相对实拍的配对距离。行驶与低速以 1 米/秒划分，分别有 99 与 100 帧，均列 1 秒规划差。时序分数采用 WorldLens 的原版实现。</p>
<div class="legend"><span style="color:#8d9caf">● S1</span> <span style="color:#65dcbd">● ReCam</span> <span style="color:#f3c56a">● 结构保护</span> 每组连续帧的平均规划差（米）</div>
<div class="chart">{grouped(groups)}</div>
<p>ReCam 在 129 帧上更接近实拍规划，五条历史的平均差均下降。等权混合两套合成图获得最高 PSNR，规划差却增至 0.211 米。结构保护在图像残差大或边缘强的位置降低 ReCam 权重，平均差再降 6.68%，但只有 101 帧改善，收益主要集中于末尾 39 帧。行驶阶段仍以 S1 原生的配对差最小。</p>
<h2>闭环同位姿 · 81 个时刻</h2>
<p>在已执行的轨迹上固定自车与交通参与者，逐帧核验 243 张在线原生底图。最大自车位置偏移为 {max(m['same_position_offset_m']):.3f} 米。三组输入共运行 243 次 UniAD，黑图组保留运动信息。</p>
{table('同一状态的两种输入/1 秒规划分歧 · m/3 秒规划分歧 · m',[['原生 ↔ 局部 ReCam',m['mean_pair_L2_1s_m'],m['mean_pair_L2_3s_m']],['原生 ↔ 全黑',m['native_vs_blank']['one_s_m'],m['native_vs_blank']['three_s_m']],['局部 ReCam ↔ 全黑',m['recam_vs_blank']['one_s_m'],m['recam_vs_blank']['three_s_m']]])}
<p>同一时刻把原生输入改成黑图，有 {read('blank_check')['pairs']['native']['n_exceeding_pair']} 帧的规划分歧超过局部 ReCam。{link('blank_check.json','黑图核验')}保留了三目前视均为黑色、运动信息逐帧相等的检查。</p>
<h2>开环 · 169 条三秒计划</h2>
<p>按每条完整未来记录评估六个规划点。{link(da,'DriveArena 原版评分器')}结合无碰撞、可行驶区域、碰撞时间、舒适度与进度计算 PDMS。直接输入实驶轨迹时，169 条记录的各项均为 1。</p>
{table('输入/1 秒实驶差 · m/无碰撞/可行驶区/碰撞时间分/舒适度/进度/PDMS',openrows)}
<p>{link('sat_check.json','独立分离轴法复核')}的五组无碰撞比例均与评分器一致。实拍输入时，169 条未来计划中有 129 条与同期日志车框相交，首次相交均涉及前车 A9，其中 64 条首次相交在 1.5 秒。ReCam 有 132 条，结构保护有 131 条。</p>
<h2>动力学诊断 · 168 个时刻</h2>
<p>剔除首帧的速度初始化。用过去最多半秒速度估计加速度，限于 −3 至 +2 米/秒²，再按半秒间隔积分。另设一组，一秒内逐步转向前三个 UniAD 规划点的中位方位角。各方法均保留完整 3 秒评价窗口。</p>
{table('轨迹来源/1 秒实驶差 · m/3 秒实驶差 · m/无碰撞/舒适度/PDMS',drows)}
<p>该直路片段中，历史速度直行和使用图像朝向的结果接近。速度历史解释了绝大部分改善。原计划的分段峰值加速度中位数为 8.21 米/秒²。</p>
<h2>独立闭环 · 在线三目</h2>
<p>以 StreetWorld 驱动交通，用检测与跟踪结果控制自车。相机故障组从 1.5 秒起将三幅图置黑。按 0.1 秒间隔滚动评价 2 秒执行片段。以 8.22 米日志参考线上的终点投影计算路线完成率 RC。驾驶分 ADS 为 PDMS × RC，另列回合内整车首次接触。</p>
{table('场景/相机/窗口/PDMS/RC/ADS/终点净距 · m/碰撞 · s',crows)}
<p>{link('window_live01.json','窗口敏感性')}　失效保护与失效继续两组的 ADS 在 1、2、3 秒窗口分别为 {off['1s']['ads']:.3f} / {open_['1s']['ads']:.3f}、{off['2s']['ads']:.3f} / {open_['2s']['ads']:.3f}、{off['3s']['ads']:.3f} / {open_['3s']['ads']:.3f}。1 秒时发生碰撞的分支反而得分更高。主例 61 个两秒窗口中，{short['automatic_ep_1_count']} 个满足短轨迹进度自动满分的条件。应同时查看回合终止原因。</p>
<p class="aux">原始记录与检查　{link('protocol.md','协议')}　{link('evaluation.json','规划差')}　{link('check_run1.json','独立复算')}　{link('matched_summary.json','同位姿分歧')}　{link('arena_run1.json','开环')}　{link('dynamics_actual.json','动力学')}　{link('closed_live01.json','闭环')}　{link('weights.json','权重装载核验')}　{link(wl,'WorldLens 源码')}</p>
<p class="aux foot"><b>免责声明</b>　单场景原机位实拍参与 ReCam 生成，无独立测试集。偏移机位缺少实拍真值，只能测量规划分歧。手工适配的三路前视、短路线及滑窗执行轨迹有别于完整官方基准，RC 也可能在碰撞前已接近饱和。闭环驾驶器独立于 UniAD，本页的 UniAD 推断均为固定状态重放。</p>
</main></body></html>'''
Path('index.html').write_text(html,encoding='utf8')
