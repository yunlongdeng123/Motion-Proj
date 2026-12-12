"""Check the small paired receipts without the dataset or model weights."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
J=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))
H=lambda p:sha256((ROOT/p).read_bytes()).hexdigest()
NAMES={'real':'纯真实','both':'各半混合'}
METRICS={'score':'EPDMS','no_at_fault_collisions':'无责任碰撞','drivable_area_compliance':'可行驶区合规',
         'driving_direction_compliance':'方向合规','traffic_light_compliance':'交通信号合规',
         'ego_progress':'行程进度','time_to_collision_within_bound':'碰撞时间裕度',
         'lane_keeping':'车道保持','history_comfort':'历史舒适度','two_frame_extended_comfort':'相邻计划舒适度'}

def check(tag):
    p='delivery/'+tag
    paired=J(p+'_paired.json')
    scores=J(p+'.json')
    assert H(p+'_paired.json')==scores['group_data_sha256']
    assert H('preregistered.json')==scores['reg']
    reg=J('preregistered.json')
    rows=paired['groups']
    keys=paired['key_order']
    assert [g['group'] for g in rows]==reg['start']+([] if tag=='screen' else reg['remainder'])
    assert len({g['group'] for g in rows})==len(rows)==scores['n_groups']
    assert len({g['recording'] for g in rows})==scores['n_recordings']
    assert sum(g['count'] for g in rows)==scores['valid_tokens']
    assert Counter(g['city'] for g in rows)==scores['by_city']
    assert scores['status']=='PASS'
    for r in scores['combined']['per_seed']:
        for arm in NAMES:
            k=keys.index(arm+'_'+str(r['seed']))
            expected=mean(g['scores'][k] for g in rows)
            assert abs(r[arm]-expected)<1.e-12
    for k in ('combined','stage1','stage2'):
        for arm in NAMES:
            expected=mean(r[arm] for r in scores[k]['per_seed'])
            assert abs(expected-scores[k][arm]['score'])<1.e-12
    print('checked',tag,len(rows),scores['valid_tokens'],scores['combined']['delta']['score'])
    return scores

def summarize(s):
    delta=s['combined']['delta']['score']*100
    lo,hi=[v*100 for v in s['combined']['paired_recording_bootstrap_95_percent']]
    direction='上升' if delta>0 else '下降' if delta<0 else '持平'
    uncertainty='区间跨过零，差异方向仍不确定。' if lo<=0<=hi else '该配对区间未跨过零。'
    return f'合成数据替换一半训练样本后，综合评分{direction} {abs(delta):.2f} 分。按录制分组重采样的配对 95% 区间为 [{lo:+.2f}, {hi:+.2f}] 分。{uncertainty}'

def row(label,section,metric='score'):
    a,b=[section[k][metric]*100 for k in NAMES]
    return f'| {label} | {a:.2f} | {b:.2f} | {b-a:+.2f} |'

def main(write):
    e=J('delivery/evidence.json')
    for local,digest in e['scripts'].items():assert H(local)==digest,local
    assert H('preregistered.json')==J('delivery/training.json')['preregistered_sha256']
    assert H('adapt.py')==J('delivery/followup.json')['script_sha']
    assert H('error_analysis.py')==J('delivery/error_analysis.json')['script_sha']
    a=check('screen')
    full=(ROOT/'delivery/full.json').exists()
    b=check('full') if full else a
    if full:
        small=J('delivery/screen_paired.json')
        big=J('delivery/full_paired.json')
        lookup={r['group']:r for r in big['groups']}
        assert small['key_order']==big['key_order']
        assert all(lookup[r['group']]==r for r in small['groups'])
        print('Matched all 34 shared group receipts including 204 model scores.')
    if not write:return
    phase='全部 225 组' if full else '预先固定的 34 组'
    lines=[f'# SimScale 数据增强对照 · {phase}',
           '',summarize(b),'',
           '~~~mermaid','flowchart LR','  A[真实日志 / 仿真示范] --> B[固定预算训练]',
           '  B --> C[历史自车运动规划器]','  C --> D[原版两阶段模拟]','  D --> E[配对 EPDMS]',
           '  C --> F[独立留出轨迹误差]','~~~','',
           '## NAVSIM v2.2 伪闭环评测','',
           f'主表包含 {b["n_groups"]} 组、{b["n_recordings"]} 次录制，{b["stage1_tokens"]} 个原始场景与 {b["stage2_tokens"]:,} 个第二阶段场景。每个模型均完成相同的全部场景，共 {b["total_policy_evaluations"]:,} 次正式评分。各分项与总分均换算为百分制，越高越好。差值为混合组减纯真实组。','',
           '| 评测范围 | 纯真实 | 混合 | 差值 |','| --- | ---: | ---: | ---: |',
           row('综合 EPDMS',b['combined']),row('第一阶段',b['stage1']),row('第二阶段',b['stage2'])]
    if full:lines.append(row('34 组验收子集',a['combined']))
    for seed in b['combined']['per_seed']:
        lines.append(f'| 种子 {seed["seed"]} | {seed["real"]*100:.2f} | {seed["both"]*100:.2f} | {seed["delta"]*100:+.2f} |')
    lines.extend(['',f'先对三个训练种子的每组综合分取均值，再做组内比较。混合组在 {b["combined"]["mappings_better"]} 组上更高，{b["combined"]["mappings_worse"]} 组上更低，{b["combined"]["mappings_tied"]} 组持平。','',
                  '| 分项 | 第一阶段纯真实 | 第一阶段混合 | 第二阶段纯真实 | 第二阶段混合 |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for m,label in METRICS.items():
        if m=='score':continue
        lines.append('| '+label+' | '+' | '.join(f'{100*b[stage][arm][m]:.2f}' for stage in ('stage1','stage2') for arm in NAMES)+' |')
    lines.extend(['','综合分沿用官方顺序，先将每条分支的第一阶段分数与第二阶段加权分数相乘，再对分支和场景组求平均。整体两阶段均分不能直接相乘。34 组验收子集属于全量 225 组的一部分。','',
                  '## 独立留出轨迹误差','',
                  '每组以 1,920 个不同锚点训练。混合组含 960 个真实样本、480 个仿真交通样本和 480 个仿真恢复样本。按录制等权的四秒平均位移误差以米计，越小越好。','',
                  '| 留出来源 | 片段 | 纯真实 | 混合 | 差值 |','| --- | ---: | ---: | ---: | ---: |'])
    training=J('delivery/training.json')
    for k,name in [('mini','实拍日志'),('pdm','仿真交通'),('recovery','仿真恢复')]:
        r=training['holdout'][k]
        lines.append(f'| {name} | {r["real"]["n"]} | {r["real"]["equal_recording_ADE_m"]:.3f} | {r["both"]["equal_recording_ADE_m"]:.3f} | {r["paired_log_ADE_delta_m"]:+.3f} |')
    lines.extend(['','混合训练在两组仿真示范上更接近标签，真实日志的轨迹误差增大。','',
       '## 补充实验','',
       '另外 11 次未参与主评测或训练的录制中，有 2 次全部缺少路线标注。按原有筛选保留 9 次录制共 775 个完整片段。训练前固定四组，随后保留全部结果。镜像同步变换侧向位置、速度、加速度、朝向及对应标签，不增加锚点数。筛选组只用训练标签计算与短时运动外推的偏差，保留偏差小于 2 米的仿真样本。','',
       '| 补充训练 | 平均位移误差（米） | 相对纯真实（米） |','| --- | ---: | ---: |'])
    follow=J('delivery/followup.json')['table']
    for k,name in [('real','纯真实'),('mirror','真实日志随机镜像'),('filtered','12.5% 筛选仿真'),('mirror_filtered','12.5% 筛选仿真并镜像')]:
        lines.append(f'| {name} | {follow[k]["ade_m"]:.3f} | {follow[k]["paired_delta_vs_real_m"]:+.3f} |')
    lines.extend(['','事后在相同的 775 个片段复算主实验混合组，误差为 0.922 米。筛选、降低仿真占比并镜像后的误差为 0.673 米，仍高于纯真实组的 0.638 米。移动片段的平均误差由 1.379 米降至 0.959 米，纯真实组为 0.914 米。','',
      '[方法、官方来源与复现命令](README.md) · [冻结方案](preregistered.json) · [训练结果](delivery/training.json) · [独立轨迹核验](delivery/followup.json) · [分组误差](delivery/error_analysis.json) · [34 组评分](delivery/screen.json)'+(' · [225 组评分](delivery/full.json)' if full else ''),'',
      '**免责声明**　评测使用真实发布的 NAVSIM v2.2 场景、SimScale 原版评分代码和自研自车历史输入模型。结果反映这套策略、数据量和三个固定训练种子的表现。模型没有读取相机，结果不能归因于 ReCam 图像或用于推断实际道路部署效果。'])
    filename='RESULTS.md' if full else 'SCREEN.md'
    (ROOT/filename).write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    print(filename,H(filename))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    main(p.parse_args().write)
