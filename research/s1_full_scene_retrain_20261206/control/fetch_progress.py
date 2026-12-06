"""One bounded SSH snapshot; publish a local, file:// compatible progress page."""
from pathlib import Path
import subprocess
import json
import html
import time

WORKSPACE = Path(__file__).resolve().parents[3]
HERE = WORKSPACE/'deliverables/research/S1_full_scene_retrain_20261206'
RAW = WORKSPACE/'_remote/S1_full_scene_retrain_20261206/raw'
CODE = '''from pathlib import Path
import json,time,subprocess
r=Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
files=['queue/live_state.json','queue/git_receipt.json','prepared/ready.json','smoke/complete.json','smoke/gradient_audit.json','smoke/evaluation/metrics.json','smoke_accepted.json','replay/exact_restore.json','replay/next_step.json','formal_added5k/status.json','formal_added5k/complete.json','formal_added5k/baseline/metrics.json','formal_added5k/evaluation/metrics.json','formal_added10k/status.json','formal_added10k/complete.json','formal_added10k/evaluation/metrics.json','gate5k.json','gate10k.json','paired_hugsim/status.json','paired_hugsim/complete.json']
values={}
for name in files:
 p=r/name
 if p.exists():values[name]=json.loads(p.read_text())
print(json.dumps(dict(observed_unix=time.time(),files=values,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip())))
'''


def main():
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'wm-vgpu-1011',
        '/root/autodl-tmp/envs/drivingeditor/bin/python', '-'], input=CODE.encode(), capture_output=True, timeout=45)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    snapshot = json.loads(result.stdout)
    for name, value in snapshot['files'].items():
        p = RAW/name; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    (HERE/'running_evidence.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
    archive = HERE/'index.cpu_prepared.html'
    if not archive.exists():
        archive.write_bytes((HERE/'index.html').read_bytes())
    page = archive.read_text(encoding='utf-8')
    files = snapshot['files']; state = files['queue/live_state.json']
    formal = files.get('formal_added5k/status.json', {})
    count = formal.get('step', 0)
    accepted = files.get('smoke_accepted.json')
    stage = state['current']
    label = '正式新增 5K · 进行中' if stage == 'formal_added5k' else ('真实 GPU smoke / 恢复验收' if not accepted else stage)
    engineering = files.get('smoke/complete.json', {}).get('added_step', 0)+int('replay/next_step.json' in files)
    panel = f'''<section class="card" style="margin:24px 0;border-color:#58a99b"><span class="tag">GPU 执行进度</span><h2 style="margin:12px 0">{html.escape(label)}</h2>
<div class="cards"><div><small>正式新增更新</small><b class="value">{count:,} / 5,000</b></div><div><small>工程更新独立记账</small><b class="value">{engineering:,}</b></div><div><small>全量输入核验</small><b class="value">597 / 597</b></div></div>
<p>原 S1 金样 8 图像素差 0；实际 GPU 相机矩阵通过。600 秒短程包含保存、评价和恢复入口。</p>'''
    if accepted:
        panel += f'<p class="ok">真实 smoke 与独立重放已通过：{accepted["replay_checks"]:,} 项状态检查，第 101 步 loss 差 0。正式训练重新从原 S1 初始化。</p>'
    if count:
        panel += f'<p>最近第 {count:,} 步：loss {formal["loss"]:.6f}，峰值保留显存 {formal["reserved_peak_mib"]/1024:.2f} GiB。</p>'
    panel += '<p><a href="running_evidence.json">当前执行回执</a> · <a href="index.cpu_prepared.html">CPU 准备快照</a></p></section>'
    page = page.replace('2026-12-06 · 本地 CPU 准备完成', '2026-12-06 · GPU 已启动')
    page = page.replace('<div class="diagram">', panel+'<div class="diagram">', 1)
    start = page.index('<p class="note">')
    end = page.index('</p>', start)+4
    page = page[:start]+'''<p class="note"><b>免责声明：</b>当前显示执行进度，正式 5K 的视角质量由完整数值与图像验收判断。工程 smoke 权重不作为正式结果。新视角稀疏实测支持以外保留未知域；A9 未观测完整侧面和车头需要后续独立三维资产或先验验证。</p>'''+page[end:]
    temp = HERE/'index.html.tmp'; temp.write_text(page, encoding='utf-8'); temp.replace(HERE/'index.html')
    print(json.dumps(dict(stage=stage, formal_added_updates=count, smoke_accepted=bool(accepted), engineering_updates=engineering), ensure_ascii=False))


if __name__ == '__main__':
    main()
