"""Publish paired frozen-plan analysis and a local, camera-independent BEV inspector."""
import ast,collections,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
from alignment import ROOT,VARIANTS,build_reference,native_step
from run_gpu_queue import METHODS,CASES

WORKSPACE=ROOT.parents[1];OUT=WORKSPACE/'deliverables/research/hugsim_control_alignment_20261207'
NATIVE=ROOT.parent/'hugsim_native_bridge_20261207'
LABELS={'official_reference':'原参考／0.5 秒预测','heading_only':'仅修正朝向','heading_time':'朝向＋0.25 秒采样',
        'heading_time_plant':'朝向＋采样＋环境动力学','physical_lidar_diagnostic':'直接跟踪 LiDAR 点（诊断）','control_origin_compensated':'补偿控制参考点偏移'}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    read=lambda path:json.loads(path.read_text(encoding='utf-8'))
    samples=read(ROOT/'samples.json');grid=[json.loads(x) for x in (ROOT/'frozen_grid.jsonl').read_text(encoding='utf-8').splitlines()]
    summary=read(ROOT/'frozen_grid_summary.json');audit=read(ROOT/'saved_audit.json');by_id=collections.defaultdict(dict)
    assert len(grid)==len(samples)*len(VARIANTS)==1194
    for row in grid:by_id[row['id']][row['variant']]=row
    cases={};audit_rows={e['id']:{r['step']:r for r in e['rows']} for e in audit['episodes']}
    provenance={p['id']:p for p in read(NATIVE/'viewer_data/provenance.json')}
    for s in samples:
        if s['case'] not in cases:
            old=read(NATIVE/'viewer_data/cases'/(s['case']+'.json'))
            cases[s['case']]=dict(id=s['case'],title=old['title'],scene=s['scene'],renderer=s['renderer'],formal=s['formal'],samples=[])
        source=NATIVE/'extracted/b48c882331f69c52'/Path(provenance[s['case']]['source']).relative_to('/root/autodl-tmp/_wsjob/hugsim_native_bridge_20261207')
        raw=read(source/'trace'/f"step_{s['step']:04}.json");initial=[0.,0.,0.,s['info']['ego_velo'],s['info']['ego_steer']]
        variants={}
        for key,spec in VARIANTS.items():
            ref=build_reference(s['plan'],dt=spec['dt'],heading=spec['heading'],calibration=spec.get('calibration'),info=s['info'],rect=s['rect'])
            variants[key]=dict(by_id[s['id']][key],reference=ref.tolist())
        cases[s['case']]['samples'].append(dict(id=s['id'],step=s['step'],time=s['info']['timestamp'],initial=initial,raw_plan=s['plan'],
            recorded_action=raw['action'],recorded_0p25=native_step(initial,[raw['action']['acc'],raw['action']['steer_rate']]).tolist(),
            audit=audit_rows[s['case']][s['step']],variants=variants))
    data=dict(cases=list(cases.values()),labels=LABELS,summary=summary)
    (OUT/'data.js').write_text('window.ALIGNMENT_DATA='+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n',encoding='utf-8')
    rows=[]
    for key,v in summary['variants'].items():
        rows.append(f"<tr><td>{LABELS[key]}</td><td>{v['tracking_mean_m']:.3f}</td><td>{v['tracking_p90_m']:.3f}</td><td>{v['plant_mean_m']:.3f}</td></tr>")
    original=summary['variants']['official_reference'];aligned=summary['variants']['heading_time_plant']
    findings=dict(status='CPU_COMPLETE_GPU_PENDING',source_episodes=17,source_states=199,paired_frozen_plan_solves=1194,
        original_reference_mean_tracking_m=original['tracking_mean_m'],aligned_mean_tracking_m=aligned['tracking_mean_m'],
        paired_mean_reduction_fraction=1-aligned['tracking_mean_m']/original['tracking_mean_m'],
        planned_gyro_fix='CAN[12] = -v*tan(wheel_angle)/2.7, remaining CAN fields unchanged',
        calibrated_lidar_pose='xyz(row) @ (P_native_to_lidar_world @ T_native_from_lidar.R).T + P @ T.t',
        controller_reference='UniAD future pseudo boxes originate at each future LiDAR; convert to native control origin using rotated mounting offset; future yaw estimated from plan tangents',
        native_timing='environment and native policy calls 0.25s; six neural plan points correspond to 0.5s labels',
        head_readout='unchanged: adapter parameters present in checkpoint; raw regression/time cumsum/post-optimizer hooks ready',
        projects={'2':'CPU adapters, references, dynamics and input fields audited; real GPU ablations pending',
                  '3':'reuse native contact points and original shared semantic geometry, unchanged',
                  '4':'reuse native traffic, unchanged; original custom IDM evidence stays separate',
                  '5':'native historical baseline preserved; identical five cases across five GPU methods queued locally'},
        new_neural_forwards=0,new_rendering_calls=0,new_training_updates=0,ssh_commands=0,power_commands=0,
        default_promoted=False,environment=dict(python=sys.version.split()[0],numpy=np.__version__))
    for name,obj in [('analysis_summary.json',findings),('frozen_grid_summary.json',summary),('saved_audit_summary.json',audit['summary'])]:
        (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');shutil.copy2(ROOT/name,OUT/name)
    contract=dict(status='CPU_PREPARED_NOT_LAUNCHED',required_remote_root='/root/autodl-tmp/_wsjob/'+ROOT.name,
        remote_entry='env from native bridge: python -Bu run_gpu_queue.py',formal_episodes=25,
        methods=[dict(name=n,control=c,input_mode=i) for n,c,i in METHODS],cases=[dict(name=n,arguments=a) for n,a in CASES],
        immutable_weight_sha256=read(ROOT/'checkpoint_audit.json')['checkpoint_sha256'],native_commit='62c690d39fd90020e68a196bd8bcc1c4d4191f2e',
        smoke=dict(minimum_real_gpu_wall_seconds=600,original_input_replay=True,tap_on_off=True,environment_checkpoint_next_RGB=True,
                   full_policy_history_cold_restore=True,head_pre_post_capture=True,score_evaluation=True,s1_next_stage_entry=True),
        fixed_physics='native traffic, native dt, ego dimensions, collision and scorer; same scene065 shared geometry across HUGSIM/S1 renderers',
        solver_budget='native author replay keeps 50ms; five new method comparisons all use max100 iterations and no wall-clock cutoff',
        cpu_only_diagnostic='direct physical LiDAR target is excluded from formal GPU queue; reference point changes are separately labeled',
        completion='GPU completion requires subsequent CPU metrics, plots, SHA transfer and Git publication; no automatic power action in this queue')
    for name,obj in [('gpu_contract.json',contract)]:
        (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');shutil.copy2(ROOT/name,OUT/name)
    template=(ROOT/'report_template.html').read_text(encoding='utf-8')
    (OUT/'index.html').write_text(template.replace('@@TABLE@@',''.join(rows)),encoding='utf-8')
    shutil.copy2(ROOT/'viewer.js',OUT/'viewer.js')
    for name in ['source_manifest.json','checkpoint_audit.json','cpu_checks.json','input_checks.json','gpu_job_manifest.json']:
        shutil.copy2(ROOT/name,OUT/name)
    for path in ROOT.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('dark_background');keys=['official_reference','heading_only','heading_time','heading_time_plant','physical_lidar_diagnostic','control_origin_compensated']
    names=['Original ref.','Heading','Heading + dt','Native plant','Direct LiDAR point','Control origin']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8));fig.patch.set_facecolor('#111827')
    for ax in axes:ax.set_facecolor('#111827')
    colors=['#64748b','#64748b','#64748b','#4ade80','#fbbf24','#60a5fa']
    axes[0].barh(names,[summary['variants'][k]['tracking_mean_m'] for k in keys],color=colors)
    axes[0].invert_yaxis();axes[0].set_xlabel('Mean tracking error at 0.5 s (m)');axes[0].set_title('Same 199 frozen plans')
    axes[1].barh(names,[summary['variants'][k]['plant_mean_m'] for k in keys],color=colors)
    axes[1].invert_yaxis();axes[1].set_xlabel('Prediction vs. native execution at 0.5 s (m)');axes[1].set_title('Integrator consistency')
    fig.tight_layout();fig.savefig(OUT/'controller_audit.svg',bbox_inches='tight');fig.savefig(OUT/'controller_audit.png',dpi=160,bbox_inches='tight');plt.close(fig)
    print(json.dumps(dict(status='REPORT_BUILT',out=str(OUT),cases=len(cases),states=len(samples),solves=len(grid),findings=findings),ensure_ascii=False))


if __name__=='__main__':main()
