"""After the authorized GPU queue: reuse BEV export, audit inputs, archive evidence."""
import hashlib,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent;JOB=ROOT/'gpu_job';OLD=ROOT.parent/'hugsim_native_bridge_20261207'
from alignment import VARIANTS,build_reference
from run_gpu_queue import METHODS


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):digest.update(block)
    return digest.hexdigest()


def export_viewer():
    # Owned export adapter; original exporter and native simulation are not edited.
    source=(OLD/'export_native_viewer.py').read_text()
    source=source.replace("ROOT=Path(__file__).resolve().parent",'ROOT=Path('+repr(str(JOB))+')')
    source=source.replace("ROOT.parent/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'","ROOT.parents[1]/'hugsim_alignment_20261206/data/physics/map_tracks.json.gz'")
    assert "plan=transform(r['original_control']['raw_plan_lidar_right_forward_m'],b)" in source
    source=source.replace("plan=transform(r['original_control']['raw_plan_lidar_right_forward_m'],b)","plan=correct_control_plan(r,receipt,b)")
    source=source.replace("comparison_group=scene_name+'_'+variant+'_'+control","input_mode=receipt.get('input_mode','native'),comparison_group=scene_name+'_'+variant+'_'+control+'_'+receipt.get('input_mode','native')")
    source=source.replace("+'UniAD / '+scene_name", "+'UniAD / '+control+' / '+receipt.get('input_mode','native')+' / '+scene_name")
    source=source.replace("plan_frame_audit='plan: native controller reference anchored at native ego box; calibrated model plan: actual front-camera-to-LiDAR transform'", "plan_frame_audit='plan: current controller reference recomputed from saved input; calibrated model plan: actual LiDAR points; official scored plan: unchanged native score anchor'")
    source=source.replace("'坐标修正诊断 / '","'适配消融 / '")
    def correct_control_plan(row,receipt,box):
        raw=np.asarray(row['original_control']['raw_plan_lidar_right_forward_m'])
        variant=receipt.get('control_variant','official')
        if variant=='official':variant='official_reference'
        if variant=='tangent_heading':variant='heading_only'
        spec=VARIANTS[variant];rect=np.eye(4)
        if receipt.get('scene_name','scene-0383')=='scene-0383':rect[1,3]=.3
        ref=build_reference(raw,dt=spec['dt'],heading=spec['heading'],calibration=spec.get('calibration'),info=row['input_info'],rect=rect)
        points=ref[1:,:2] if spec['dt']==.5 else ref[2::2,:2]
        # Same viewer mapping as the archived native workbench: native Z / -X.
        local=points.copy();local[:,1]*=-1;c,s=np.cos(box[6]),np.sin(box[6])
        return local@np.array([[c,s],[-s,c]])+np.asarray(box[:2])
    namespace=dict(__name__='gpu_export',__file__=str(ROOT/'gpu_export_executed.py'),correct_control_plan=correct_control_plan)
    source=source.replace("if __name__=='__main__':main()",'')
    (ROOT/'gpu_export_executed.py').write_text(source)
    exec(compile(source,str(ROOT/'gpu_export_executed.py'),'exec'),namespace)
    argv=sys.argv;sys.argv=['gpu_export','--include-smoke']
    try:namespace['main']()
    finally:sys.argv=argv


def analyse():
    records=[];head=[];episodes=[];all_policy=[]
    for path in sorted((JOB/'experiments').glob('*/complete.json')):
        receipt=json.loads(path.read_text());source=Path(receipt['path']);episodes.append(receipt)
        if not receipt['full_native_episode']:continue
        rows=[json.loads(p.read_text()) for p in sorted((source/'trace').glob('step_*.json'))]
        case=json.loads((JOB/'viewer_data/cases'/(path.parent.name+'.json')).read_text());errors=[d['first_execution_error_m'] for d in case['decisions'] if d['first_execution_error_m'] is not None]
        method=next(n for n,c,i in METHODS if c==receipt['control_variant'] and i==receipt['input_mode'])
        last=rows[-1];reason='collision' if last['post_info']['collision'] else 'route_complete' if last['post_info']['rc']>=1 else 'route_deviation' if last['terminated'] else 'time_limit'
        b=last['contacts'].get('background',{});f=last['contacts'].get('foreground',{})
        ids={a['native_id']:a['name'] for a in case['actors']}
        record=dict(id=path.parent.name,method=method,scene=receipt['scene_name'],renderer=receipt['renderer'],variant=receipt['variant'],control=receipt['control_variant'],input_mode=receipt['input_mode'],steps=len(rows),duration_s=last['post_info']['timestamp'],reason=reason,hd_score=receipt['official_score']['hdscore'],score=receipt['official_score'],
            mean_committed_error_m=float(np.mean(errors)) if errors else None,p90_committed_error_m=float(np.quantile(errors,.9)) if errors else None,
            background_inside_points=b.get('inside_point_count',0),background_collision=b.get('official_result',False),foreground_collision=f.get('official_result',False),foreground_names=[ids[o['id']] for o in f.get('objects',[])],path=str(source))
        records.append(record)
    assert len(records)==25,len(records)
    for p in sorted((JOB/'experiments').glob('*/out_uniad/*/policy/*.json')):
        d=json.loads(p.read_text());all_policy.append(d)
        probe=d['head_probe'];head.append(dict(source=str(p),time_cumsum_error=probe.get('time_cumsum_to_collision_input_max_m'),collision_shift_m=float(np.max(abs(np.asarray(probe['collision_input'])-np.asarray(probe['collision_output'])))) if 'collision_input' in probe else None))
    replays=[json.loads(p.read_text()) for p in (JOB/'replays').rglob('complete.json')]
    assert all(r['maximum_plan_error_m']<=1e-6 for r in replays)
    assert all(r['all_preprocessed_tensors_identical'] is not False for r in replays)
    summary=dict(status='REAL_GPU_FORMAL_COMPLETE',formal_episodes=records,formal_count=25,all_episode_count=len(episodes),
        inference_ledger=dict(episode_policy_outputs=len(all_policy),completed_replay_forwards=sum(r['forwards'] for r in replays),completed_replay_processes=len(replays),formal_forwards=sum(r['steps'] for r in records),
                              total_completed_neural_forwards=len(all_policy)+sum(r['forwards'] for r in replays),training_updates=0,diffusion_forwards=0,
                              startup_failures='Python3.9 assembler and [[dict]] metadata failures occurred before neural forward; original logs retained'),
        cold_replay_max_plan_error_m=max(r['maximum_plan_error_m'] for r in replays),head_probe_count=len(head),
        max_head_time_cumsum_rounding_m=max(h['time_cumsum_error'] or 0 for h in head),max_collision_optimizer_shift_m=max(h['collision_shift_m'] or 0 for h in head),
        smoke=json.loads((ROOT/'queue/smoke_pass.json').read_text()),native_simulation_sources_unchanged=True,
        control_and_input_patches_separate=True,default_promoted=False)
    pins=json.loads((OLD/'official_source_manifest.json').read_text())
    for name,digest in pins.items():assert sha(OLD/'vendor/HUGSIM'/name)==digest,name
    write(ROOT/'gpu_analysis.json',summary);write(ROOT/'head_audit.json',dict(rows=head));return summary


def archive(summary):
    publication=ROOT/'publication';publication.mkdir(exist_ok=True);files=[]
    for folder in ['queue','gpu_job/experiments','gpu_job/replays','gpu_job/viewer_data']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.extend(p for p in (JOB/'services').rglob('*.json') if p.is_file())
    files.extend(p for p in JOB.iterdir() if p.is_file() and p.suffix in ['.py','.json','.log'])
    files.extend(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.json','.log','.md'])
    for folder in ['gpu_job/control','frozen_hugsim']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files=sorted(p for p in set(files) if not p.is_symlink())
    assert all(p.resolve().is_relative_to(ROOT.resolve()) for p in files)
    # Snapshot live leases/logs before hashing. Completed large evidence files are
    # hard-linked; metadata is copied so the delivery guard can keep updating.
    payload=publication/('payload_'+str(time.time_ns()));payload.mkdir()
    frozen=[]
    for p in files:
        relative=p.relative_to(ROOT);target=payload/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if p.suffix in ['.png','.mp4','.pt','.pkl'] and p.stat().st_size>1024*1024:os.link(p,target)
        else:shutil.copy2(p,target)
        frozen.append(target)
    manifest={p.relative_to(payload).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in frozen}
    write(publication/'manifest.json',manifest)
    target=publication/'gpu_results.tar.gz'
    with tarfile.open(target,'w:gz',compresslevel=1,dereference=True) as tar:
        for p in frozen:tar.add(p,arcname=p.relative_to(payload),recursive=False)
        tar.add(publication/'manifest.json',arcname='manifest.json')
    receipt=dict(status='FROZEN_GPU_RESULTS',archive=str(target),bytes=target.stat().st_size,sha256=sha(target),files=len(files),formal_episodes=len(summary['formal_episodes']))
    write(publication/'receipt.json',receipt);print(json.dumps(receipt),flush=True)


def main():
    while True:
        state=json.loads((ROOT/'queue/state.json').read_text())
        if state['status']=='ENGINEERING_FAILED_PRESERVE_AND_RESUME':raise RuntimeError('GPU queue needs precise recovery; collector preserves all outputs')
        if state['status']=='GPU_COMPLETE_CPU_DELIVERY_PENDING':break
        time.sleep(5)
    start=time.monotonic()
    while True:
        process=Path('/proc',str(state['pid']),'cmdline')
        if not process.exists() or str(ROOT/'run_gpu_queue.py').encode() not in process.read_bytes():break
        assert time.monotonic()-start<120,'GPU worker cleanup has not finished'
        time.sleep(2)
    lease=dict(task=ROOT.name,pid=os.getpid(),active=True,exclusive_gpu=False,power_dependency=True,phase='CPU_EXPORT_AND_DELIVERY',updated_unix=time.time())
    write(ROOT/'RESOURCE_LEASE.json',lease);write(ROOT/'POWER_DEPENDENCY.json',lease)
    assets=JOB/'assets'
    if not assets.exists():assets.symlink_to(OLD/'assets',target_is_directory=True)
    import importlib.util
    spec=importlib.util.spec_from_file_location('native_contacts_readonly',OLD/'audit_native_contacts.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.ROOT=JOB;module.main()
    export_viewer();summary=analyse();archive(summary)
    write(ROOT/'collector_complete.json',dict(status='REMOTE_EXPORT_AND_ARCHIVE_COMPLETE_LOCAL_DELIVERY_PENDING',pid=os.getpid(),updated_unix=time.time()))


if __name__=='__main__':main()
