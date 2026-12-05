"""Persistent authorized queue: smoke gates ->2–5 formal evaluation -> geometry.

All launches use immutable source snapshots. Scientific gate failures retain
evidence and block dependent fitting. This controller never powers off the host.
"""
import fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
from align_common import ROOT,OLD,CODE,write,sha,power_policy
from launch_job import launch

PY=ROOT/'env/bin/python';HPY=OLD/'hugsim_env/bin/python'

class Queue:
    def __init__(self):
        self.folder=ROOT/'queue';self.folder.mkdir(exist_ok=True);self.lock=(self.folder/'controller.lock').open('a');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=self.folder/'state.json';self.state=json.loads(p.read_text()) if p.exists() else dict(schema='hugsim.authorized_night_queue.v1',stages={},created_unix=time.time())
        plan=['geometry_road_smoke','cpu_fixtures','factual_physics_199','ground_restore','geometry_road_replay','geometry_road_restore','geometry_actors_smoke','geometry_actors_replay','geometry_actors_restore','geometry_joint_smoke','geometry_joint_replay','geometry_joint_restore','geometry_eval_wiring_baseline','geometry_eval_wiring_smoke','geometry_probes_wiring','hugsim_scene_smoke','hugsim_scene_replay_r2','hugsim_scene_restore','exposure_packets','adapter_exposure_smoke','score_cuda','hugsim_render_policy_smoke_history_r2','freeze_inputs','all_smoke_gate','hugsim_ground_formal','hugsim_scene_formal','same_scene_formal_72','items2_to5','geometry_baseline_full','geometry_road_1k','geometry_road_midgate','road_mid_acceptance','geometry_road_2k','geometry_road_finalgate','road_final_acceptance','geometry_actors_formal','geometry_actors_gate','actors_acceptance','geometry_joint_formal','geometry_joint_gate','joint_acceptance','geometry_final_export_probes','edit_acceptance']
        self.state['stages']={k:self.state['stages'].get(k,dict(status='PENDING',message='等待前序接线、smoke或阶段验收')) for k in plan};self.state['formal_budgets']=dict(hugsim_ground_iterations=30000,hugsim_scene_iterations=30000,matched_episodes=48,original_S1_ablation_episodes=24,geometry_road=2000,geometry_actors=2000,geometry_joint=1000,diffusion_calls=0)
        self.state.pop('error',None);self.state.pop('traceback',None);self.state.update(status='RUNNING',pid=os.getpid(),power_policy='KEEP_ON',source_snapshot=str(CODE),source_sha256={p.name:sha(p) for p in CODE.glob('*.py')});self.last_publish=0;self.save()
    def save(self):
        self.state.update(updated_unix=time.time(),power_policy=power_policy());write(self.folder/'state.json',self.state);write(ROOT/'RESOURCE_LEASE.json',dict(task='HUGSIM items2–5 then original S1 geometry repair',active=self.state['status']=='RUNNING' or self.state.get('phase')=='CPU_CLOSURE',pid=os.getpid(),status=self.state['status'],power_policy=power_policy(),updated_unix=time.time(),queue_state=str(self.folder/'state.json')))
    def publication(self,force=False):
        if not force and time.time()-self.last_publish<90:return
        self.last_publish=time.time()
        try:
            from make_report import publish
            publish(self.state['status'].startswith('COMPLETE') and self.state.get('phase')!='CPU_CLOSURE')
        except Exception as e:write(self.folder/'publication_error.json',dict(error=repr(e),traceback=traceback.format_exc(),time=time.time()))
    def beat(self):self.save();self.publication();time.sleep(10)
    def mark(self,key,status,message=''):
        self.state['stages'].setdefault(key,{}).update(status=status,message=message,updated_unix=time.time());self.save()
    def external(self,key,success,pid):
        p=ROOT/success;self.mark(key,'RUNNING','已启动的真实 GPU smoke')
        while not p.exists():
            try:os.kill(pid,0)
            except ProcessLookupError:raise RuntimeError(f'{key}: external process {pid} ended without {p}')
            stat=Path(f'/proc/{pid}/stat')
            if stat.exists() and stat.read_text().split(') ')[1][0]=='Z':raise RuntimeError(f'{key}: external process ended without completion')
            self.beat()
        self.mark(key,'PASSED',success);return json.loads(p.read_text())
    def run(self,key,script,args,success,python=PY,env=None):
        path=ROOT/success
        if path.exists():self.mark(key,'COMPLETE',success);return json.loads(path.read_text())
        name='queue_'+key;launch_folder=ROOT/'executed'/name;old_env={k:os.environ.get(k) for k in (env or {})}
        try:
            os.environ.update(env or {})
            if launch_folder.exists():
                info=json.loads((launch_folder/'launch.json').read_text());pid=info['pid'];self.mark(key,'RUNNING','恢复监视既有子进程，未重复启动')
            else:
                self.mark(key,'RUNNING',' '.join([script,*map(str,args)]));pid=launch(name,python,script,args);self.state['stages'][key]['pid']=pid;self.save()
        finally:
            for k,v in old_env.items():
                if v is None:os.environ.pop(k,None)
                else:os.environ[k]=v
        rc=None
        while True:
            try:
                done,status=os.waitpid(pid,os.WNOHANG)
                if done:rc=os.waitstatus_to_exitcode(status)
            except ChildProcessError:
                try:
                    stat=Path(f'/proc/{pid}/stat').read_text();alive=stat.split(') ')[1][0]!='Z'
                except FileNotFoundError:alive=False
                if not alive:rc=0 if path.exists() else -999
            if rc is not None:break
            self.beat()
        write(launch_folder/'result.json',dict(returncode=rc,finished_unix=time.time(),power_policy='KEEP_ON'))
        if rc or not path.exists():self.mark(key,'ENGINEERING_FAILED',str(launch_folder/'console.log'));raise RuntimeError(f'{key} rc={rc}, see {launch_folder}/console.log')
        value=json.loads(path.read_text());self.mark(key,'COMPLETE',success);self.publication(force=True);return value
    def gate(self,key,value):
        ok=value.get('status')=='PASSED';status='EVIDENCE_GAP' if value.get('status')=='INSUFFICIENT_EVIDENCE' else ('PASSED' if ok else 'SCIENTIFIC_GATE_FAILED');self.mark(key,status,json.dumps(dict(checks=value.get('checks',{}),unmeasured=value.get('unmeasured_requirements',[])),ensure_ascii=False));return ok

def main():
    q=Queue()
    try:
        # Existing jobs were launched only after the independent fixed-C108 GPU
        # generation queue had naturally finished. Never restart those queues.
        q.external('geometry_road_smoke','geometry/smoke_road_r2/complete.json',29993)
        q.run('cpu_fixtures','test_cpu.py',[],'evidence/cpu_acceptance.json')
        physical=json.loads((ROOT/'evidence/factual_physics_199.json').read_text());assert physical['status']=='PASSED';q.mark('factual_physics_199','PASSED','199/199: static0, dynamic0 factual contacts')
        q.run('ground_restore','check_restore.py',['--original','hugsim/smoke_ground_boundary_r3','--replay','hugsim/replay_ground_boundary_r3','--kind','hugsim','--output','evidence/hugsim_ground_restore.json'],'evidence/hugsim_ground_restore.json')
        q.run('actor_independent_lidar','prepare_actor_validation.py',[],'data/geometry/actor_validation_receipt.json')
        q.run('geometry_road_replay','geometry_train.py',['--stage','road','--phase','replay','--output','geometry/replay_road_r2','--resume',str(ROOT/'geometry/smoke_road_r2/boundary.pt')],'geometry/replay_road_r2/next_step.json')
        q.run('geometry_road_restore','check_restore.py',['--original','geometry/smoke_road_r2','--replay','geometry/replay_road_r2','--kind','geometry','--output','evidence/geometry_road_restore.json'],'evidence/geometry_road_restore.json')
        for stage,parent,seconds in [('actors','road_r2',120),('joint','actors_r1',120)]:
            out=f'geometry/smoke_{stage}_r1';q.run(f'geometry_{stage}_smoke','geometry_train.py',['--stage',stage,'--phase','smoke','--output',out,'--parent',str(ROOT/f'geometry/smoke_{parent}/complete.pt'),'--steps','130','--seconds',str(seconds)],out+'/complete.json')
            replay=f'geometry/replay_{stage}_r1';q.run(f'geometry_{stage}_replay','geometry_train.py',['--stage',stage,'--phase','replay','--output',replay,'--resume',str(ROOT/out/'boundary.pt')],replay+'/next_step.json')
            q.run(f'geometry_{stage}_restore','check_restore.py',['--original',out,'--replay',replay,'--kind','geometry','--output',f'evidence/geometry_{stage}_restore.json'],f'evidence/geometry_{stage}_restore.json')
        q.run('geometry_eval_wiring_baseline','geometry_evaluate.py',['--quick','--output','geometry/evaluation_baseline_quick'],'geometry/evaluation_baseline_quick/metrics.json')
        q.run('geometry_eval_wiring_smoke','geometry_evaluate.py',['--quick','--checkpoint',str(ROOT/'geometry/smoke_joint_r1/complete.pt'),'--output','geometry/evaluation_smoke_quick'],'geometry/evaluation_smoke_quick/metrics.json')
        q.run('geometry_probes_wiring','geometry_probes.py',['--quick','--checkpoint',str(ROOT/'geometry/smoke_joint_r1/complete.pt'),'--output','geometry/probes_smoke'],'geometry/probes_smoke/complete.json')
        q.external('hugsim_scene_smoke','hugsim/smoke_scene_r1/complete.json',30666)
        q.run('hugsim_scene_replay_r2','train_hugsim.py',['--stage','scene','--phase','replay','--output','hugsim/replay_scene_r2','--ground',str(ROOT/'hugsim/smoke_ground_final_r2/inference.pth'),'--resume',str(ROOT/'hugsim/smoke_scene_r1/boundary.pt')],'hugsim/replay_scene_r2/next_step.json',HPY)
        q.run('hugsim_scene_restore','check_restore.py',['--original','hugsim/smoke_scene_r1','--replay','hugsim/replay_scene_r2','--kind','hugsim','--output','evidence/hugsim_scene_restore.json'],'evidence/hugsim_scene_restore.json')
        # Preserve old packets and bind actual camera exposure times in new ones.
        packet=ROOT/'data/packets/090.npz'
        import numpy as np
        with np.load(packet) as f:info=json.loads(str(f['info']))
        if not info.get('camera_exposures'):
            prior=ROOT/'data/packets_before_exposure_r2';assert not prior.exists();(ROOT/'data/packets').rename(prior)
        q.run('exposure_packets','prepare_packets.py',[],'data/packets/receipt.json')
        q.run('exposure_geometry','audit_calibration.py',[],'evidence/calibration_exposure_acceptance.json')
        q.run('adapter_exposure_smoke','gpu_adapter_smoke.py',[],'smoke/adapters_exposure_r3/complete.json',env={'ALIGN_ADAPTER_SMOKE_OUT':'smoke/adapters_exposure_r3'})
        q.run('score_cuda','audit_score.py',[],'evidence/score_cuda_acceptance.json',HPY)
        q.run('hugsim_render_policy_smoke_history_r2','run_matrix.py',['--backends','hugsim','--smoke','--output','smoke/hugsim_matrix_history_r2'],'smoke/hugsim_matrix_history_r2/complete.json',env={'ALIGN_HUGSIM_MODEL':str(ROOT/'hugsim/smoke_scene_r1')})
        support=q.external('geometry_support_v2','geometry/evaluation_smoke_support_v2/metrics.json',42052);assert support['support_recipe_version']==2
        recomposition=q.external('geometry_recomposition','geometry/probes_smoke_recomposition_r2/complete.json',42602);assert recomposition['status']=='PASSED'
        q.run('freeze_inputs','freeze_inputs.py',[],'data/frozen_inputs.json')
        q.mark('all_smoke_gate','PASSED','真实 GPU、完整恢复、下一阶段入口与评分已通过；正式模型不继承 smoke')
        from gpu_adapter_smoke import wait_gpu
        if not (ROOT/'executed/queue_hugsim_ground_formal/launch.json').exists():
            q.mark('formal_gpu_queue','WAITING','等待既有 GPU 计算自然结束');wait_gpu();q.mark('formal_gpu_queue','PASSED','GPU 已让出，可进入正式阶段')
        else:q.mark('formal_gpu_queue','PASSED','接管已有正式子进程与检查点；预算沿用')
        q.run('hugsim_ground_formal','train_hugsim.py',['--stage','ground','--phase','formal','--output','hugsim/formal_ground'],'hugsim/formal_ground/complete.json',HPY)
        q.run('hugsim_scene_formal','train_hugsim.py',['--stage','scene','--phase','formal','--output','hugsim/formal_scene','--ground',str(ROOT/'hugsim/formal_ground/inference.pth')],'hugsim/formal_scene/complete.json',HPY)
        q.run('same_scene_formal_72','run_matrix.py',['--output','closed_loop/formal_r1'],'closed_loop/formal_r1/complete.json')
        q.mark('items2_to5','COMPLETE','三模型适配、物理/交通查询与72回合同场景评测完成')
        q.external('full_edit_validation_smoke','geometry/probes_smoke_full_edits_r4/complete.json',46799)
        # Fresh original S1: 1K gate + exact continuation to 2K, never a smoke parent.
        q.run('geometry_baseline_full','geometry_evaluate.py',['--output','geometry/evaluation_baseline_full'],'geometry/evaluation_baseline_full/metrics.json')
        q.run('geometry_road_1k','geometry_train.py',['--stage','road','--phase','formal','--output','geometry/formal_road_1k','--steps','1000'],'geometry/formal_road_1k/complete.json')
        mid=q.run('geometry_road_midgate','geometry_evaluate.py',['--checkpoint',str(ROOT/'geometry/formal_road_1k/complete.pt'),'--baseline',str(ROOT/'geometry/evaluation_baseline_full/metrics.json'),'--gate','progress','--output','geometry/evaluation_road_mid'],'geometry/evaluation_road_mid/metrics.json');last=ROOT/'geometry/formal_road_1k/complete.pt'
        if q.gate('road_mid_acceptance',mid):
            q.run('geometry_road_2k','geometry_train.py',['--stage','road','--phase','formal','--output','geometry/formal_road','--resume',str(last),'--steps','2000'],'geometry/formal_road/complete.json');last=ROOT/'geometry/formal_road/complete.pt'
            road=q.run('geometry_road_finalgate','geometry_evaluate.py',['--checkpoint',str(last),'--baseline',str(ROOT/'geometry/evaluation_baseline_full/metrics.json'),'--gate','road','--output','geometry/evaluation_road_final'],'geometry/evaluation_road_final/metrics.json')
            if q.gate('road_final_acceptance',road):
                q.run('geometry_actors_formal','geometry_train.py',['--stage','actors','--phase','formal','--output','geometry/formal_actors','--parent',str(last),'--steps','2000'],'geometry/formal_actors/complete.json');last=ROOT/'geometry/formal_actors/complete.pt'
                actors=q.run('geometry_actors_gate','geometry_evaluate.py',['--checkpoint',str(last),'--baseline',str(ROOT/'geometry/evaluation_baseline_full/metrics.json'),'--gate','actors','--output','geometry/evaluation_actors_final'],'geometry/evaluation_actors_final/metrics.json')
                if q.gate('actors_acceptance',actors):
                    q.run('geometry_joint_formal','geometry_train.py',['--stage','joint','--phase','formal','--output','geometry/formal_joint','--parent',str(last),'--steps','1000'],'geometry/formal_joint/complete.json');last=ROOT/'geometry/formal_joint/complete.pt'
                    joint=q.run('geometry_joint_gate','geometry_evaluate.py',['--checkpoint',str(last),'--baseline',str(ROOT/'geometry/evaluation_baseline_full/metrics.json'),'--gate','joint','--output','geometry/evaluation_joint_final'],'geometry/evaluation_joint_final/metrics.json');q.gate('joint_acceptance',joint)
                else:q.mark('geometry_joint_formal','BLOCKED','车辆阶段科学门限未通过')
            else:
                q.mark('geometry_actors_formal','BLOCKED','道路2K科学门限未通过');q.mark('geometry_joint_formal','BLOCKED','依赖道路2K验收')
        else:
            for name in ['geometry_road_2k','geometry_actors_formal','geometry_joint_formal']:q.mark(name,'BLOCKED','道路1K中期进展/保真门限未通过')
        probes=q.run('geometry_final_export_probes','geometry_probes.py',['--checkpoint',str(last),'--output','geometry/probes_formal'],'geometry/probes_formal/complete.json');q.gate('edit_acceptance',probes)
        for key,value in q.state['stages'].items():
            if value['status']=='PENDING':value.update(status='BLOCKED',message='前序科学门限未通过，未执行依赖入口')
        outcome='COMPLETE_WITH_EVIDENCE_GAPS' if any(v['status']=='EVIDENCE_GAP' for v in q.state['stages'].values()) else ('COMPLETE_WITH_SCIENTIFIC_FAILURES' if any(v['status'] in ['SCIENTIFIC_GATE_FAILED','BLOCKED'] for v in q.state['stages'].values()) else 'COMPLETE');q.state.update(status=outcome,phase='CPU_CLOSURE',final_geometry_checkpoint=str(last),completed_unix=time.time());q.save()
        q.run('artifact_closure','finalize_artifacts.py',[],'queue/restore_assets.json')
        q.run('git_publish','publish_git.py',['--final'],'queue/git_final_verified.json')
        q.state['phase']='REMOTE_COMPLETE';q.save();q.publication(force=True)
    except Exception as e:
        q.state.update(status='ENGINEERING_FAILED',error=repr(e),traceback=traceback.format_exc());q.save();q.publication(force=True);raise
if __name__=='__main__':main()
