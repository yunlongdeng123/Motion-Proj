"""Prepared only. Run after GPU startup: real smoke -> cold restore -> matched episodes."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent;JOB=ROOT/'gpu_job';OLD=ROOT.parent/'hugsim_native_bridge_20261207'
METHODS=[('native_fullsolve','official_reference','native'),('aligned_plant','heading_time_plant','native'),
         ('aligned_gyro','heading_time_plant','gyro'),('aligned_gyro_lidar','heading_time_plant','gyro_lidar_pose'),
         ('control_origin_compensated','control_origin_compensated','gyro_lidar_pose')]
CASES=[('public_easy',[]),('hugsim_retain',['--scene065','native']),('hugsim_delete',['--scene065','delete_a9']),
       ('s1_retain',['--scene065','native','--renderer','s1']),('s1_delete',['--scene065','delete_a9','--renderer','s1'])]


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def execute(command,label,extra=None):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',**(extra or {}))
    with (ROOT/'queue'/('events.jsonl')).open('a',encoding='utf-8') as events:
        events.write(json.dumps(dict(event='start',label=label,command=command,unix=time.time()))+'\n')
    with (ROOT/'queue'/(label+'.log')).open('a',encoding='utf-8') as log:
        answer=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    assert answer.returncode==0,(label,answer.returncode)


def episode(tag,control,input_mode,case_args=(),steps=None):
    command=[str(JOB/'env/bin/python'),'-Bu',str(JOB/'run_native_episode.py'),'--tag',tag,
             '--aligned-control',control,'--input-mode',input_mode]+list(case_args)
    if steps:command+=['--step-cap',str(steps)]
    execute(command,tag)
    return json.loads((JOB/'latest_native_episode.json').read_text())


def replay(source,label,input_mode='native',rect_y=.3,tap_off=False):
    command=[str(JOB/'env/bin/python'),'-Bu',str(JOB/'replay_native_client.py'),str(source)]
    if tap_off:command+=['--disable-tap']
    execute(command,label,dict(HUGSIM_INPUT_MODE=input_mode,HUGSIM_INPUT_RECT_Y=str(rect_y)))


def main():
    assert os.name=='posix' and str(ROOT).startswith('/root/autodl-tmp/_wsjob/')
    queue=ROOT/'queue';queue.mkdir(exist_ok=True)
    assert not (queue/'state.json').exists(),'Prior queue exists: inspect it and resume explicitly; never restart blindly.'
    execute([sys.executable,str(ROOT/'prepare_gpu_job.py')],'assemble')
    initial=dict(status='GPU_SMOKE',pid=os.getpid(),started_unix=time.time(),device=subprocess.check_output(['nvidia-smi','-L'],text=True).strip())
    write(queue/'state.json',initial)
    lease=dict(task=ROOT.name,pid=os.getpid(),owner_pid=os.getpid(),active=True,exclusive_gpu=True,power_dependency=True,status='ACTIVE',gpu_required=True,cpu_delivery_pending=True,updated_unix=time.time())
    write(ROOT/'RESOURCE_LEASE.json',lease);write(ROOT/'POWER_DEPENDENCY.json',lease)
    service=None
    try:
        # Do not accept a new input adapter until the original capture remains reproducible.
        native=next(OLD.glob('experiments/formal_easy_*/out_uniad/scene-0383_easy_00'))
        replay(native,'smoke_original_native_replay')
        original=episode('smoke_original_hooks','official','native',steps=8)
        replay(Path(original['path']),'smoke_original_hooks_cold')
        replay(Path(original['path']),'smoke_original_hooks_tap_off',tap_off=True)
        smoke=[]
        for name,controller,inputs in METHODS:
            row=episode('smoke_'+name,controller,inputs,steps=8);smoke.append(row)
            replay(Path(row['path']),'restore_'+name,inputs)
        # Restore the existing S1 renderer and test the next-stage entry in real GPU smoke.
        from importlib.util import spec_from_file_location,module_from_spec
        spec=spec_from_file_location('resource_checks',JOB/'run_native_episode.py');module=module_from_spec(spec);spec.loader.exec_module(module)
        assert module.resources()[1]>40*(1<<30),'Shared host memory is occupied; preserve other jobs.'
        with (queue/'s1_service.log').open('a') as log:
            service=subprocess.Popen([str(ROOT.parent/'hugsim_alignment_20261206/env/bin/python'),'-Bu',str(JOB/'s1_bridge_service.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(queue/'s1_service.json',dict(pid=service.pid,script=str(JOB/'s1_bridge_service.py')))
        started=time.monotonic()
        while not (JOB/'s1_service_ready.json').exists():
            assert service.poll() is None and time.monotonic()-started<600,'S1 service startup failed'
            time.sleep(3)
        row=episode('smoke_s1_next_stage','heading_time_plant','gyro_lidar_pose',['--scene065','native','--renderer','s1'],8)
        smoke.append(row);replay(Path(row['path']),'restore_s1_next_stage','gyro_lidar_pose',0.)
        while time.time()-initial['started_unix']<600:
            replay(Path(original['path']),'smoke_repeat_'+str(time.time_ns()))
        receipt=dict(status='PASS',actual_wall_seconds=time.time()-initial['started_unix'],real_gpu=True,episodes=smoke,
            checkpoint_env_restore=True,full_neural_history_cold_restore=True,next_stage_s1_entry=True,neural_training=False,
            checkpoint_save_evaluation_and_restore='native per-episode trace, state_before checkpoints, scores and next RGB SHA; fresh model process historical replay')
        write(queue/'smoke_pass.json',receipt)
        formal=[]
        write(queue/'state.json',dict(status='GPU_FORMAL',pid=os.getpid(),methods=METHODS,case_count=len(CASES)))
        for name,controller,inputs in METHODS:
            for case,args in CASES:
                row=episode('formal_'+name+'_'+case,controller,inputs,args);formal.append(row)
                write(queue/'formal_summary.json',dict(status='RUNNING',episodes=formal,expected_episodes=25))
        write(queue/'formal_summary.json',dict(status='GPU_COMPLETE',episodes=formal,expected_episodes=25))
        write(queue/'state.json',dict(status='GPU_COMPLETE_CPU_DELIVERY_PENDING',episodes=len(formal),pid=os.getpid()))
    except BaseException as error:
        write(queue/'state.json',dict(status='ENGINEERING_FAILED_PRESERVE_AND_RESUME',error=repr(error),pid=os.getpid()));raise
    finally:
        if service is not None and service.poll() is None:
            try:
                from multiprocessing.connection import Client
                connection=Client(str(JOB/'s1_bridge.sock'),family='AF_UNIX',authkey=b'local-s1-native-renderer')
                connection.send('shutdown');assert connection.recv()['status']=='STOPPED';connection.close();service.wait(timeout=60)
            except BaseException:
                cmdline=Path('/proc',str(service.pid),'cmdline').read_bytes()
                assert str(JOB/'s1_bridge_service.py').encode() in cmdline
                os.killpg(service.pid,signal.SIGTERM);service.wait(timeout=30)
        lease=dict(task=ROOT.name,pid=os.getpid(),owner_pid=os.getpid(),active=True,exclusive_gpu=False,power_dependency=True,status='GPU_RELEASED_CPU_PENDING',gpu_required=False,cpu_delivery_pending=True,updated_unix=time.time())
        write(ROOT/'RESOURCE_LEASE.json',lease);write(ROOT/'POWER_DEPENDENCY.json',lease)


if __name__=='__main__':main()
