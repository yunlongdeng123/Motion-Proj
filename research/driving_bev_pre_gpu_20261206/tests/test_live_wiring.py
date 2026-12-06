"""Exercise the real GPU entry's packet/state/control wiring with explicit CPU doubles."""
import copy
import json
import shutil
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driving_lab.common import RAW, STAGE, VENDOR, legacy, read, write


class Pipe:
    def __init__(self, process, output=False):
        self.process, self.output = process, output
    def write(self, text):
        return self.process.receive(json.loads(text))
    def flush(self): pass
    def readline(self):
        if not self.process.queue: raise RuntimeError('empty CPU fixture pipe')
        return json.dumps(self.process.queue.pop(0))+'\n'


class Process:
    instances = []
    def __init__(self, args, **kwargs):
        self.policy = any('policy_capture_worker' in str(v) for v in args)
        self.queue = [dict(ready=True, source='CPU_FIXTURE_NO_GPU')]
        self.stdin, self.stdout = Pipe(self), Pipe(self, True)
        self.returncode = None
        Process.instances.append(self)
    def poll(self): return self.returncode
    def wait(self, **kwargs): self.returncode=0; return 0
    def terminate(self): self.returncode=0
    def receive(self, request):
        if request.get('op')=='close': self.returncode=0; return
        if self.policy:
            with np.load(request['path']) as p:
                info=json.loads(str(p['info']))
            speed=info['physical']['velocity_body_mps'][0]
            self.queue.append(dict(trajectory_flu_m=[[speed*.5*j,0.] for j in range(1,7)],
                inference_s=0., model='uniad', protocol='physical_state',
                adapter_inputs=dict(scene_token=info['physical']['scene_token']),
                perception=dict(available=True,boxes=[],source='EXPLICIT_CPU_FIXTURE',fabricated=True)))
        else:
            images={k:np.full((v['height'],v['width'],3), int(request['time_s']*10)%255,dtype='uint8')
                    for k,v in request['cameras'].items()}
            np.savez(request['output'],**images)
            self.queue.append(dict(source='EXPLICIT_CPU_RENDER_FIXTURE'))


class WiringTest(unittest.TestCase):
    def test_packet_history_save_cold_replay_and_next_entry(self):
        from driving_lab import live
        from driving_lab.common import load_module
        physics, _ = legacy()
        root=STAGE/'engineering'/('cpu_entry_fixture_'+str(time.time_ns()))
        root.mkdir(parents=True)
        shutil.copytree(RAW/'data/physics', root/'data/physics')
        shutil.copy2(RAW/'data/actor_mapping.json', root/'data/actor_mapping.json')
        old=root/'old_runtime'
        spec=read(RAW/'closed_loop/formal_r1/multiview/uniad/reactive/native/episode.json')['warmup'][0]['input_info']
        cams=copy.deepcopy(spec['cam_params'])
        ref=spec['physical']['T_ego_from_model_lidar']
        actual={k:dict(T_ego_from_camera=np.linalg.inv(np.array(v['v2c'])).tolist()) for k,v in cams.items()}
        write(old/'real_cameras/calibration.json',actual)
        write(old/'real_cameras/model_reference.json',dict(T_ego_from_model_lidar=ref))
        rig=types.ModuleType('hugsim_rig')
        rig.CAMERAS=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
        rig.calibration=lambda mode:(cams,None)
        # PNG I/O double for this CPU wiring fixture; GPU uses its real OpenCV.
        from PIL import Image
        cv2 = types.ModuleType('cv2')
        cv2.COLOR_BGR2RGB, cv2.COLOR_RGB2BGR = 1, 2
        cv2.cvtColor = lambda image, flag: image[..., ::-1].copy()
        cv2.imread = lambda path: np.asarray(Image.open(path).convert('RGB'))[..., ::-1].copy()
        def imwrite(path, image):
            Image.fromarray(image[..., ::-1]).save(path)
            return True
        cv2.imwrite = imwrite
        sys.path.insert(0,str(VENDOR))
        import align_common,score
        before=(live.ALIGN_REMOTE,live.OLD_REMOTE,align_common.OLD,align_common.ROOT,physics.ROOT)
        try:
            live.ALIGN_REMOTE,live.OLD_REMOTE= root,old
            align_common.OLD=old
            with patch.dict(sys.modules,{'hugsim_rig':rig,'cv2':cv2}),patch('subprocess.Popen',Process),patch('select.select',lambda a,b,c,d:(a,[],[])),patch.object(score,'official',lambda *a,**k:dict(source='EXPLICIT_CPU_SCORE_FIXTURE')):
                path,Client=live.run_episode('uniad','v2','idm_v2','native',
                    'extension/driving_bev_pre_gpu_20261206/cpu_fixture',duration=1.)
                e=read(path)
                self.assertEqual(len(e['warmup']),4)
                self.assertEqual(len(e['rows']),2)
                self.assertEqual(e['policy_forwards'],6)
                self.assertTrue((path.parent/'resume_state.json').exists())
                self.assertIn('control_candidate',e['rows'][0]['policy'])
                self.assertEqual(e['driving_extension']['controller'],'v2')
                runner=load_module(STAGE/'run_gpu.py','driving_gpu_cli_cpu_fixture')
                result=runner.replay_policy(path,Client)
                self.assertEqual(result['max_plan_or_box_difference'],0.)
                self.assertTrue(all(p.returncode==0 for p in Process.instances))
                write(root/'receipt.json',dict(status='PASSED_CPU_WIRING_ONLY',
                    all_subprocesses_mocked=True,neural_and_rgb_outputs='explicit fixtures, never published as model outputs',
                    real_gpu_forwards=0,real_renderer_calls=0,original_history_packets=6,
                    cold_replay=result,physical_data='actual scene-065 copy',entry_source='live.run_episode'))
                write(STAGE/'engineering/cpu_entry_wiring_acceptance.json',dict(status='PASSED_CPU_WIRING_ONLY',receipt=str(root/'receipt.json'),real_gpu_forwards=0))
        finally:
            live.ALIGN_REMOTE,live.OLD_REMOTE,align_common.OLD,align_common.ROOT,physics.ROOT=before


if __name__=='__main__':unittest.main(verbosity=2)
