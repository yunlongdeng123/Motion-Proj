"""Replace only native RGB rendering with the frozen S1 renderer; native rules stay intact."""
import json
import os
from pathlib import Path
from multiprocessing.connection import Client
import numpy as np

ROOT=Path(__file__).resolve().parent


def install():
    import hugsim_env.envs.hug_sim as module
    connection=Client(str(ROOT/'s1_bridge.sock'),family='AF_UNIX',authkey=b'local-s1-native-renderer')
    variant=os.environ['HUGSIM_SCENE065_VARIANT'];counter=[0]
    def observation(env):
        cameras={};front=env.cam_params['CAM_FRONT']['v2c']
        for name,params in env.cam_params.items():
            intr=params['intrinsic'];K=np.eye(3);K[0,0]=intr['W']/(2*np.tan(intr['fovx']/2));K[1,1]=intr['H']/(2*np.tan(intr['fovy']/2));K[0,2]=intr['cx'];K[1,2]=intr['cy']
            cameras[name]=dict(T_native_camera=(env.ego@front@np.linalg.inv(params['v2c'])@env.cam_rect).tolist(),K=K.tolist(),width=intr['W'],height=intr['H'])
        request=dict(variant=variant,cameras=cameras,planning={k:v.detach().cpu().numpy().tolist() for k,v in env.render_kwargs['planning'][0].items()},native_timestamp_s=env.timestamp)
        connection.send(request);reply=connection.recv();assert reply['status']=='OK',reply
        counter[0]+=1
        return reply['observation']
    module.HUGSimEnv._get_obs=observation
