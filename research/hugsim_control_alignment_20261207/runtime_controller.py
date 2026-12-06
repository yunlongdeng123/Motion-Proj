"""Optional controller adapter, installed before the passive native trace wrapper."""
import os
import numpy as np
from alignment import VARIANTS,build_reference,make_solver


def install():
    from sim.utils import sim_utils
    variant=os.environ.get('HUGSIM_ALIGNED_CONTROL','official')
    if variant=='official':return
    assert variant in VARIANTS
    spec=VARIANTS[variant];solver=make_solver(variant,wall_time=None)
    def control(plan,info):
        rect=np.eye(4);rect[1,3]=float(os.environ.get('HUGSIM_INPUT_RECT_Y','0'))
        ref=build_reference(plan,dt=spec['dt'],heading=spec['heading'],calibration=spec.get('calibration'),info=info,rect=rect)
        initial=np.array([0.,0.,0.,info['ego_velo'],info['ego_steer']])
        # The native environment still executes just u[0], and replans at its next .25s step.
        answer=solver.solve(initial,ref)[-1].input_trajectory[0]
        return float(answer[0]),float(answer[1])
    sim_utils.traj2control=control
