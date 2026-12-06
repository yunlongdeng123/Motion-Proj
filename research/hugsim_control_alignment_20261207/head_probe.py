"""Passive hooks: capture raw regression, time accumulation, collision optimization."""
import numpy as np


def attach(model):
    head=model.planning_head
    capture=dict(effective_with_adapter=bool(head.with_adapter),effective_use_col_optim=bool(head.use_col_optim),model_class=type(head).__name__)
    def arr(x):return x.detach().cpu().numpy().copy()
    def regression(_module,_args,result):
        capture['regression_before_cumsum']=arr(result).reshape(-1,head.planning_steps,2).tolist()
        capture.pop('collision_input',None);capture.pop('collision_output',None)
    head.reg_branch.register_forward_hook(regression)
    original=head.collision_optimization
    def collision(trajectory,*args,**kwargs):
        capture['collision_input']=arr(trajectory).tolist()
        result=original(trajectory,*args,**kwargs)
        capture['collision_output']=arr(result).tolist()
        return result
    head.collision_optimization=collision
    def snapshot():
        data=dict(capture)
        if 'regression_before_cumsum' in data:
            data['regression_time_cumsum']=np.cumsum(np.asarray(data['regression_before_cumsum']),axis=1).tolist()
            if 'collision_input' in data:data['time_cumsum_to_collision_input_max_m']=float(abs(np.asarray(data['regression_time_cumsum'])-np.asarray(data['collision_input'])).max())
        return data
    return snapshot
