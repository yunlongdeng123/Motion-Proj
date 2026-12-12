from pathlib import Path
src=Path('policy.py').read_text().split('class Planner')[0]
src=src.split('assert torch.cuda.device_count()')[0]+'sys.path[:0]'+src.split('sys.path[:0]')[1]
exec(src)
print('CPU preflight',torch.cuda.device_count())
assert torch.cuda.device_count()==0
model=load()[0]
print('model loaded',model.__class__,type(model.module),model.module.planning_head.planning_steps)
