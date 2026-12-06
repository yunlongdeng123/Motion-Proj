"""Pinned official ScoreCalculator, with separate physical execution metrics."""
import ast,contextlib,hashlib,io,types
import numpy as np
from align_common import OLD
def official(data,ground,static):
    path=OLD/'runtime_sources/HUGSIM/sim/utils/score_calculator.py';tree=ast.parse(path.read_text())
    # Unused optional Open3D/plot imports are unnecessary for ScoreCalculator.
    drop={'open3d','matplotlib','matplotlib.pyplot','matplotlib.patches'}
    tree.body=[n for n in tree.body if not (isinstance(n,ast.Import) and any(a.name in drop for a in n.names)) and not (isinstance(n,ast.ImportFrom) and n.module in drop)]
    module=types.ModuleType('pinned_hugsim_score');exec(compile(tree,str(path),'exec'),module.__dict__)
    import torch
    data=dict(data,ground_xy=np.asarray(ground)[:,:2],scene_xyz=torch.tensor(static,dtype=torch.float32,device='cuda'))
    with contextlib.redirect_stdout(io.StringIO()):score=module.ScoreCalculator(data).calculate()
    return None if score is None else dict(mean_score=score[0],route_completion=score[1],hdscore=score[2],components=score[3],details=score[4],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),math='unmodified pinned ScoreCalculator; unused optional imports omitted')
