"""Anchor S1 payload in physical map coordinates. k = 0 left, 1 front, 2 right.
For moved Gaussians use d = direction[tag] @ normalize(xyz-T[:3,3]) in the
unmoved frame. RGB = maximum(eval_sh(d)+.5,0) * shadow. Stored color is
the original per-camera post-shadow reference. K specifies pixel edges.
"""
import numpy as np
from pathlib import Path
W=Path(__file__).resolve().parent
def load(k):
    assert k in (0,1,2)
    with np.load(W/f'raw070_{k}.npz',allow_pickle=False) as data:
        return {name:data[name] for name in data.files}
def load_aux(k):
    with np.load(W/f'aux070_{k}.npz',allow_pickle=False) as data:
        return {name:data[name] for name in data.files}
