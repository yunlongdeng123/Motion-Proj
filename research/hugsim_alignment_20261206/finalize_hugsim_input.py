"""Freeze measured ground selection before any HUGSIM optimization starts."""
import json,sys
import numpy as np
from scipy.spatial import cKDTree
from align_common import ROOT,write,sha
from physics import PhysicalWorld
from prepare_hugsim import ply
def main():
    root=ROOT/'data/hugsim';a=np.load(root/'initial_points.npz');hx=a['xyz_hugsim'];rgb=a['rgb'];M=np.array(json.loads((root/'world_transform.json').read_text())['T_hugsim_from_world']);x=(hx-M[:3,3])@M[:3,:3];w=PhysicalWorld();lane=np.concatenate([l['xyz'] for l in w.lanes]);d,idx=cKDTree(lane[:,:2]).query(x[:,:2]);mapz=lane[idx,2]
    observed_distance,_=w.tree.query(x-w.origin);keep=observed_distance<.15;ground=(abs(x[:,2]-mapz)<.35)&(d<12)&keep
    write(root/'ground_selection.json',dict(previous_points_sha256=sha(root/'points3d.ply'),previous_ground_sha256=sha(root/'ground_points3d.ply'),criterion='measured endpoint within0.35m of original map lane elevation and12m horizontal; ground is distinct from background occupancy',ground_count=int(ground.sum()),non_ground_count=int((~ground).sum())))
    ply(root/'points3d.ply',hx[keep&~ground],rgb[keep&~ground]);ply(root/'ground_points3d.ply',hx[ground],rgb[ground]);np.savez_compressed(root/'initial_points_frozen.npz',xyz_hugsim=hx[keep],rgb=rgb[keep],ground=ground[keep])
    print('GROUND_INPUT_FROZEN',int(ground.sum()),flush=True)
if __name__=='__main__':main()
