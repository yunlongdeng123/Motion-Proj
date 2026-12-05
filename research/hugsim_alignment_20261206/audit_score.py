"""Direct pinned-module vs adapter equivalence on actual CUDA scoring fixtures."""
import contextlib,copy,importlib.util,io,json,sys
import numpy as np,torch
from align_common import ROOT,OLD,write,sha
sys.path.insert(0,str(ROOT/'training_overlay'))
from score import official

def main():
    path=OLD/'runtime_sources/HUGSIM/sim/utils/score_calculator.py';spec=importlib.util.spec_from_file_location('official_score_direct',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ground=np.array([[x,y,0] for x in np.arange(-10,31,.25) for y in np.arange(-5,5,.25)]);static=np.array([[100,100,10.]])
    frames=[]
    for i in range(13):
        t=i*.25;x=2*t;frames.append(dict(time_stamp=t,is_key_frame=i%2==0,ego_box=[x,0,0,2.,4.,1.8,0.],obj_boxes=[],obj_names=[],planned_traj=dict(traj=[[x+j,0,0] for j in range(1,7)],timestep=.5),rc=i/12))
    fixtures={}
    fixtures['clear']=dict(type='closeloop',frames=copy.deepcopy(frames));fixtures['dynamic_collision']=copy.deepcopy(fixtures['clear'])
    for f in fixtures['dynamic_collision']['frames']:f['obj_boxes']=[[f['ego_box'][0]+2,0,0,2.,4.,1.8,0]];f['obj_names']=['car']
    fixtures['rc_clipped']=copy.deepcopy(fixtures['clear']);fixtures['rc_clipped']['frames'][-1]['rc']=2.
    rows=[]
    for name,d in fixtures.items():
        q=dict(d,ground_xy=ground[:,:2],scene_xyz=torch.tensor(static,device='cuda',dtype=torch.float32))
        with contextlib.redirect_stdout(io.StringIO()):direct=module.ScoreCalculator(q).calculate()
        wrapped=official(d,ground,static);vals=[wrapped['mean_score'],wrapped['route_completion'],wrapped['hdscore']];assert np.max(abs(np.array(direct[:3])-vals))==0
        assert direct[3]==wrapped['components'] and direct[4]==wrapped['details'];rows.append(dict(name=name,score=wrapped,max_difference=0.))
    assert rows[0]['score']['components']['nc']==1 and rows[1]['score']['components']['nc']==0 and rows[2]['score']['route_completion']==1
    write(ROOT/'evidence/score_cuda_acceptance.json',dict(status='PASSED',source_sha256=sha(path),rows=rows,formula='HD=RC*mean(NC*DAC*(5*TTC+2*C)/7)',primary='unmodified planned-trajectory official ScoreCalculator',additional='executed 3D surface collision and measured road metrics are separate'))
    print('SCORE_CUDA_PASSED',flush=True)
if __name__=='__main__':main()
