"""Independent measured-surface attribution, RGB/crop fidelity and stage gates."""
import argparse,json,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from scipy.spatial import cKDTree
from align_common import ROOT,MV,CODE,write,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint');p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--baseline');p.add_argument('--gate',choices=['progress','road','actors','joint','none'],default='none');a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    sys.path.insert(0,str(MV/'code'));from runtime import Runtime
    from geometry_train import Data
    import lpips
    r=Runtime(out/'runtime');m=None
    from components import rotation
    from gaussian_renderer import merge_kwargs
    if a.checkpoint:
        from geometry_model import GeometryModel
        state=torch.load(a.checkpoint,map_location='cpu',weights_only=False);m=GeometryModel(r,state=state['model']);m.bind()
    else:
        for module in [r.bundle.static,r.bundle.dynamic]:
            for g in module.optimizer.param_groups:g['params'][0].requires_grad_(False)
            module.optimizer.state.clear()
    from physics import PhysicalWorld
    from evaluation_support import retained_object_occlusion
    world=PhysicalWorld();data=Data();split=json.loads((ROOT/'data/geometry/split.json').read_text());raws=[4,39,119] if a.quick else split['regression_raw']+split['incremental_holdout_raw'];views=[v for v in data.views if v['raw'] in raws];points=np.load(ROOT/'data/geometry/independent_road.npz')['xyz_world'];tree=cKDTree(points[:,:2]);M=np.loadtxt('/root/autodl-tmp/_wsjob/shadow_takeover_20261201/inputs/transform_matrix.txt');inv=np.linalg.inv(M)
    lp=lpips.LPIPS(net='alex').cuda().eval();rows=[];errors_all=[];good_all=[];wrong_all=[];alpha_all=[]
    # Local held-out normals are computed without consulting any rendered field.
    def normal_at(q):
        _,idx=tree.query(q,k=min(16,len(points)));v=points[idx];c=v-v.mean(1)[:,None];_,vec=np.linalg.eigh(np.einsum('nki,nkj->nij',c,c));n=vec[:,:,0];n*=np.where(n[:,2:]>0,1,-1);return v.mean(1),n
    surface_target,surface_normal=normal_at(points[:,:2])
    with torch.no_grad():
        for v in views:
            cam,(gt,valid,depth,road)=data.get(v,False,r);b=r.bundle;p=b.render(cam,aux=False);rgb=p['render'].clamp(0,1)
            labels=cv2.imread(str(MV/'data/masks'/f'{v["raw"]:03}_{v["camera"]}.png'),0);outside=torch.tensor(labels==0,device='cuda')&valid
            road=road|((torch.tensor(labels==10,device='cuda'))&valid&(depth>.2)&(depth<30));occluded=torch.tensor(retained_object_occlusion(world,v),device='cuda');occluded_support=int((road&occluded).sum());road=road&~occluded;pd=b.render(cam,delete=10,aux=False);alpha=pd['alpha'][0];pred=pd['depth'][0]/alpha.clamp_min(1e-6)/r.scale
            def psnr(mask):return float(-10*torch.log10((rgb[:,mask]-gt[:,mask]).square().mean().clamp_min(1e-12)))
            lval=float(lp(rgb[None]*2-1,gt[None]*2-1).item());s,d=b.states(cam,delete=10);xyz=s['means3D'].cpu().numpy()@inv[:3,:3].T+inv[:3,3];tc=(v['model_timestamp']+1.98)/.2
            if m is not None:offset=np.array([np.interp(tc,m.clock,m.offsets[:,j]) for j in range(3)])
            else:
                offset=world.offset(tc)
            xyz+=offset;distance,near=tree.query(xyz[:,:2]);known=distance<.45;good=np.zeros(len(xyz),bool);ids=np.flatnonzero(known)
            target,n=surface_target[near[ids]],surface_normal[near[ids]];height=abs(((xyz[ids]-target)*n).sum(1));R=rotation(s['rotations'][torch.tensor(ids,device='cuda')]).cpu().numpy();norm_model=n@(M[:3,:3]/r.scale).T;sigma=np.sqrt(((np.einsum('ni,nij->nj',norm_model,R)*s['scales'][torch.tensor(ids,device='cuda')].cpu().numpy()/r.scale)**2).sum(1));good[ids]=(height<=.15)&(sigma<=.1);wrong=known&~good
            channels=np.column_stack((good,wrong,np.zeros(len(good)))).astype('float32');ss=dict(s,colors_precomp=torch.tensor(channels,device='cuda'));dd=dict(d,colors_precomp=torch.zeros_like(d['means3D']));mass,*_=b._pass(cam,merge_kwargs(ss,dd));ratio=mass[:2]/alpha[None].clamp_min(1e-6);e=(pred[road]-depth[road]).abs().cpu().numpy();goodv=ratio[0][road].cpu().numpy();wrongv=ratio[1][road].cpu().numpy();av=alpha[road].cpu().numpy();errors_all.extend(e.tolist());good_all.extend(goodv.tolist());wrong_all.extend(wrongv.tolist());alpha_all.extend(av.tolist())
            row=dict(raw=v['raw'],camera=v['camera'],cohort='incremental20' if v['raw'] in split['incremental_holdout_raw'] else 'regression39',psnr=psnr(valid),outside_psnr=psnr(outside),lpips=lval,support_pixels=len(e),retained_box_occluded_road_pixels=occluded_support,depth_median_m=None if not len(e) else float(np.median(e)),depth_p90_m=None if not len(e) else float(np.quantile(e,.9)),correct_road_contribution=None if not len(e) else float(goodv.mean()),wrong_road_contribution=None if not len(e) else float(wrongv.mean()),alpha_coverage=None if not len(e) else float((av>=.95).mean()));rows.append(row)
            cv2.imwrite(str(out/f'{v["raw"]:03}_{v["camera"]}.png'),cv2.cvtColor(np.rint(rgb.permute(1,2,0).cpu().numpy()*255).astype('uint8'),cv2.COLOR_RGB2BGR))
            np.savez_compressed(out/f'{v["raw"]:03}_{v["camera"]}_fields.npz',depth_m=pred.cpu().numpy(),alpha=alpha.cpu().numpy(),road_support=road.cpu().numpy(),correct_mass=ratio[0].cpu().numpy(),wrong_mass=ratio[1].cpu().numpy())
        crops=[]
        for v in [c for c in json.loads((ROOT/'data/geometry/crops.json').read_text()) if not c['train'] and c['raw'] in raws]:
            cam,(gt,valid,_,_)=data.get(v,True,r);rgb=r.bundle.render(cam,aux=False)['render'].clamp(0,1);crops.append(dict(raw=v['raw'],camera=v['camera'],actor_id=v['actor_id'],lpips=float(lp(rgb[None]*2-1,gt[None]*2-1).item()),psnr=float(-10*torch.log10((rgb-gt).square().mean().clamp_min(1e-12)))))
    summary=dict(depth_median_m=float(np.median(errors_all)),depth_p90_m=float(np.quantile(errors_all,.9)),correct_road_contribution=float(np.mean(good_all)),wrong_road_contribution=float(np.mean(wrong_all)),alpha_coverage=float((np.array(alpha_all)>=.95).mean()))
    for name in ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT']:
        rs=[v for v in rows if v['camera']==name];summary[name]={k:float(np.mean([v[k] for v in rs])) for k in ['psnr','outside_psnr','lpips']}
    summary['A9_crop_lpips']=float(np.mean([c['lpips'] for c in crops if c['actor_id']==10]));summary['body_lidar']={}
    for aid in [10,21,4,8]:
        val=ROOT/f'data/geometry/actor_validation_{aid}.npz'
        if val.exists():
            points=np.load(val)['xyz_body_m'];ids=(r.bundle.dynamic._actor_id.cpu().numpy()==aid);centres=r.bundle.dynamic._xyz.detach().cpu().numpy()[ids]/r.scale;dist=cKDTree(centres).query(points)[0];summary['body_lidar'][str(aid)]=dict(median_m=float(np.median(dist)),p90_m=float(np.quantile(dist,.9)),points=len(points),definition='held-out visible LiDAR to Gaussian centres, not a wheel or silhouette metric')
    checks={};base=None
    if a.baseline:
        base=json.loads(Path(a.baseline).read_text())['summary'];checks.update(front_psnr=summary['CAM_FRONT']['psnr']>=base['CAM_FRONT']['psnr']-.2,front_outside_psnr=summary['CAM_FRONT']['outside_psnr']>=base['CAM_FRONT']['outside_psnr']-.2,front_lpips=summary['CAM_FRONT']['lpips']<=base['CAM_FRONT']['lpips']+.005)
        for name in ['CAM_FRONT_LEFT','CAM_FRONT_RIGHT']:checks[name+'_no_regression']=summary[name]['psnr']>=base[name]['psnr']-1e-6 and summary[name]['lpips']<=base[name]['lpips']+1e-6
    if a.gate in ['road','joint']:checks.update(depth_median=summary['depth_median_m']<=.15,depth_p90=summary['depth_p90_m']<=.30,correct_contribution=summary['correct_road_contribution']>=.90,wrong_contribution=summary['wrong_road_contribution']<=.05,coverage=summary['alpha_coverage']>=.98)
    if a.gate=='progress' and base:checks['road_progress']=summary['depth_p90_m']<base['depth_p90_m'] and summary['correct_road_contribution']>base['correct_road_contribution']
    if a.gate in ['actors','joint'] and base:
        checks['A9_crop_lpips_improvement_15pct']=summary['A9_crop_lpips']<=base['A9_crop_lpips']*.85
        checks['A9_heldout_lidar_no_regression']=bool(summary['body_lidar'] and base.get('body_lidar')) and all(summary['body_lidar']['10'][k]<=base['body_lidar']['10'][k] for k in ['median_m','p90_m'])
    pending=[]
    if a.gate in ['actors','joint']:pending=['manually validated precise silhouettes at800x450 equivalent','wheel-ground contact validation']
    status='MEASURED' if a.gate=='none' else ('PASSED' if checks and all(checks.values()) else 'SCIENTIFIC_GATE_FAILED')
    if status=='PASSED' and pending:status='INSUFFICIENT_EVIDENCE'
    result=dict(status=status,checkpoint=a.checkpoint,summary=summary,checks=checks,unmeasured_requirements=pending,rows=rows,crops=crops,support_recipe_version=2,support_recipe_sha256=sha(CODE/'evaluation_support.py'),support_definition='fixed held-out measured road; A9 deleted; projected retained GT OBB occlusion excluded independently of renderer',surface='independent real LiDAR; local PCA normals; actual alpha*T contribution through native occlusion',contour='Precise instance masks unavailable; bbox/crop photo metrics are not a contour acceptance',heldout='20 times excluded from new fitting only; original S1 may have seen them',thresholds=dict(depth_median_m=.15,depth_p90_m=.30,correct_mass=.90,wrong_mass=.05,coverage=.98));write(out/'metrics.json',result);print('GEOMETRY_EVAL',result['status'],summary,flush=True)
if __name__=='__main__':main()
