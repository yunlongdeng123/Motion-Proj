"""Shared-field 199-frame export, edit protection and tiered camera stress probes."""
import argparse,json,math,sys
from pathlib import Path
import cv2,numpy as np,torch
from scipy.spatial.transform import Rotation
from align_common import ROOT,MV,OLD,write,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(MV/'code'))
    from scene_runtime import SceneRuntime
    from geometry_model import GeometryModel
    from physics import PhysicalWorld
    sr=SceneRuntime('s1',out/'scene');state=torch.load(a.checkpoint,map_location='cpu',weights_only=False);m=GeometryModel(sr.r,state=state['model']);m.bind();world=PhysicalWorld();views=json.loads((ROOT/'data/geometry/views.json').read_text());front={v['raw']:v for v in views if v['camera']=='CAM_FRONT'};rows=[];checks=[];tiers=[]
    def camera(v,T=None,t=None):
        t=(v['model_timestamp']+1.98)/.2 if t is None else t;T=np.array(v['T_source_world_from_camera']) if T is None else T
        return sr.r.camera(v['raw'],np.array(v['K']),T,v['W'],v['H'],-1.98+.2*t)
    def image(path,t):
        x=t.detach().clamp(0,1).cpu().numpy();x=x.transpose(1,2,0) if x.ndim==3 else x;cv2.imwrite(str(path),cv2.cvtColor(np.rint(x*255).astype('uint8'),cv2.COLOR_RGBA2BGRA if x.shape[-1]==4 else cv2.COLOR_RGB2BGR))
    def causal(cam,v,shift):
        T=sr.actor_world_pose(cam.timestamp);dim=sr.bundle.bank.half_dims[sr.bundle.bank.index[10]].cpu().numpy()*2/sr.scale;cloud=[]
        # Fixed vehicle-plus-shadow influence volume, defined before RGB query.
        for delta in [np.zeros(3),shift]:
            q=np.array([[x,y,z] for x in [-dim[0]/2-5,dim[0]/2+5] for y in [-dim[1]/2-2,dim[1]/2+2] for z in [-dim[2]/2-.5,dim[2]/2]])@T[:3,:3].T+T[:3,3]+delta;cloud.extend(q)
        q=np.array(cloud);C=np.linalg.inv(np.array(v['T_source_world_from_camera']));xyz=q@C[:3,:3].T+C[:3,3];uv=xyz@np.array(v['K']).T;uv=uv[:,:2]/uv[:,2:].clip(.1);mask=np.zeros((v['H'],v['W']),dtype='uint8');cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(uv).astype('int32')),1);return mask.astype(bool)
    selected=[4,39,119,134,170,194];raws=selected if a.quick else list(range(199))
    with torch.inference_mode():
        for raw in raws:
            folder=out/f'{raw:03}';folder.mkdir();v=front[raw];cam=camera(v);b=sr.bundle;sr.clear_edits();keep=b.render(cam,aux=False);deleted=b.render(cam,delete=10,aux=False);image(folder/'joint.png',keep['render']);image(folder/'delete_a9.png',deleted['render']);static=b.independent(cam,0);sky=b.env(cam.get_world_directions(False).permute(1,2,0)).permute(2,0,1);image(folder/'static.png',static['rgb']+(1-static['alpha'])*sky)
            for aid,label in [(10,'a9'),(21,'a20')]:
                layer=b.independent(cam,aid);image(folder/(label+'.png'),torch.cat((layer['rgb']/layer['alpha'].clamp_min(1e-6),layer['alpha']),0))
            idx=1+b.bank.actor_ids.index(10);owner=float(deleted['feature'][4+idx].abs().max());assert owner<=1e-5
            if raw in selected:
                from gaussian_renderer import merge_kwargs
                s,d=b.states(cam);full=b._pass(cam,merge_kwargs(s,d))[0];summed=torch.zeros_like(full)
                for owner_id in [0]+list(b.bank.actor_ids):
                    sc=s['colors_precomp'] if owner_id==0 else torch.zeros_like(s['colors_precomp']);dc=torch.zeros_like(d['colors_precomp']) if owner_id==0 else d['colors_precomp']*(b.dynamic._actor_id==owner_id)[:,None];summed+=b._pass(cam,merge_kwargs(dict(s,colors_precomp=sc),dict(d,colors_precomp=dc)))[0]
                recomposition_error=float((summed-full).abs().max());owner_sum_error=float((keep['feature'][4:].sum(0)-keep['alpha'][0]).abs().max());assert max(recomposition_error,owner_sum_error)<=1e-5
                depth=(keep['depth'][0]/keep['alpha'][0].clamp_min(1e-6)/sr.scale).cpu().numpy();alpha=keep['alpha'][0].cpu().numpy();K=np.array(v['K']);H,W=depth.shape;yy,xx=np.mgrid[:H,:W];rays=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(K).T;xyz=rays*depth[...,None];dx=np.gradient(xyz,axis=1);dy=np.gradient(xyz,axis=0);normal=np.cross(dx,dy);normal/=np.linalg.norm(normal,axis=-1,keepdims=True).clip(1e-6);T=np.array(v['T_world_from_camera']);xyz_world=xyz@T[:3,:3].T+T[:3,3];dist=world.tree.query(xyz_world.reshape(-1,3)-world.origin)[0].reshape(H,W);np.savez_compressed(folder/'fields.npz',depth_m=depth,alpha=alpha,normals_camera=normal,normal_source=np.array('finite differences of expected depth'),validity=np.isfinite(depth)&(alpha>.95),measured_surface_proximity_m=dist,owner_weights=keep['feature'][4:].cpu().numpy(),owner_ids=np.array([0]+list(b.bank.actor_ids)),K=K,T_world_camera=T)
                sr.edit('appearance',tone=[.35,.55,1.10]);colour=b.render(cam,aux=False);image(folder/'colour.png',colour['render']);invariance=max(float((keep[k]-colour[k]).abs().max()) for k in ['alpha','depth','feature']);sr.clear_edits();E=world.ego_pose(raw/10);shift=E[:3,1]*.5;domain=causal(cam,v,shift);cv2.imwrite(str(folder/'causal_domain.png'),domain.astype('uint8')*255)
                for label,edit in [('delete',deleted),('move_plus',None),('move_minus',None)]:
                    delta=shift if label=='move_plus' else (-shift if label=='move_minus' else np.zeros(3));domain=causal(cam,v,delta)
                    cv2.imwrite(str(folder/(label+'_causal.png')),domain.astype('uint8')*255)
                    if edit is None:sr.edit('pose',delta_world=delta);edit=b.render(cam,aux=False);image(folder/(label+'.png'),edit['render']);sr.clear_edits()
                    diff=(keep['render']-edit['render']).abs().max(0)[0].cpu().numpy();outside=~domain;pollution=float((diff[outside]>2/255).mean()) if outside.any() else None;d0=keep['depth']/keep['alpha'].clamp_min(1e-6)/sr.scale;d1=edit['depth']/edit['alpha'].clamp_min(1e-6)/sr.scale;dd=(d0-d1).abs()[0].cpu().numpy();checks.append(dict(raw=raw,edit=label,causal_fraction=float(domain.mean()),outside_pixels=int(outside.sum()),outside_change_over_2=pollution,outside_depth_p95_m=None if not outside.any() else float(np.quantile(dd[outside],.95)),appearance_geometry_max=invariance,deleted_owner_max=owner,recomposition_max_difference=recomposition_error,owner_sum_max_difference=owner_sum_error))
                T0=np.array(v['T_source_world_from_camera'])
                for tier,lat,deg in [('T1',d,0) for d in [-1,-.5,.5,1]]+[('T1',0,d) for d in [-5,5]]+[('T2',d,0) for d in [-2,2]]+[('T2',0,d) for d in [-15,15]]:
                    T=T0.copy();T[:3,3]+=E[:3,1]*lat;T[:3,:3]=Rotation.from_euler('z',deg,degrees=True).as_matrix()@T[:3,:3];p0=b.render(camera(v,T),delete=10,aux=False);tag=f'{tier}_lat{lat}_yaw{deg}';image(folder/(tag+'.png'),p0['render']);tiers.append(dict(raw=raw,tier=tier,lateral_m=lat,yaw_deg=deg,alpha_coverage=float((p0['alpha']>.95).float().mean()),file=f'{raw:03}/{tag}.png',evidence='geometry/coverage stress only; no colocated RGB truth'))
            rows.append(dict(raw=raw,source='native shared 3D field',deleted_owner_max=owner));write(out/'progress.json',dict(frames=len(rows),target=len(raws)))
        previous=MV/'closed_loop/formal_r1/edited/uniad/delete_a9/episode.json';old=json.loads(previous.read_text());mount=np.array(json.loads((OLD/'real_cameras/calibration.json').read_text())['CAM_FRONT']['T_ego_from_camera']);t3=out/'T3_previous_failure';t3.mkdir();oldrows=old['rows'][::10] if a.quick else old['rows']
        for i,row in enumerate(oldrows):
            raw=int(row['raw']);v=front[raw];T=np.array(row['ego_pose_world'])@mount;time_s=old['start_raw']/10+row['time_s'];value=sr.bundle.render(camera(v,T,time_s),delete=10,aux=False);image(t3/f'{i:03}.png',value['render']);tiers.append(dict(tier='T3',source_raw=raw,time_s=time_s,old_ego_pose_world=row['ego_pose_world'],alpha_coverage=float((value['alpha']>.95).float().mean()),file=f'T3_previous_failure/{i:03}.png',evidence='actual prior UniAD delete-A9 trajectory replay; no colocated RGB truth'))
    accepted=all(c['outside_change_over_2'] is not None and c['outside_change_over_2']<=.001 and c['outside_depth_p95_m']<=.05 and c['appearance_geometry_max']<=1e-5 for c in checks)
    write(out/'complete.json',dict(status='PASSED' if accepted else 'SCIENTIFIC_GATE_FAILED',checkpoint=a.checkpoint,checkpoint_sha256=sha(a.checkpoint),rows=rows,edit_checks=checks,tiers=tiers,T3_source_sha256=sha(previous),T3_status='actual recorded trajectory replay',power_policy='KEEP_ON'))
if __name__=='__main__':main()
