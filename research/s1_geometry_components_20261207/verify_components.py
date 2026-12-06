"""独立检查保存的物理字段、贡献守恒、颜色控制与几何正交性。"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from analyze_components import HERE, RAW, PREV, MODELS, RAWS, CASES, read, write


def main():
    field_checks=0;colour=[];rotation=[];mass_order=[];owner_replays=[];other_min=[];static_errors=[]
    for model in MODELS:
        metrics=read(RAW/model/'metrics.json')['rows']
        for raw in RAWS:
            for role in ['static','dynamic']:
                z=np.load(RAW/model/f'geometry_{raw:03}_{role}.npz')
                R=z['axes_camera'].astype(float)
                rotation.append(float(abs(R.transpose(0,2,1)@R-np.eye(3)).max()))
                assert (z['sigma_m']>0).all() and np.isfinite(z['xyz_camera_m']).all()
            for case in CASES:
                stem=f'{raw:03}_{case}'
                old=np.load(PREV/model/f'{stem}_CAM_FRONT_fields.npz')
                full=np.load(RAW/model/f'{stem}_full.npz')
                for now,prior in [('alpha','alpha'),('expected_depth_m','expected_depth_m')]:
                    a,b=full[now],old[prior];assert np.array_equal(a,b),(model,stem,now);field_checks+=1
                assert np.allclose(full['depth_std_m']**2,old['depth_variance_m2'],atol=.0005,rtol=1e-6)
                a=np.array(Image.open(RAW/model/f'{stem}_full.png')).astype('int16')
                b=np.array(Image.open(RAW/model/f'{stem}_sh0.png')).astype('int16')
                metric=next(x for x in metrics if x['raw']==raw and x['case']==case)['sh0_mae_gray']
                colour.append(abs(float(abs(a-b).mean())-metric));assert colour[-1]<.03
                mass=np.load(RAW/model/f'{stem}_shape_mass.npz')
                for name in ['thick_road','large_road','elongated_road']:
                    v=mass[name+'_alphaT'];mass_order.append(float(np.max(v-mass['static_alphaT'])))
                    assert v.min()>=-1e-7 and mass_order[-1]<1e-5
                archived_owner=np.load(RAW/model/f'{stem}_actor10_coverage.npz')['alphaT']
                owner_replays.append(float(abs(mass['actor10_alphaT']-archived_owner).max()))
                assert owner_replays[-1]==0
                remaining=full['alpha']-mass['static_alphaT']-mass['actor10_alphaT']
                other_min.append(float(remaining.min()))
                assert other_min[-1]>-2e-6 and mass['actor10_alphaT'].min()>=0 and mass['static_alphaT'].min()>=0
                s=np.load(RAW/model/f'{stem}_static_only.npz')
                recon=np.rint(np.clip(s['raw_rgb']+(1-s['alpha'])*full['environment'],0,1).transpose(1,2,0)*255).astype('int16')
                real=np.array(Image.open(RAW/model/f'{stem}_static_only.png')).astype('int16')
                static_errors.append(int(abs(recon-real).max()));assert static_errors[-1]<=1
    assert max(rotation)<2e-6
    result=dict(status='CPU_VERIFIED',exact_alpha_depth_field_pairs=field_checks,shape_exports=8,
        axes_orthogonality_max_error=max(rotation),sh0_png_vs_float_mae_max_gray=max(colour),
        subset_mass_above_static_max=max(mass_order),independent_cold_owner_replay_max_error=max(owner_replays),
        other_dynamic_mass_min=min(other_min),
        static_geometry_plus_environment_reconstruction_max_gray=max(static_errors),optimizer_updates=0)
    write(HERE/'cpu_verification.json',result);print(json.dumps(result))


if __name__=='__main__':main()
