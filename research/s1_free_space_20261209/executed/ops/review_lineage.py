"""Measure raster-visible static lineages in the fixed artifact regions."""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import region_masks

RAW_CASES=(4,17,44,49)
KNOWN={44:394265,49:200913}


def measure(bundle,case):
    from gaussian_renderer import merge_kwargs
    from pair_render import raster

    camera=bundle.scene.get(case['raw'])
    with torch.no_grad():
        package=bundle.render(camera,aux=False)
        gt=camera.original_image.permute(1,2,0).cpu().numpy()*255
        region,_=region_masks(gt,case)
        full=package['render'].permute(1,2,0).cpu().numpy()*255
        magenta=(np.minimum(full[:,:,0],full[:,:,2])-full[:,:,1])>15
        measure_region=region if case['raw']==44 or not (magenta&region).any() else magenta&region
        mask=torch.as_tensor(measure_region,device='cuda')
        state={k:v.detach() if torch.is_tensor(v) else v
               for k,v in merge_kwargs(*bundle.states(camera)).items()}
        s=bundle.static
        ns=len(s.get_xyz)
    colors=state['colors_precomp'].detach().requires_grad_(True)
    with torch.enable_grad():
        rgb,features,_,_=raster(camera,bundle.args,s.active_sh_degree,dict(state,colors_precomp=colors),False)
        assert torch.allclose(rgb.detach(),package['raw_rgb'],rtol=0,atol=3e-5)
        scalar=rgb[:,mask].mean()
        gradient,=torch.autograd.grad(scalar,colors)
    with torch.no_grad():
        mass=gradient.sum(1)
        closure=float((mass.sum()-package['alpha'][:,mask].mean()).abs())
        assert closure<3e-5,closure
        ids=torch.where(mass[:ns]>0)[0]
        value=mass[ids].cpu().numpy()
        chroma=(colors[ids,0]+colors[ids,2])*.5-colors[ids,1]
        source=s._sgcm_lineage_ids[ids].cpu().numpy()
        valid=source>=0
        per_source=np.bincount(source[valid],weights=value[valid])
        chroma_source=np.bincount(source[valid],weights=(value*chroma.cpu().numpy())[valid])
        ranking=per_source if case['raw']==44 else chroma_source
        ranking_order=np.argsort(-ranking,kind='stable')[:8]
        report=[]
        for source_id in ranking_order:
            if per_source[source_id]<=0:
                continue
            selected=np.where(source==source_id)[0]
            winner=int(ids[selected[np.argmax(value[selected])]])
            centre=state['means3D'][winner]
            z=float((torch.cat((centre,centre.new_ones(1)))@camera.world_view_transform[:,2])/bundle.scale)
            report.append({'source_lineage':int(source_id),'visible_weight':float(per_source[source_id]),
                           'chroma_contribution_255':float(chroma_source[source_id]*255),
                           'visible_descendants':int(len(selected)),
                           'top_uid':int(s.research_uid[winner]),'top_birth_step':int(s.abc_birth[winner]),
                           'top_camera_z_m':z})
        known=KNOWN.get(case['raw'])
        known_share=float(per_source[known]) if known is not None and known<len(per_source) else 0.
        return {'raw':case['raw'],'region_pixels':int(region.sum()),'strong_magenta_pixels':int((magenta&region).sum()),
                'attributed_pixels':int(measure_region.sum()),
                'static_visible_weight':float(mass[:ns].sum()),'alpha_closure':closure,
                'known_source_lineage':known,'known_source_visible_weight':known_share,'static_rank':report}


def run(bundle,output,specification):
    spec=json.loads(Path(specification).read_text(encoding='utf-8'))
    rows={case['id']:measure(bundle,case) for case in spec['cases'] if case['raw'] in RAW_CASES}
    output.write_text(json.dumps(rows,indent=2,allow_nan=False))
