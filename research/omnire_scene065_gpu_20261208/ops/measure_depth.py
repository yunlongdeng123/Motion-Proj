"""CPU comparison to identical archived sparse static/road support masks."""
from pathlib import Path
import argparse,json
import numpy as np
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
OLD=Path('/root/autodl-tmp/_wsjob/S1_novel_view_diagnosis_20261207/added5k')
def summary(x,m):
    a=x[m]
    return dict(n=int(m.sum()),median_m=float(np.median(a)) if len(a) else None,p90_m=float(np.quantile(a,.9)) if len(a) else None)
def main(a):
    source=ROOT/'renders'/a.source;manifest=json.loads((source/'render_complete.json').read_text());rows=[]
    for row in manifest['views']:
        if row['raw'] not in [119,194] or row['camera']!='CAM_FRONT':continue
        file=OLD/f'{row["raw"]:03}_{row["case"]}_CAM_FRONT_fields.npz'
        with np.load(file) as old,np.load(source/row['path']/'native.npz') as data:
            measured=old['measured_static_depth_m'];road=old['measured_road_depth_m']
            known=measured>0;road_mask=known&(road>0)&(abs(road-measured)<.1)
            depth=data['depth'].squeeze();error=abs(depth-measured)
            rows.append(dict(raw=row['raw'],case=row['case'],camera=row['camera'],
                static_depth=summary(error,known),road_depth=summary(error,road_mask),
                road_alpha95_fraction=float((data['opacity'].squeeze()[road_mask]>=.95).mean()),
                support_file=str(file)))
    result=dict(stage=a.stage,rows=rows,scope='same sparse measured support from archived S1 diagnosis; not dense novel-view truth, all OmniRe times fitted')
    path=ROOT/'diagnostics'/a.stage/'sparse_depth_metrics.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2));print(json.dumps(dict(output=str(path),rows=len(rows))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--stage',required=True);main(p.parse_args())
