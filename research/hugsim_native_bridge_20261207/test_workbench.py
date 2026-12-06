"""Verify native workbench geometry, actual outputs and offline interactions."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[1];OUT=WORKSPACE/'deliverables/research/hugsim_native_bridge_20261207'


def main():
    catalog=json.loads((OUT/'catalog.json').read_text(encoding='utf-8-sig'));assert len(catalog)==17,len(catalog)
    expected={'hugsim_native_closed_loop':4,'hugsim_scene065_bridge':4,'hugsim_control_diagnostic':5,'hugsim_native_engineering':1,'hugsim_bridge_engineering':2,'hugsim_control_engineering':1}
    assert {k:sum(c['kind']==k for c in catalog) for k in expected}==expected
    frames=decisions=detections=tracks=0;maximum_center_error=0.
    for entry in catalog:
        case=json.loads((OUT/'cases'/(entry['id']+'.json')).read_text(encoding='utf-8-sig'));assert case['ego_geometry']['dimensions']==[3.,1.6,1.5]
        for f in case['frames']:
            poly=np.asarray(f['ego_corners']);maximum_center_error=max(maximum_center_error,float(abs(poly.mean(0)-f['ego'][:2]).max()))
            assert abs(np.linalg.norm(poly[1]-poly[0])-1.6)<1e-6
            assert abs(np.linalg.norm(poly[2]-poly[1])-3.)<1e-6
            frames+=1
        for d in case['decisions']:
            assert d['perception']['available'] and len(d['perception']['detection_boxes'])==300
            tracks+=len(d['perception']['boxes']);detections+=len(d['perception']['detection_boxes']);decisions+=1
            assert np.isfinite(d['model_plan_calibrated']).all()
            T=np.asarray(d['T_native_from_lidar']);assert abs(np.linalg.det(T[:3,:3])-1)<1e-6
    assert maximum_center_error<1e-6
    original=WORKSPACE/'_remote/driving_bev_pre_gpu_20261206/tests/viewer_offline.js'
    js=original.read_text(encoding='utf-8')
    js=js.replace("const root=path.resolve(__dirname,'../../../deliverables/research/driving_bev_pre_gpu_20261206');",'const root='+json.dumps(str(OUT))+';')
    # Exercise the native additions with the real viewer script and state.
    js=js.replace(" elements.export.onclick();", " for(const c of catalog){elements.caseA.value=c.id;elements.caseB.value='';await debug.select();for(const layer of ['primary','detections']){elements.perceptionLayer.value=layer;elements.scoredPlan.checked=true;elements.calibratedPlan.checked=true;debug.render();}}\n elements.export.onclick();")
    target=ROOT/'tests/native_viewer_offline.js';target.parent.mkdir(exist_ok=True);target.write_text(js,encoding='utf-8')
    result=subprocess.run(['node',str(target)],capture_output=True,text=True);assert result.returncode==0,result.stderr[-4000:]
    visual=json.loads((OUT/'viewer_acceptance.json').read_text())
    visual['detection_head_layer_checked']=True
    visual['native_layers_checked']='all 17 cases: tracking/detection heads, scorer plan and calibrated model plan'
    (OUT/'viewer_acceptance.json').write_text(json.dumps(visual,indent=2)+'\n')
    acceptance=dict(status='PASSED',cases=len(catalog),case_types=expected,frames=frames,decisions=decisions,actual_tracking_boxes=tracks,actual_detection_candidates=detections,
        maximum_ego_box_center_error_m=maximum_center_error,viewer=visual,coordinate_and_score_plan_layers_checked=True,actual_browser_layout='NOT_PERFORMED',
        archive=json.loads((ROOT/'archive_acceptance.json').read_text()),verified_unix=time.time())
    (ROOT/'local_acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n');(OUT/'local_acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n')
    print(json.dumps(acceptance),flush=True)


if __name__=='__main__':main()
