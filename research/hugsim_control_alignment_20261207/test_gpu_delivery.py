"""Validate every real camera input, vehicle geometry and the delivered BEV interactions."""
import concurrent.futures,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parents[1]
OUT=WORKSPACE/'deliverables/research/hugsim_control_alignment_gpu_20261207'


def main():
    raw=ROOT/'gpu_extracted';read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    summary=read(raw/'gpu_analysis.json');assert summary['formal_count']==25 and summary['inference_ledger']['total_completed_neural_forwards']==505
    assert summary['smoke']['actual_wall_seconds']>=600 and summary['cold_replay_max_plan_error_m']==0
    assert read(ROOT/'gpu_input_acceptance.json')['status']=='PASS';assert read(raw/'gpu_job/contact_source_audit.json')['all_witnesses_match_source_exactly']
    manifest=read(raw/'manifest.json');unique={};arrays=0
    for complete in (raw/'gpu_job/experiments').glob('*/complete.json'):
        e=read(complete);episode=complete.parent/'out_uniad'/(e['scene_name']+'_'+e['variant'])
        for trace in (episode/'trace').glob('step_*.json'):
            d=read(trace)
            for camera,entry in d['images'].items():
                file=episode/entry['path'];key=file.relative_to(raw).as_posix();blob=manifest[key]['sha256'];expected=entry['pixel_sha256']
                if blob in unique:assert unique[blob][1]==expected
                else:unique[blob]=(file.resolve(),expected)
                arrays+=1
    def verify(item):
        file,expected=item
        with Image.open(file) as im:data=im.convert('RGB').tobytes()
        assert hashlib.sha256(data).hexdigest()==expected,str(file)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(verify,unique.values()))
    catalog=read(OUT/'catalog.json');assert len(catalog)==32
    frames=decisions=detectors=tracking=0;max_center=0.
    for c in catalog:
        case=read(OUT/'cases'/(c['id']+'.json'));assert case['ego_geometry']['dimensions']==[3.,1.6,1.5]
        for f in case['frames']:
            p=np.asarray(f['ego_corners']);max_center=max(max_center,float(abs(p.mean(0)-f['ego'][:2]).max()));assert abs(np.linalg.norm(p[1]-p[0])-1.6)<1e-6;assert abs(np.linalg.norm(p[2]-p[1])-3.)<1e-6;frames+=1
        for d in case['decisions']:
            assert np.asarray(d['plan']).shape==(6,2);assert np.isfinite(d['plan']).all()
            assert len(d['perception']['detection_boxes'])==300
            tracking+=len(d['perception']['boxes']);detectors+=len(d['perception']['detection_boxes']);decisions+=1
    base=WORKSPACE/'_remote/driving_bev_pre_gpu_20261206/tests/viewer_offline.js';js=base.read_text(encoding='utf-8')
    js=js.replace("const root=path.resolve(__dirname,'../../../deliverables/research/driving_bev_pre_gpu_20261206');",'const root='+json.dumps(str(OUT))+';')
    js=js.replace(' elements.export.onclick();'," for(const c of catalog){elements.caseA.value=c.id;elements.caseB.value='';await debug.select();for(const layer of ['primary','detections']){elements.perceptionLayer.value=layer;elements.scoredPlan.checked=true;elements.calibratedPlan.checked=true;debug.render();}}\n elements.export.onclick();")
    target=ROOT/'gpu_viewer_offline.js';target.write_text(js,encoding='utf-8');r=subprocess.run(['node',str(target)],capture_output=True,text=True,encoding='utf-8');assert r.returncode==0,r.stderr[-3000:]
    result=dict(status='PASS_REAL_GPU_OUTPUTS_AND_OFFLINE_VIEWER',episodes=32,formal_episodes=25,frames=frames,decisions=decisions,actual_camera_arrays=arrays,unique_encoded_inputs_decoded=len(unique),tracking_boxes=tracking,raw_detection_candidates=detectors,max_ego_center_error_m=max_center,
                viewer=read(OUT/'viewer_acceptance.json'),detection_and_tracking_layers_all_cases=True,actual_browser_layout='NOT_PERFORMED',source_archive=read(ROOT/'gpu_archive_acceptance.json'))
    for p in [ROOT/'gpu_local_acceptance.json',OUT/'gpu_local_acceptance.json']:p.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_archive','viewer']}))


if __name__=='__main__':main()
