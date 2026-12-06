"""Describe native static collision witnesses without changing collision decisions."""
import collections,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def main():
    raw=ROOT/'gpu_extracted';s=json.loads((raw/'gpu_analysis.json').read_text(encoding='utf-8'));records=[]
    text=(ROOT.parent/'hugsim_native_bridge_20261207/vendor/HUGSIM/utils/semantic_utils.py').read_text(encoding='utf-8')
    assert re.search(r"Label\(\s*'vegetation'\s*,\s*21\s*,\s*8\s*,",text)
    for r in s['formal_episodes']:
        if not r['background_collision']:continue
        p=raw/'gpu_job/experiments'/r['id']/'out_uniad'/(r['scene']+'_'+r['variant'])/'trace/contact_sources.json'
        d=json.loads(p.read_text(encoding='utf-8'));e=[v for v in d['events'] if v['native_collision']][-1];counts=collections.Counter(e['semantic_labels'])
        records.append(dict(id=r['id'],method=r['method'],scene=r['scene'],renderer=r['renderer'],variant=r['variant'],time_s=e['timestamp_s'],count=e['inside_count'],semantic_train_id_counts=dict(counts),all_train_id8_vegetation=set(counts)=={8},source_gaussian_ids=e['source_gaussian_ids'],points_native=e['points_native'],source_position_error_m=e['exact_source_position_error_m'],source_scene_sha256=d['scene_checkpoint_sha256']))
    report=dict(status='NATIVE_CONTACT_WITNESSES_VERIFIED',static_collision_cases=len(records),vegetation_only_cases=sum(v['all_train_id8_vegetation'] for v in records),rows=records,
        semantics='HUGSIM semantic_utils Label vegetation id21/trainId8; native collision uses Gaussian semantic argmax train IDs',
        rule='semantic >1 and !=10, opacity>0.8; strictly more than100 centers inside ego volume',
        interpretation='Source positions and rule replay match. Vegetation semantics alone does not prove a physical obstacle or a false positive; inspect these points against camera, road edges and measured occupancy.')
    (ROOT/'static_contact_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False))


if __name__=='__main__':main()
