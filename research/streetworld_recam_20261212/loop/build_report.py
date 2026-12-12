from pathlib import Path
import json,shutil,hashlib
HERE=Path(__file__).resolve().parent
P=HERE.parent
REPORT=HERE.parents[2]/'deliverables/research/StreetWorld_ReCam_scene065_20261212'
D=REPORT/'media'
def get(p):return json.loads(p.read_text(encoding='utf-8'))
runs={}
for r in ['r3','r2']:
    src=D/r
    if not (src/'sha.json').exists():continue
    for name,v in get(src/'sha.json').items():
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==v['sha256']
    d=get(src/'diagnostic.json')
    val=P/'eval'/r
    official=get(P/'official'/f'loop_metrics_{r}.json')
    wl,wa,sim=[get(val/f)['cases'] for f in ['worldlens_loop.json','wosac_2025_features.json','summary.json']]
    labels=get(src/'labels.json')['cases']
    for k,v in d['summary'].items():
        sw=official['cases'][k]
        assert sw['sha256']==v['case_sha']==wl[k]['case_sha256']==sim[k]['case_sha256']==labels[k]['sha']
        w=wa[k]['actors']['ego']
        v.update(sw=sw['metrics'],acm=wl[k]['mean']['acm'],tji=wl[k]['mean']['tji_score'],ttc=w['min_following_ttc_s'],dist=w['min_signed_distance_m'],
            comfort=sim[k]['simscale_comfort']['full']['passed_count'],mean_xy=sim[k]['closed_loop_ref_xy']['mean_error_m'])
    d.update(scenes=get(src/'scenes.json'),boxes=sum(x['boxes'] for x in labels.values()))
    if (src/'gpu.json').exists():d['gpu']=get(src/'gpu.json')
    if r=='r2' and (D/'matched/matched.json').exists():
        m=get(D/'matched/matched.json')
        assert m['source']==d['summary']['recam']['case_sha']
        for k,v in m['examples'].items():
            assert hashlib.sha256((D/f'matched/compare_{int(k):03}.webp').read_bytes()).hexdigest()==v
        d['matched']=m
    runs[r]=d
(REPORT/'data.js').write_text('window.RUNS='+json.dumps(runs,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
for f in ['index.html','view.js','theme.css']:shutil.copy2(HERE/f,REPORT/f)
checks=REPORT/'checks';checks.mkdir(exist_ok=True)
for f in ['official/summary.json','official/loop_metrics_r3.json','official/loop_metrics_r2.json','eval/worldlens_camera.json']+[f'eval/{r}/{q}.json' for r in runs for q in ['summary','worldlens_loop','wosac_2025_features','eligibility']]:
    if (P/f).is_file():shutil.copy2(P/f,checks/f.replace('/','_'))
print('ready',list(runs))
for r in runs:
    shutil.copy2(P/f'official/verify_{r}.json',checks/f'verify_{r}.json')
    shutil.copy2(P/f'eval/{r}/attribution.json',checks/f'attribution_{r}.json')
for name in ['gates','matched']:
    shutil.copy2(P/f'eval/r2/{name}.json',checks/f'{name}.json')
