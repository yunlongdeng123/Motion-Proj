"""Recompute the one-second action metric independently of NumPy reductions."""
import json,math,hashlib,sys,statistics,itertools
from pathlib import Path
def load(p):
    return json.loads(Path(p).read_bytes())
def plancheck(root,srcs,start,n):
    stream={s:load(Path(root)/(s+'.json')) for s in srcs}
    vid={s:[r['bgr'] for r in records] for s,records in stream.items()}
    A=stream[srcs[0]]
    result=dict(input_sha256={},traces={},crosscheck_abs_max=0.,n=n,common_motion=True)
    for s,B in stream.items():
        assert len(A)==len(B)==n
        for i,(a,b) in enumerate(zip(A,B)):
            assert a['raw']==b['raw']==i+start and a['phase']==b['phase']==(i+start)%5
            assert (a['ts'],a['speed'])==(b['ts'],b['speed'])
            assert b['method']==s and len(b['plan'])==6 and len(b['bgr'])==64
        if s!=srcs[0]:assert all(h!=g for h,g in zip(vid[srcs[0]],vid[s]))
        result['input_sha256'][s]=hashlib.sha256(''.join(vid[s]).encode()).hexdigest()
        if n==199:
            assert sorted(itertools.chain.from_iterable(load(Path(root)/(s+'_phase'+str(i)+'.json')) for i in range(5)),key=lambda x:x['raw'])==B
            old=load(Path(root)/'evaluation.json')['results'][s]['paired']['per_frame_1s']
        else:
            if s==srcs[0]:continue
            old=load(Path(root)/'matched_summary.json')['first_second_each']
        e=[sum(math.dist(x,y) for x,y in zip(a['plan'][:2],b['plan'][:2]))/2 for a,b in zip(A,B)]
        result['crosscheck_abs_max']=max(result['crosscheck_abs_max'],max(abs(x-y) for x,y in zip(e,old)))
        reports={}
        for label,select in [('all',lambda i: True),('exclude_first',lambda i:i>0),('moving',lambda i:A[i]['speed']>=1),('slow',lambda i:A[i]['speed']<1),('no_first_per_phase',lambda i:i>=5)]:
            E=[d for i,d in enumerate(e) if select(i)]
            if E:reports[label]=dict(n=len(E),mean_m=statistics.mean(E),median_m=statistics.median(E),peak_m=max(E))
        result['traces'][s]=reports
    assert result['crosscheck_abs_max']<1e-10
    Path('check_'+root+'.json').write_text(json.dumps(result,indent=2))
    print(root,result['crosscheck_abs_max'],[(s,[(k,round(v['mean_m'],5),v['n']) for k,v in r.items() if k in ('moving','slow','all')]) for s,r in result['traces'].items()])
if __name__=='__main__':
    root=sys.argv[1]
    if root.startswith('match'):plancheck(root,['native','recam'],70,81)
    else:plancheck(root,['actual','s1','recam','guard','mix'],0,199)
