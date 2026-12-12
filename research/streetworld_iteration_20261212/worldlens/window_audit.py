"""Score horizon sensitivity and inspect short-segment progress saturation."""
from arena import *
import sys
def inspect(path,n):
    d=read(path);states=d['states']
    xy=np.array([[q['ego'][k] for k in ['x','y']] for q in states])
    ref=np.array(d['route_xy']);saturated=0
    def length(p):return np.sum(np.linalg.norm(np.diff(p,axis=0),axis=1))
    for i in range(len(states)-n):
        planned=xy[i:i+n+1]
        target=np.vstack((planned[0],ref[i+1:i+n+1]))
        assert len(target)==len(planned)
        saturated+=int(max(length(planned),length(target))<5. or length(target)<1e-6)
    result=closed(path,n=n)
    result['automatic_ep_1_count']=saturated
    result['emergency']=any(z['vision'].get('healthy')==False for z in states)
    return result
def main():
    src=Path(sys.argv[1])
    reference=read('closed_'+src.name+'.json')
    result={}
    for k in ['track_guard','track_guard_off','track_guard_open','native_track_guard']:
        by_k={}
        path=src/'cases'/(k+'.json')
        for n in [10,20,30]:
            r=inspect(path,n)
            if n==20:
                q=reference['runs'][k]
                assert r['scores']==q['scores'] and r['rc']==q['rc'] and q['input_sha']==r['input_sha']
            by_k['%ds'%(n//10)]=r
            print(k,n,round(r['ads'],5),r['automatic_ep_1_count'],r['anchors'],round(r['scores']['nc'],5),flush=True)
        result[k]=by_k
    write(W/f'window_{src.name}.json',dict(runs=result,calculator_sha=sha(W/'score_calculator.py')))
if __name__=='__main__':main()
