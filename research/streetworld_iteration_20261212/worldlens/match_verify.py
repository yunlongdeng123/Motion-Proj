from inputs import *
from statistics import mean
def main():
    folder=W/'match1';summary=read(W/'matched_summary.json')
    ref=read(folder/'blank.json')
    expected=hashlib.sha256(bytes(1600*900*3*3)).hexdigest()
    assert len(ref)==81 and set(r['bgr'] for r in ref)=={expected}
    out={'blank_bgr':expected,'n':len(ref),'pairs':{}}
    for kind in ('native','recam'):
        other=read(folder/(kind+'.json'))
        assert len(other)==len(ref)
        assert all([a['ts'],a['speed'],a['phase'],a['raw']]==[b['ts'],b['speed'],b['phase'],b['raw']] for a,b in zip(ref,other))
        d=[mean(math.dist(u,v) for u,v in zip(a['plan'][:2],b['plan'][:2])) for a,b in zip(ref,other)]
        assert abs(mean(d)-summary[kind+'_vs_blank']['one_s_m'])<1e-12
        out['pairs'][kind]=dict(mean_m=mean(d),phase_means_m=[mean(d[i::5]) for i in range(5)],n_exceeding_pair=sum(x>y for x,y in zip(d,summary['first_second_each'])))
    write(W/'blank_check.json',out);print(out)
if __name__=='__main__':main()
