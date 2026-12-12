"""Score closed-loop executed segments with the stock DriveArena calculator."""
from arena import *
import sys
def evaluate(directory):
    parent=Path(directory)
    assert parent.is_dir() and (parent/'cases').is_dir()
    cases={}
    for path in sorted((parent/'cases').glob('*.json')):
        d=read(path)
        s=d['states']
        assert all(x['t_s']==round(i*.1,1) for i,x in enumerate(s))
        faulty=[x['t_s'] for x in s if x['vision'].get('healthy')==False]
        out=closed(path)
        out.update(fault_injection=bool(faulty),first_nonhealthy_s=min(faulty) if faulty else None,final_gap_m=s[-1].get('lead_gap_m'),terminal_reason=d['reason'])
        cases[path.stem]=out
        print(path.stem, out['scores'],out['ads'],out['terminal_reason'],flush=True)
    summary=dict(dataset=parent.name,code_sha=sha(W/'score_calculator.py'),score_adapter_sha=sha(W/'arena.py'),mask_sha=sha(ROAD),runs=cases)
    write(W/('closed_'+parent.name+'.json'),summary)
if __name__=='__main__':
    for directory in sys.argv[1:]:evaluate(directory)
