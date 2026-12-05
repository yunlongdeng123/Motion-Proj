"""Validate exact restored state and a real independently replayed next CUDA update."""
import argparse,json
from align_common import ROOT,write
def main():
    p=argparse.ArgumentParser();p.add_argument('--original',required=True);p.add_argument('--replay',required=True);p.add_argument('--kind',choices=['hugsim','geometry'],required=True);p.add_argument('--output',required=True);a=p.parse_args();original=ROOT/a.original;replay=ROOT/a.replay
    ref=json.loads((original/'boundary_next_step.json').read_text());row=json.loads((replay/'next_step.json').read_text());difference=abs(ref['loss']-row['loss']);assert ref['step']==row['step'] and difference<=1e-6,(difference,ref,row)
    if a.kind=='hugsim':assert ref['camera']==row['camera'];receipt=json.loads((replay/'restore.json').read_text())
    else:assert ref['raw']==row['raw'] and ref['camera']==row['camera'];receipt=json.loads((replay/'exact_restore.json').read_text())
    write(ROOT/a.output,dict(status='PASSED',next_loss_abs=difference,reference_step=ref['step'],replayed_step=row['step'],full_state=receipt));print('RESTORE_ACCEPTED',a.kind,difference,flush=True)
if __name__=='__main__':main()
