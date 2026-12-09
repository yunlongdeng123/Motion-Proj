"""Build the verified calibrated ray cache, freeze it, then queue the GPU run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from prepare_workspace import ROOT,SOURCE


def state(phase,**fields):
    value={'phase':phase,'pid':os.getpid(),'power_actions':0,'updated_unix':time.time(),**fields}
    temporary=ROOT/'state.launch.tmp'
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(ROOT/'state.json')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rays',type=Path,required=True)
    parser.add_argument('--extract-pid',type=int,required=True)
    args=parser.parse_args()
    try:
        state('BUILDING_CACHE',subphase='CALIBRATED_TOP_FIRST_RETURN',source=str(args.rays))
        while not (args.rays/'inventory.json').is_file():
            try:
                command=Path(f'/proc/{args.extract_pid}/cmdline').read_bytes()
            except FileNotFoundError as error:
                raise RuntimeError('TOP extraction ended before a verified inventory.') from error
            if b'extract_top_rays.py' not in command:
                raise RuntimeError('TOP extractor identity no longer matches.')
            time.sleep(5)
        raw_receipt=json.loads((args.rays/'inventory.json').read_text())
        if len(raw_receipt['frames'])!=160 or raw_receipt['heldout_frame_payloads_skipped']!=39:
            raise RuntimeError('Unexpected raw ray coverage')
        state('BUILDING_CACHE',subphase='MULTI_SCAN_VOXEL_CONFIRMATION')
        with (ROOT/'logs/build_top_cache.log').open('xb') as log:
            subprocess.run(['nice','-n','8',sys.executable,'-u',str(ROOT/'ops/build_top_cache.py'),
                '--rays',str(args.rays),'--camera-cache',str(SOURCE/'cache'),
                '--transform',str(SOURCE/'inputs/transform_matrix.txt'),
                '--output',str(ROOT/'free_space_cache'),'--work',str(ROOT/'top_work')],
                check=True,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env={
                    **os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        cache=json.loads((ROOT/'free_space_cache/inventory.json').read_text())
        assert cache['nonempty_frames']>=140 and cache['total_retained']>=20000
        state('CACHE_READY',training_frames=cache['nonempty_frames'],samples=cache['total_retained'])
        subprocess.run([sys.executable,str(ROOT/'ops/seal.py')],check=True,cwd=ROOT)
        os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'ops/run_queue.py'),'--attempt','r1'])
    except BaseException as error:
        state('REQUIRES_RECOVERY',error=repr(error))
        traceback.print_exc()
        raise


if __name__=='__main__':
    main()
