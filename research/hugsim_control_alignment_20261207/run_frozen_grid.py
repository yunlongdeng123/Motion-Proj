"""One frozen neural plan per state; deterministic iLQR budget; CPU-only ablation."""
import argparse,concurrent.futures,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from alignment import ROOT,VARIANTS,solve_frozen


def work(args):
    sample,variant=args;t=time.perf_counter()
    out=solve_frozen(sample,variant)
    return dict(id=sample['id'],case=sample['case'],step=sample['step'],scene=sample['scene'],renderer=sample['renderer'],formal=sample['formal'],control=sample['control'],cpu_seconds=time.perf_counter()-t,**out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    samples=json.loads((ROOT/'samples.json').read_text(encoding='utf-8'))
    if args.smoke:samples=[samples[i] for i in [0,len(samples)//2,len(samples)-1]]
    name='frozen_smoke' if args.smoke else 'frozen_grid'
    target=ROOT/(name+'.jsonl');start=time.perf_counter();done=[]
    # Numerical libraries do not create additional BLAS thread pools per process.
    os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool,target.open('w',encoding='utf-8',newline='\n') as f:
        for result in pool.map(work,[(s,v) for s in samples for v in VARIANTS]):
            assert np.isfinite(result['final_cost'])
            f.write(json.dumps(result,allow_nan=False)+'\n');f.flush();done.append(result)
            if len(done)%50==0:print(json.dumps(dict(completed=len(done),total=len(samples)*len(VARIANTS),seconds=time.perf_counter()-start)),flush=True)
    summary=dict(status='CPU_FIXED_PLAN_COMPLETE',states=len(samples),solves=len(done),seconds=time.perf_counter()-start,workers=args.workers,
        max_iterations=100,wall_time_budget=None,new_neural_forwards=0,new_rendering_calls=0,source_samples_sha256=hashlib.sha256((ROOT/'samples.json').read_bytes()).hexdigest(),
        variants={},classification='CPU frozen neural plan and native kinematic rollout; not new neural closed-loop episodes')
    for variant in VARIANTS:
        rows=[d for d in done if d['variant']==variant];tracking=np.array([d['fixed_plan_tracking_error_0p5_m'] for d in rows]);plant=np.array([d['plant_prediction_error_0p5_m'] for d in rows])
        summary['variants'][variant]=dict(count=len(rows),tracking_mean_m=float(tracking.mean()),tracking_median_m=float(np.median(tracking)),tracking_p90_m=float(np.quantile(tracking,.9)),plant_mean_m=float(plant.mean()),plant_max_m=float(plant.max()),cpu_mean_seconds=float(np.mean([d['cpu_seconds'] for d in rows])))
    (ROOT/(name+'_summary.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
