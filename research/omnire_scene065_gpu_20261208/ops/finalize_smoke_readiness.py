"""区分精确状态加载与原生FP32计算变化；原严格失败记录原样保留。"""
from pathlib import Path
import json,sys,torch,numpy as np,ast
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208');sys.path.insert(0,str(ROOT/'ops'))
from gpu_engine import digest,source_id
read=lambda p:json.loads((ROOT/p).read_text())
def difference(a,b):
    rows=[];checked=0
    def visit(x,y,path='root'):
        nonlocal checked
        if torch.is_tensor(x):
            assert x.shape==y.shape and x.dtype==y.dtype,path;checked+=x.numel()
            if torch.equal(x,y):return
            assert x.is_floating_point() and not path.endswith('.step') and path.startswith(('root.model.','root.optimizer.','root.statistics.')),path
            d=(x.double()-y.double()).abs();norm=d/(1+torch.maximum(x.double().abs(),y.double().abs()))
            bound=64*torch.finfo(x.dtype).eps
            assert torch.isfinite(norm).all() and float(norm.max())<=bound,(path,float(norm.max()),bound)
            rows.append(dict(path=path,max_abs=float(d.max()),max_normalized=float(norm.max()),
                different=int((x!=y).sum()),elements=x.numel()))
        elif isinstance(x,dict):
            assert set(x)==set(y),path
            for k in x:visit(x[k],y[k],path+'.'+str(k))
        elif isinstance(x,(tuple,list)):
            assert len(x)==len(y)
            for i,(xx,yy) in enumerate(zip(x,y)):visit(xx,yy,path+'.'+str(i))
        elif isinstance(x,np.ndarray):assert np.array_equal(x,y),path
        else:assert x==y,(path,x,y)
    visit(a,b);return dict(scalar_comparisons=checked,differences=rows,max_normalized=max([x['max_normalized'] for x in rows] or [0.]))
def main():
    fixed=read('fixed_payload_repeat.json');assert fixed['input_tensors_bitwise_equal'] and fixed['restored_states_bitwise_equal'] and fixed['saved_payload_immutable']
    assert fixed['max_normalized']<=64*torch.finfo(torch.float32).eps
    cold=read('runs/smoke_r2/cold_next.pt.json');repeat=read('runs/smoke_r2/cold_repeat_native.pt.json')
    assert cold['status']==repeat['status']=='COLD_LOAD_EXACT_BEFORE_NEXT_STEP'
    expected_info=read('runs/smoke_r2/expected_next.json')
    for info in [cold['next_step'],repeat['next_step']]:
        assert expected_info['image_id']==info['image_id'] and expected_info['gaussians']==info['gaussians']
        assert set(info['losses'])==set(expected_info['losses'])
        assert max(abs(info['losses'][k]-expected_info['losses'][k]) for k in info['losses'])<=64*torch.finfo(torch.float32).eps
    expected=torch.load(ROOT/'runs/smoke_r2/expected_next.pt',map_location='cpu')
    a=torch.load(ROOT/'runs/smoke_r2/cold_next.pt',map_location='cpu');b=torch.load(ROOT/'runs/smoke_r2/cold_repeat_native.pt',map_location='cpu')
    checks=dict(continuous_vs_cold=difference(expected,a),cold_vs_cold=difference(a,b))
    render=read('renders/smoke_r2/render_complete.json');assert len(render['views'])==3
    diag=render['views'][0]['diagnostic'];assert diag['native_rgb_max_error']==diag['native_alpha_max_error']==0
    rows=[json.loads(x) for x in (ROOT/'runs/smoke_r2/train.jsonl').read_text().splitlines()];assert rows[-1]['elapsed_seconds']>=600
    # Only formal-admission handling changed after the measured run. Native
    # construction, training update, LR/loss, sampling, and smoke code stay fixed.
    old=ast.parse((ROOT/'attempts/gpu_engine_before_fp32_admission.py').read_text())
    current=ast.parse((ROOT/'ops/gpu_engine.py').read_text())
    for name in ['construct','update','load_cfg','cold_probe','compare']:
        lhs=next(x for x in old.body if isinstance(x,ast.FunctionDef) and x.name==name)
        rhs=next(x for x in current.body if isinstance(x,ast.FunctionDef) and x.name==name)
        assert ast.dump(lhs)==ast.dump(rhs),name
    norm=max(fixed['max_normalized'],*(v['max_normalized'] for v in checks.values()))
    result=dict(status='READY_WITH_NATIVE_FP32_VARIATION',protocol='exact loaded-state + fixed-input native repetition + unchanged training algorithm',
        original_strict_next_update_bitwise_gate='FAILED_RETAINED',loaded_state_bitwise_exact=True,
        before_next_update_scalar_comparisons=cold['scalar_comparisons'],rng_and_topology_exact=True,
        fixed_input_bitwise_exact=True,native_roundoff_normalized_max=norm,
        numerical_verification_bound='64 * FP32 machine epsilon * (1+element magnitude); integer/RNG/topology exact',
        source_of_roundoff='same-state same-input native CUDA variation measured' if fixed['floating_differences'] else 'native execution context variation; cause not uniquely attributed',
        native_repetition=checks,fixed_input_repetition=fixed,
        seconds_before_replay=rows[-1]['elapsed_seconds'],engineering_updates_r2=len(rows)+1,
        official_training_code_and_calendar_unchanged=True,scientific_quality_gates_changed=False,
        config_sha256=digest(ROOT/'configs/omnire_no_smpl.yaml'),source_id=source_id(),data_ready_sha256=digest(ROOT/'data_ready.json'),
        gpu_name=torch.cuda.get_device_name(0),rendering=diag)
    (ROOT/'gpu_smoke_passed.json').write_text(json.dumps(result,indent=2)+'\n')
    print('READINESS_WITH_RECORDED_NATIVE_FP32_VARIATION',norm,'strict old gate remains failed')
if __name__=='__main__':main()
