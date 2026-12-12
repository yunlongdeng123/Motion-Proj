"""Execute an independent condition from the locked gate in a separate staging folder.
The serial verifier reads receipts before it skips completed trials. No simultaneous writers.
"""
from cpu_live import *
def run(key):
    assert key in ['live_native17','live_native_guard17'] and not torch.cuda.is_available()
    final=ROOT/key;stage=ROOT/'parallel'/key
    assert not final.exists() and not stage.is_symlink()
    stage.parent.mkdir(exist_ok=True)
    gate=read(ROOT/'online_gate.json')
    assert gate['seconds']>=600 and gate['validator'] and gate['replay']==40
    h=WOS/'inputs/local065.json';asset=verify()
    sensor=Sensor()
    m=Adaptive(read(h),113,int(sha(h)[:8],16))
    result=sensor.smoke(m)
    cfg=dict(engine='cpu_avx512_s1_35k',calibration=sensor.cal,code=identities(),history=sha(h),assets=asset,probe=result)
    assert cfg==gate['config']
    batch=Batch(sensor,17,'native','guard' in key,stage)
    print('verified',key,time.ctime(),flush=True)
    row=batch.run()
    assert row['replayed_triplets']==40 and row['unique_float32']==32 and identities()==gate['config']['code']
    assert not final.exists()
    write(stage/'parallel.json',dict(gate=sha(ROOT/'online_gate.json'),wrapper=sha(__file__),
        state=sha(stage/'sample.npz'),events=sha(stage/'events.json'),sample=sha(stage/'sample.json'),render_threads=sensor.rig[0].threads))
    stage.rename(final)
    print('completed',key,sensor.calls,time.ctime(),flush=True)
if __name__=='__main__':run(sys.argv[1])
