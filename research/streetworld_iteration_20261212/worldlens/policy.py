from inputs import *
import sys,torch
for n,v in [('float',float),('int',int),('bool',bool),('complex',complex),('object',object)]:
    if n not in np.__dict__:setattr(np,n,v)
torch.set_num_threads(2)
assert torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.get_device_properties(0).total_memory)
sys.path[:0]=[str(REPO),str(REPO/'tools/closeloop')]
def load():
    # Keep official UniAD_SIM construction unchanged; omit FIFO and obsolete display.
    audit=read(W/'audit.json')['hashes']
    for name,path in [('model',CKPT),('config',REPO/'projects/configs/stage2_e2e/base_e2e.py'),('runner',REPO/'tools/closeloop/e2e.py'),('parser',REPO/'tools/closeloop/dataparser.py'),('data',W/'inputs.py')]:
        assert sha(path)==audit[name]
    f=REPO/'tools/closeloop/e2e.py'
    src=f.read_text().split('    os.makedirs(args.output')[0]
    src='\n'.join(line for line in src.splitlines() if not ('visualizer import' in line))
    src+='\n    return model, cameras, img_norm_cfg, history, parse_raw\n'
    argv=sys.argv
    sys.argv=[str(f),'projects/configs/stage2_e2e/base_e2e.py',str(CKPT),'--launcher','none','--eval','bbox','--tmpdir','tmp','--output',str(W/'tmp')]
    ctx=dict(__file__=str(f),__name__='worldlens_policy')
    exec(compile(src,str(f)+'[constructor]','exec'),ctx)
    runner=ctx['main']()
    sys.argv=argv
    return runner
class Planner:
    def __init__(self):
        self.model,self.cams,self.norm,self.history,self.parse=load()
        self.ds=Dataset()
        self.count=0
    @torch.no_grad()
    def run(self,i,token,method,images=None,pose=None,speed=None,rate=None):
        info=self.ds.fields(i,pose)
        if speed is not None:info.update(ego_velo=speed,steer_rate=-rate)
        if images is None:images=self.ds.images(i,method)
        # BGR, matching mmcv pipeline with to_rgb=False.
        data=self.parse(({'rgb':images},info),self.cams,self.norm,self.history)
        processed=data.pop('raw_imgs')
        meta=data['img_metas'][0][0];meta['scene_token']=token
        meta['can_bus'][-1]=math.degrees(-info['ego_rot'][1])
        T=np.linalg.inv(self.ds.T[0]@L2E)@(self.ds.T[i] if pose is None else pose)@L2E
        for field,val in [('l2g_t',T[:3,3]),('l2g_r_mat',T[:3,:3].T)]:data[field]=data[field].new_tensor(val.copy())
        before=hashlib.sha256(b''.join(x.tobytes() for x in processed[:3])).hexdigest()
        row=self.model(return_loss=False,rescale=True,**data)[0]
        plan=row['planning']['result_planning']['sdc_traj'][0].detach().cpu().numpy()
        assert plan.shape==(6,2) and np.isfinite(plan).all(),plan
        self.count+=1
        return dict(raw=i,plan=plan,bgr=before,method=method,phase=i%5,ts=info['timestamp'],speed=info['ego_velo'])
def compare(a,b):
    return np.max(np.abs(np.array([r['plan'] for r in a])-np.array([r['plan'] for r in b])))
def main():
    dest=W/sys.argv[1];dest.mkdir()
    t=time.monotonic();pl=Planner()
    def play(method,phase,n=40,token='formal'):
        rows=[]
        for raw in list(range(phase,199,5))[:n]:
            rows.append(pl.run(raw,f'{token}-{method}-{phase}',method))
            if len(rows)%10==0:print(method,phase,raw,pl.count,round(time.monotonic()-t,1),flush=True)
        return rows
    if 'test' in sys.argv:
        eng=play('actual',0,5,'cold')
        write(dest/'smoke.json',eng)
        probe=play('recam',1,3,'probe')
        error=compare(eng,play('actual',0,5,'replay'))
        assert error<1e-5,error
        write(dest/'smoke_ok.json',dict(n=pl.count,error=error,reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
    for method in sys.argv[2:]:
        if method=='test':continue
        rows=[]
        for ph in range(5):
            subset=play(method,ph)
            write(dest/f'{method}_phase{ph}.json',subset)
            rows.extend(subset)
        ordered=sorted(rows,key=lambda x:x['raw'])
        assert [r['raw'] for r in ordered]==list(range(199))
        write(dest/f'{method}.json',ordered)
        write(dest/'status.json',dict(completed=method,n=pl.count,elapsed=time.monotonic()-t,reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
    print('DONE',read(dest/'status.json'),flush=True)
if __name__=='__main__':main()
