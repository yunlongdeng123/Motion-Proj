"""Launch immutable code snapshots; retain PID, command, source SHA and logs."""
import argparse,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
from align_common import ROOT,CODE,write,sha,power_policy
def launch(name,python,script,args,*,wait=False):
    folder=ROOT/'executed'/name;folder.mkdir(parents=True,exist_ok=False);dst=folder/'code';dst.mkdir()
    for p in CODE.glob('*.py'):shutil.copyfile(p,dst/p.name)
    manifest={p.name:sha(p) for p in dst.glob('*.py')};write(folder/'source.json',manifest);command=[str(python),'-Bu',str(dst/script),*map(str,args)];environment=os.environ.copy();environment.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_HOME='/usr/local/cuda-11.8');log=(folder/'console.log').open('w');process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);receipt=dict(name=name,pid=process.pid,command=command,started_unix=time.time(),code_sha256=manifest,power_policy=power_policy());write(folder/'launch.json',receipt)
    if wait:
        code=process.wait();receipt.update(returncode=code,finished_unix=time.time());write(folder/'result.json',receipt)
        if code:raise subprocess.CalledProcessError(code,command)
    return process.pid
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--python',required=True);p.add_argument('--script',required=True);p.add_argument('--wait',action='store_true');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args();args=a.args[1:] if a.args[:1]==['--'] else a.args;print(launch(a.name,a.python,a.script,args,wait=a.wait),flush=True)
if __name__=='__main__':main()
