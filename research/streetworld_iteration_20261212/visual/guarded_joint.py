"""Same visual protocol and driver style draw with an odometry-based range check."""
import joint
from guardian import QueueDriver
from joint import ROOT,sha,read,write,sys
def main():
    kind,seed,name=sys.argv[1:]
    joint.Driver=QueueDriver
    extras={x:sha(ROOT/x) for x in ['guardian.py','guarded_joint.py']}
    joint.run(kind,int(seed),name)
    for f in ['config.json','sample.json']:
        p=ROOT/name/f;out=read(p)
        out['model']=kind+'_guarded'
        out['code_sha'].update(extras)
        write(p,out)
    write(ROOT/name/'done.json',dict(sample=sha(ROOT/name/'sample.json'),states=sha(ROOT/name/'sample.npz')))
if __name__=='__main__':main()
