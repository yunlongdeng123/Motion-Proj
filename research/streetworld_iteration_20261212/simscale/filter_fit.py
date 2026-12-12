"""Additional development experiment. Only synthetic TRAIN labels may be filtered."""
import argparse
from pathlib import Path
import numpy as np
import learn
from prepare import emit,sha

base=learn.pools
def training_only():
    db=base()
    counts={}
    for name in ('pdm','recovery'):
        z=db[name]
        idx=np.flatnonzero(z['split']=='train')
        x=z['x'][idx]
        target=z['y'][idx]
        # Favor synthetic supervision where the causal initial dynamics provide
        # enough information for a history-only model. Leave all evaluation sets intact.
        t=.5*np.arange(1,9)
        v=np.maximum(x[:,-1,3,None],0)
        a=x[:,-1,5,None].clip(-3,2)
        omega=(-2*x[:,-2,2:3]).clip(-.45,.45)
        speed=np.maximum(0,v+a*(1-np.exp(-t)))
        heading=omega*(1.5-1.5*np.exp(-t/1.5))
        pred=np.cumsum(.5*speed[:,:,None]*np.stack((np.cos(heading),np.sin(heading)),axis=2),axis=1)
        dev=np.linalg.norm(pred-target[:,:,:2],axis=-1).mean(axis=1)
        keep=(dev<2.)
        assert np.isfinite(dev).all() and keep.sum()>960
        z['split'][idx[~keep]]='exclude'
        counts[name]=int(keep.sum())
    print('synthetic train available',counts,flush=True)
    return db

if __name__=='__main__':
    learn.pools=training_only
    parser=argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--arms',default='real,both,light')
    parser.add_argument('--seeds',default=','.join(map(str,learn.SEEDS)))
    parser.add_argument('--check',action='store_true')
    opts=parser.parse_args()
    learn.train(opts)
    emit(Path(opts.out)/'version.json',dict(source=sha(__file__),training=sha('learn.py'),model='Planner'))
