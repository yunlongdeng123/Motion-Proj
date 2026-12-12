"""Second implementation, with causal motion residuals added before the same trainer."""
import argparse
from pathlib import Path
import sys
import torch
import learn
from prepare import sha,emit,read

class HistoryPlanner(learn.Planner):
    def __init__(self):
        super().__init__()
        self.net[0]=torch.nn.Linear(28+15,64)

    def residuals(self,x):
        px,py,psi,vx,vy,ax,ay=x.unbind(-1)
        delta=lambda v:v[:,1:]-v[:,:-1]
        avg=lambda v:.5*(v[:,1:]+v[:,:-1])
        dx,dy=2*delta(px),2*delta(py)
        c,s=torch.cos(avg(psi)),torch.sin(avg(psi))
        omega=2*delta(psi)
        residual=torch.stack([(c*dx+s*dy-avg(vx))/.1,(-s*dx+c*dy-avg(vy))/.05,
                              (2*delta(vx)-avg(ax))/.15,(2*delta(vy)+avg(vx)*omega-avg(ay))/.2,
                              omega/.1],dim=-1)
        return torch.asinh(residual.flatten(1))

    def forward(self,x):
        z=torch.cat((torch.clamp(x/self.scales,-6.,6.).flatten(1),self.residuals(x)),dim=1)
        raw=self.net(z).view(-1,8,2)
        accel=5*torch.tanh(raw[:,:,0])
        v0=x[:,-1:,3].clamp(0,40)
        v=(v0+.5*torch.cumsum(accel,dim=1)).clamp(0,40)
        mid=.5*(v+torch.cat((v0,v[:,:-1]),dim=1))
        omega=.5*torch.tanh(raw[:,:,1])*torch.clamp(mid/3,max=1.)
        yaw=.5*torch.cumsum(omega,dim=1)
        heading=yaw-.25*omega
        dx=.5*mid*torch.cos(heading)
        dy=.5*mid*torch.sin(heading)
        return torch.stack([dx.cumsum(1),dy.cumsum(1),yaw],dim=-1)

def select_history_network():
    # The model factory belongs to this experiment. Upstream classes are unchanged.
    learn.Planner=HistoryPlanner

def main():
    select_history_network()
    args=argparse.ArgumentParser()
    args.add_argument('out')
    args.add_argument('--arms',default=','.join(learn.ARMS))
    args.add_argument('--seeds',default=','.join(map(str,learn.SEEDS)))
    args.add_argument('--check',action='store_true')
    opts=args.parse_args()
    learn.train(opts)
    emit(Path(opts.out)/'version.json',dict(source=sha(__file__),training=sha('learn.py'),model='HistoryPlanner'))

if __name__=='__main__':
    main()
