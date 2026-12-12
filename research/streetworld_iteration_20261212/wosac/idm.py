"""Lane-guided longitudinal interactions based on past observations only."""
import numpy as np

from dynamics import Kinematic, angle, DT


def paths(d, initial):
    # Match each observed pose to an aligned lane. Traverse static lane exits favouring
    # continuous heading. No per-agent future route or turn label is available.
    grid = np.arange(0., 400.5, .5)
    lanes = {l["id"]:np.asarray(l["points"]) for l in d["lanes"] if l["kind"] in (1,2)}
    meta = {l["id"]:l for l in d["lanes"]}
    points = np.concatenate(list(lanes.values()))
    tangents = np.concatenate([np.gradient(p[:,:2], axis=0) for p in lanes.values()])
    tangent_yaw = np.arctan2(tangents[:,1],tangents[:,0])
    indices = np.concatenate([np.stack([np.full(len(p),lid),np.arange(len(p))],axis=-1)
                              for lid,p in lanes.items()])
    stops = {lane:np.array([x,y]) for lane,state,x,y in d["signals"] if state in (1,4)}
    routes, matched, limits, red = [], [], [], []
    for state in initial:
        pos, yaw = state[:2], state[3]
        delta = points[:,:2] - pos
        err = angle(tangent_yaw-yaw)
        cost = (delta**2).sum(-1) + 12.*err**2
        best = int(np.argmin(cost))
        lid, idx = indices[best]
        ok = np.linalg.norm(delta[best]) < 2.3 and abs(err[best]) < .78
        matched.append(ok)
        limits.append(meta[lid]["speed_mph"]*.44704 or 13.4)
        seen = set()
        segments, lights = [], []
        for _ in range(14):
            seen.add(lid)
            if lid in stops:
                lights.append(stops[lid])
            poly = lanes[lid]
            segments.append(poly[idx:,:2])
            u = poly[-1,:2] - poly[-min(5,len(poly)),:2]
            tail = np.arctan2(u[1],u[0])
            exits = []
            for nxt in meta[lid]["exits"]:
                if nxt in seen or nxt not in lanes:
                    continue
                lane = lanes[nxt]
                v = lane[min(7,len(lane)-1),:2] - lane[0,:2]
                dyaw = angle(np.arctan2(v[1],v[0])-tail)
                gap = np.linalg.norm(lane[0,:2]-poly[-1,:2])
                exits.append((abs(dyaw)+.15*gap,nxt))
            if not exits:
                break
            _, lid = min(exits)
            idx = 0
        line = np.concatenate(segments)
        line = np.vstack([line, line[-1]+430.*np.array([np.cos(tail),np.sin(tail)])])
        s = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        route = np.stack([np.interp(grid,s,v) for v in line.T],axis=1)
        routes.append(route)
        blocked = 1e4
        for stop in lights:
            ds = np.linalg.norm(route-stop, axis=1)
            if ds.min()<1.5:
                blocked=min(blocked,grid[ds.argmin()])
        red.append(blocked)
    return tuple(map(np.asarray,(routes,matched,limits,red)))


class IDM(Kinematic):
    """Stochastic car following and lane guidance. One fixed policy across all 32 draws."""
    def __init__(self, d, seed, token):
        super().__init__(d,seed,token)
        self.routes,self.matched,self.limits,self.red = paths(d,self.start)
        self.follow = self.matched & self.car
        self.i = np.arange(len(self.ids))[None,:]
        self.len = self.dims[:,0]
        self.width = self.dims[:,1]
        self.headway = np.clip(1.38+.24*self.r[:,:,0], .8, 2.1)
        self.clearance = np.clip(2.1+.45*self.r[:,:,1], 1.1, 3.5)
        self.amax = np.clip(1.8+.32*self.r[:,:,2], 1.1, 2.7)
        self.comfort = np.clip(2.6+.5*self.r[:,:,3], 1.5, 4.)
        self.desired = np.maximum(1.,self.v0*(1.07 + .08*self.r[:,:,4]))
        self.desired = np.where(self.follow, np.minimum(self.desired, self.limits*1.05),self.desired)
        self.lane_bias = .12*self.r[:,:,5]

    def lead(self,x):
        # Every observer uses previous joint state. Project oriented neighbour boxes
        # into its heading frame, gate the longitudinal corridor, choose nearest bumper.
        yaw = x[:,:,3]
        forward = np.cos(yaw)[:,:,None]
        left = np.sin(yaw)[:,:,None]
        dx = x[:,None,:,0]-x[:,:,None,0]
        dy = x[:,None,:,1]-x[:,:,None,1]
        long = dx*forward+dy*left
        side = np.abs(dy*forward-dx*left)
        delta = yaw[:,None,:]-yaw[:,:,None]
        ca,sa = np.abs(np.cos(delta)),np.abs(np.sin(delta))
        span = .5*(self.width[None,:,None] + self.width*ca + self.len*sa)
        extent = .5*(self.len[None,:,None] + self.len*ca + self.width*sa)
        legal = (long>.2) & (side < span+.10) & (long < 100.) & (np.abs(x[:,None,:,2]-x[:,:,None,2])<2.5)
        distances = np.where(legal, long-extent, 1e4)
        k = np.argmin(distances,axis=2)
        gap = np.take_along_axis(distances,k[:,:,None],axis=2)[:,:,0]
        speed = np.take_along_axis(x[:,:,4],k,axis=1)
        speed *= np.maximum(0.,np.cos(np.take_along_axis(yaw,k,axis=1)-yaw))
        to_stop = self.red-x[:,:,7]-.5*self.len
        red = self.follow & (to_stop<gap) & (to_stop>-2.)
        return np.where(red,to_stop,gap),np.where(red,0.,speed)

    def point(self,s):
        index = np.clip(2*s,0,799.99)
        j = index.astype(int)
        return self.routes[self.i,j] + (index-j)[:,:,None]*(self.routes[self.i,j+1]-self.routes[self.i,j])

    def steering(self,x,t):
        v,yaw,ds = x[:,:,4],x[:,:,3],x[:,:,7]
        aim = np.clip(3.2+.65*v, 3.3, 15.)
        target = self.point(ds+aim)
        diff = target-x[:,:,:2]
        cross = diff[:,:,1]*np.cos(yaw)-diff[:,:,0]*np.sin(yaw)+self.lane_bias
        curvature = 2.*cross / np.maximum((diff**2).sum(-1),4.)
        maxyaw = np.minimum(.68, 4./np.maximum(1.,v))
        cmd = np.clip(curvature*v,-maxyaw,maxyaw)
        cmd = np.where(self.follow,cmd,self.w0*np.exp(-t*DT/1.15))
        eps = self.r[:,:,9+3*t]
        w = .67*x[:,:,6] + .33*cmd + np.where(self.ped,.018,.003)*eps
        return np.where(self.moving,w,0.)

    def longitudinal(self,x,t,gap,lead_v):
        v = x[:,:,4]
        closing = np.maximum(0.,v-lead_v)
        safe = self.clearance + self.headway*v + v*closing/(2.*np.sqrt(self.amax*self.comfort))
        free = 1.-(v/self.desired)**4
        a = self.amax*(free-(safe/np.maximum(.25,gap))**2)
        return np.clip(a,-6.5,3.)

    def controls(self,x,t):
        gap,lead_v = self.lead(x)
        a = self.longitudinal(x,t,gap,lead_v)
        innovation = self.r[:,:,8+3*t]
        a = np.where(self.car,a,1.1*(self.v0-x[:,:,4]))
        a = .60*x[:,:,5]+.40*a+np.where(self.ped,.056,.055)*innovation
        return np.where(self.moving,a,0.),self.steering(x,t)
