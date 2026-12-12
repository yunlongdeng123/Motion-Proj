"""Stochastic turn continuation and access-road hypotheses from 1 s of observations."""
import numpy as np

from adaptive import Adaptive
from dynamics import angle, N


def edge_opening(edges, origin, forward, side, lane_xy, reach):
    """Find parallel road boundaries enclosing a side road absent from the lane graph.

    Coordinates are projections along the departing lane and toward its side opening.
    Intersections are geometric, independent of map vertices' sampling frequency.
    """
    if not edges:
        return None
    a = np.concatenate([np.asarray(e)[:-1] for e in edges]) - origin
    b = np.concatenate([np.asarray(e)[1:] for e in edges]) - origin
    xa, xb, ya, yb = a @ forward, b @ forward, a @ side, b @ side
    windows = []
    for depth in (10., 12., 14.):
        cross = (ya < depth) != (yb < depth)
        t = (depth - ya[cross]) / (yb[cross] - ya[cross])
        xs = np.sort(xa[cross] + t*(xb[cross] - xa[cross]))
        windows.append([(lo, hi) for lo,hi in zip(xs[:-1],xs[1:])
                        if 5.5 <= hi-lo <= 16 and lo > 6 and .5*(lo+hi) < reach])
    for left,right in windows[0]:
        if not all(any(max(abs(left-l),abs(right-h)) < 1.5 for l,h in row) for row in windows[1:]):
            continue
        mid = .5*(left+right)
        # No central divider or curb across the channel and no lane covering the exit.
        if np.any((abs(xa-mid) < 2.5) & (ya > 0.) & (ya < 14.)):
            continue
        q = lane_xy - origin
        if np.any((abs(q @ forward-mid) < .5*(right-left)) & (q @ side > 10.) & (q @ side < 15.)):
            continue
        return float(mid), float(right-left)
    return None


def arc(distance, radius):
    theta = distance / radius
    return np.stack([radius*np.sin(theta), radius*(1-np.cos(theta))], axis=-1)


class Maneuver(Adaptive):
    """Use the same dynamics, noise streams and joint-state IDM as Adaptive."""
    def __init__(self, d, seed, token, model, edges):
        super().__init__(d,seed,token)
        self.gates = []
        self.special = {}
        lane_xy = np.concatenate([np.asarray(l["points"])[:,:2] for l in d["lanes"] if l["kind"] in (1,2)])
        grid = .5*np.arange(self.routes.shape[1])[None,:]
        for i in np.flatnonzero(self.follow & (self.v0 > 1.5) & (abs(self.w0) > .12)):
            z = self.start[i]
            hist = d["tracks"][i]["states"][-6:]
            if any(v is None for v in hist):
                continue
            dyaw = angle(np.diff(np.array(hist)[:,3]))
            if np.sum(np.sign(dyaw)==np.sign(self.w0[i])) < 4:
                continue
            speed, sign = self.v0[i], np.sign(self.w0[i])
            # Estimate the outgoing road direction over the 10-25 m preview.
            u = self.routes[i,50]-self.routes[i,20]
            u /= max(1e-8,np.linalg.norm(u))
            left = np.array([-u[1],u[0]])
            side = -sign*left
            target = angle(np.arctan2(u[1],u[0])-z[3])*sign
            if not .12 < target < 1.50:
                continue
            r = speed / abs(self.w0[i])
            opening = edge_opening(edges,z[:2],u,side,lane_xy,min(38.,6.5*speed))
            info = dict(id=int(self.ids[i]), omega=float(self.w0[i]), speed=float(speed),
                        a=float(self.a0[i]), turn_deg=float(np.rad2deg(target)),
                        lane_offset_m=float(np.dot(z[:2]-self.routes[i,0],left)),
                        lateral_velocity_mps=float(np.dot(hist[-1][4:6],left)),
                        portal=opening, alternate=0)
            self.gates.append(info)
            if model == "access" and (opening is None or self.red[i] < opening[0]):
                continue
            # Allocate half the draws to a second maneuver. No seed or object look-up.
            selected = np.argsort(self.r[:,i,7])[:N//2]
            radius = r*np.exp(.08*np.clip(self.r[selected,i,10],-2.,2.))[:,None]
            phase = np.minimum(grid, target*radius)
            start_dir = np.array([np.cos(z[3]),np.sin(z[3])])
            normal = sign*np.array([-start_dir[1],start_dir[0]])
            points = z[:2]+arc(phase,radius) @ np.stack([start_dir,normal])
            residual = np.maximum(0.,grid-target*radius)
            if model=="access":
                mid,width = opening
                # Right-hand traffic. The right of the eventual heading is -sign*u.
                center = mid-sign*.16*width
                available = center-radius*np.sin(target)
                comfort = np.maximum(1.25,1.65+.15*self.r[selected,i,13,None])
                next_r = np.minimum(available, np.maximum(5., speed**2/comfort))
                if np.min(next_r)<max(4.,speed**2/3.6):
                    continue
                straight = np.minimum(residual,available-next_r)
                left_arc = residual-straight
                tau = np.minimum(left_arc, .5*np.pi*next_r)
                points += straight[:,:,None]*u + arc(tau,next_r) @ np.stack([u,side])
                points += np.maximum(0.,left_arc-tau)[:,:,None]*side
                # Speed should reduce when approaching a second sharp turn.
                cap = np.minimum(speed+np.minimum(0.,self.a0[i]), np.sqrt(comfort[:,0]*next_r[:,0]))
                self.desired[selected,i] = np.minimum(self.desired[selected,i], np.maximum(1.5,cap))
            else:
                points += residual[:,:,None]*u
            info["alternate"] = int(len(selected))
            self.special[i] = (selected,points)

    def point(self,s):
        result = super().point(s)
        for i,(selected,points) in self.special.items():
            idx = np.clip(2*s[selected,i],0.,points.shape[1]-1.01)
            j = idx.astype(int)
            row = np.arange(len(selected))
            result[selected,i] = points[row,j]+(idx-j)[:,None]*(points[row,j+1]-points[row,j])
        return result
