"""Autoregressive simulator primitives. The only scene input is a past-only dictionary."""
import numpy as np

N, T, DT = 32, 80, .1


def angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def initial(d):
    """Estimate motion from valid observations. No interpolation across missing history."""
    times = np.asarray(d["time"])
    assert len(times) == 11
    init = []
    for t in d["tracks"]:
        seq = t["states"]
        assert len(seq) == 11 and seq[-1] is not None
        start = 10
        while start and seq[start-1] is not None:
            start -= 1
        obs = np.array(seq[start:])
        dt = times[start:] - times[-1]
        last = obs[-1]
        yaw = last[3]
        u = np.array([np.cos(yaw), np.sin(yaw)])
        v = last[4:6]
        speed = np.linalg.norm(v)
        a, w = 0., 0.
        ped = t["kind"] == 2
        if len(obs) >= 3:
            j = -min(len(obs), 6)
            vel = (last[:2]-obs[j, :2]) / -dt[j]
            v = .55 * v + .45 * vel
            speed = np.linalg.norm(v)
            w = angle(yaw-obs[j, 3]) / -dt[j]
            if len(obs) >= 7:
                fit = np.polyfit(dt, (obs[:, :2]-last[:2]) @ u, 2)
                a = np.clip(2*fit[0], -4, 3)
            if np.linalg.norm(last[:2]-obs[0, :2]) / -dt[0] < (.13 if ped else .21):
                speed = 0.
        # Pedestrian translation is more reliable than its annotated box heading.
        move = np.arctan2(v[1], v[0])
        slip = angle(move - yaw) if ped else 0.
        limit = {1: 40., 2: 4., 3: 14.}.get(t["kind"], 8.)
        speed = min(limit, speed) if speed > (.12 if ped else .25) else 0.
        init.append([*last[:4],speed,a if speed else 0.,np.clip(w,-.6,.6),slip])
    return np.array(init)


def random_streams(seed, token, ego, n):
    """Disjoint PCG64 streams per joint rollout and per population, reused for paired comparisons."""
    r = np.empty((N, n, 8 + 3*T))
    for i in range(N):
        for pop, mask in enumerate((np.arange(n) == ego, np.arange(n) != ego)):
            rng = np.random.default_rng(np.random.SeedSequence([seed, token, i, pop]))
            r[i, mask, :] = rng.standard_normal((mask.sum(), r.shape[-1]))
    return r


class Kinematic:
    def __init__(self, d, seed, token):
        self.ids = np.asarray([x["id"] for x in d["tracks"]])
        self.ego = int(np.flatnonzero(self.ids == d["sdc"])[0])
        self.dims = np.asarray([x["dims"] for x in d["tracks"]])
        self.types = np.asarray([x["kind"] for x in d["tracks"]])
        self.car, self.ped = self.types == 1, self.types == 2
        self.start = initial(d)
        self.r = random_streams(seed, token, self.ego, len(self.ids))
        self.v0 = self.start[:,4]
        self.a0 = self.start[:,5]
        self.w0 = self.start[:,6]
        self.slip = self.start[:,7]
        self.moving = self.v0 > 0

    def init(self):
        # x, y, z, yaw, scalar speed, acceleration, yaw rate, cumulative path distance
        x = np.broadcast_to(self.start, (N, *self.start.shape)).copy()
        x[..., 7] = 0.
        return x

    def controls(self, x, t):
        # No interaction. Constant-speed/heading prior with temporally correlated innovations.
        noise = self.r[:, :, 8+3*t:11+3*t]
        v = x[:,:,4]
        dv = np.where(self.ped, .2, 1.) * (.55*self.r[:,:,0] + .16*noise[:,:,0])
        accel = .76*x[:,:,5] + .24*(.55*(self.v0-v) + dv)
        turn = .86*x[:,:,6] + np.where(self.ped, .021, .005)*noise[:,:,1]
        return np.where(self.moving, accel, 0.), np.where(self.moving, turn, 0.)

    def advance(self, x, t, intervene=False):
        # All controls read x(t). Only once both populations are complete is x(t+1) formed.
        a,w = self.controls(x,t)
        if intervene and 15 <= t < 30:
            a[:,self.ego] = -5.5
        v = np.maximum(x[:,:,4]+DT*a, 0.)
        ds = .5 * DT * (v+x[:,:,4])
        w = np.where(ds>0, w, 0.)
        heading = x[:,:,3] + .5 * DT*w + self.slip
        y = x.copy()
        y[:,:,0] += ds*np.cos(heading)
        y[:,:,1] += ds*np.sin(heading)
        y[:,:,3] = angle(x[:,:,3]+DT*w)
        y[:,:,4] = v
        y[:,:,5] = (v-x[:,:,4])/DT
        y[:,:,6] = w
        y[:,:,7] += ds
        return y
