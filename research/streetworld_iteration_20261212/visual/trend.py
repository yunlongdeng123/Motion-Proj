"""Reject discontinuous width jumps before leaving the odometry bound.
The test is based solely on the last eight filtered RGB range measurements.
"""
from copy import deepcopy
from release import Release
from guardian import QueueDriver
class Trend(Release):
    def act(self,speed,yaw,detections,healthy=True):
        active=self.active
        previous=deepcopy(self.__dict__) if not active else None
        output=super().act(speed,yaw,detections,healthy)
        if active or not self.active:return output
        z=self.samples
        increases=[max(0.,y-x) for x,y in zip(z,z[1:])]
        if sum(d>.04 for d in increases)>=3 and max(increases)<.60*sum(increases):
            return output
        # Preserve the new samples for the next test, reverting the attempted range increase.
        self.__dict__.update(previous);self.samples=z
        return QueueDriver.act(self,speed,yaw,detections,healthy)
if __name__=='__main__':
    from fusion import *
    import queue_test as q
    q.mod['trend']=Trend;q.scenarios=start_queue;q.Bridge=Visibility
    sensor=SurfaceSensor()
    for f in sensor.rig:f.threads=4
    dst=ROOT/'trend'
    for item in sys.argv[1:]:
        seed,kind=item.split('_')
        assert kind in ('still','go','slow')
        folder=dst/f'{item}_trend'
        assert not (folder/'out.json').exists()
        print('run',item,time.ctime(),flush=True)
        q.test(Observer(sensor,'surface'),int(seed),kind,'trend',dst)
        write(folder/'provenance.json',dict(code=sha(__file__),inputs=sources(),summary=sha(folder/'out.json')))
