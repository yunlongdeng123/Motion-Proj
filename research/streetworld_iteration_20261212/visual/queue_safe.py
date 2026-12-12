"""Keep the original probe intact and add only interaction for the two starts."""
from crossing import start_queue
import queue_test as task
task.scenarios=start_queue
base=task.test
def run(cam,seed,kind,policy,dst):
    folder=dst.parent/'queue_safe'
    assert not (folder/f'{seed}_{kind}_{policy}'/'out.json').exists()
    base(cam,seed,kind,policy,folder)
import sys
if __name__=='__main__':
    def main():
        sensor=task.Sensor()
        for f in sensor.rig:f.threads=int(task.os.getenv('TEST_THREADS','2'))
        for arm in sys.argv[1:]:
            seed,kind,method=arm.split('_')
            assert kind in ('go','still','slow')
            print(arm,task.time.ctime(),flush=True)
            run(sensor,int(seed),kind,method,task.ROOT/'queue_test')
    main()
