"""Score rendered removals and an independently reconstructed road with unchanged detector/driver settings."""
from holdout import *
from media import export
def run():
    detector=Sensors();folder=ROOT.parent/'negative_render/corrected'
    old=read(ROOT/'holdout.json')
    for p,h in read(ROOT/'admission_lock.json')['sha'].items():assert sha(ROOT/p)==h
    out={}
    for name in ('recam','brake','yield'):
        path=folder/name
        row=evaluate_deletion(detector,name,path)
        assert row['positive']==old['cases'][name]['positive']
        out[name]=row
    def frames():
        for j in range(101,151):
            pos=cv2.imread(str(HERE/f'r2/frames/recam/raw{j:03}.png'))
            off=cv2.imread(str(ROOT/f'live01/recam/{j:03}_absent.png'))
            repaired=cv2.imread(str(folder/f'recam/{j:03}_absent.png'))
            assert sha(folder/f'recam/{j:03}_absent.png')==out['recam']['rows'][j-101]['sha']
            yield np.hstack([v[:,832:] for v in (pos,off,repaired)])
    mov=export(ROOT,ROOT/'media_live01','road',frames())
    write(ROOT/'roadcheck.json',dict(cases=out,video=mov,src=sha(ROOT/'holdout.json'),script=sha(__file__)))
if __name__=='__main__':run()
