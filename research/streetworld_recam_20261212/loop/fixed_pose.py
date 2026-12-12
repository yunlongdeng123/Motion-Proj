"""Cold restore 35K. Re-render native observations at the exact states visited with ReCam."""
from online import *
import hashlib
def key(m):return sorted(m['matches'])
def main(dest):
    bind_detector();dest.mkdir(exist_ok=False)
    cases=read('r2/cases/recam.json')
    with (R/'queue/gpu.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        observed=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
        assert int(observed.split(',')[-1])>24000
        w=World();cam=NativeSensors(w,dest)
        try:
            items=[];evidence=[]
            for s in cases['states']:
                raw=s['raw'];allcars={o['id']:o for o in s['agents']}
                actors={k:allcars[k] for k in s['controlled']}
                native,info=cam.observe(raw,s['ego'],s['ref_ego'],actors,w.log[raw],'native')
                rgb=cv2.imread(f'r2/frames/recam/raw{raw:03d}.png')
                assert rgbsha(rgb)==s['rgb_sha']
                # Worker used BGR buffer hashes for the native target. Check each channel order explicitly.
                exact=[hashlib.sha256(im.tobytes()).hexdigest()==v['native_rgb_sha'] for im,v in zip(np.hsplit(native,3),s['vision']['views'])]
                rec=s['vision']
                assert all(exact), (raw,exact)
                assert [a['controlled_pixels'] for a in info['views']]==[b['controlled_pixels'] for b in rec['views']]
                def assoc(m):return {k:[round(float(z[0]),6),int(z[-1])] for k,z in m['matches'].items()}
                row=dict(raw=raw,identical_base=exact,recam=assoc(rec),native=assoc(info),
                         raw_mae=[float(cv2.absdiff(a,b).mean()) for a,b in zip(np.hsplit(native,3),np.hsplit(rgb,3))])
                if 'A3' in key(info) and 'A3' not in key(rec) and (not evidence or raw>=evidence[-1]+8) and len(evidence)<3:
                    assert cv2.imwrite(str(dest/f'compare_{raw:03d}.webp'),np.vstack([native[:,416:],rgb[:,416:]]),[cv2.IMWRITE_WEBP_QUALITY,92])
                    evidence.append(raw)
                items.append(row)
                if raw%10==0:print(raw,len(items),flush=True)
            agg={tag:dict(native=sum(tag in r['native'] for r in items),recam=sum(tag in r['recam'] for r in items),
                     lost=[r['raw'] for r in items if tag in r['native'] and tag not in r['recam']],
                     gained=[r['raw'] for r in items if tag not in r['native'] and tag in r['recam']]) for tag in ['A9','A3']}
            write(dest/'matched.json',dict(controlled_states=len(items),same_native_views=3*len(items),source=sha('r2/cases/recam.json'),detector=cam.model_hash,
                    calls=cam.stats[-1]['calls'],matches=agg,examples={str(i):sha(dest/f'compare_{i:03d}.webp') for i in evidence},frames=items))
            print(agg,flush=True)
        finally:cam.close()
if __name__=='__main__':main(Path(sys.argv[1]))
