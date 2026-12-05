"""Freeze only changed publication files for a verifiable local live mirror."""
import hashlib,io,json,sys,tarfile,time,uuid
from pathlib import Path
from align_common import ROOT,write,sha

def main():
    client=json.load(sys.stdin).get('manifest',{});pub=ROOT/'publication';raw=(pub/'manifest.json').read_bytes();manifest=json.loads(raw);changed=[k for k,v in manifest.items() if client.get(k)!=v['sha256']];folder=ROOT/'report_deltas'/uuid.uuid4().hex;folder.mkdir(parents=True);path=folder/'payload.tar.gz';state=None
    with tarfile.open(path,'w:gz',compresslevel=1) as tar:
        for key in changed:
            source=(pub/key).resolve();source.relative_to(pub.resolve());data=source.read_bytes();assert hashlib.sha256(data).hexdigest()==manifest[key]['sha256'],'publication changed while snapshotting; retry'
            info=tarfile.TarInfo(key);info.size=len(data);tar.addfile(info,io.BytesIO(data))
            if key=='data.json':state=json.loads(data)
        info=tarfile.TarInfo('manifest.json');info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
    if state is None:
        data=(pub/'data.json').read_bytes();assert hashlib.sha256(data).hexdigest()==manifest['data.json']['sha256'];state=json.loads(data)
    q=state['queue'];receipt=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,files_changed=len(changed),files=len(manifest),status='FINAL' if q['status'].startswith('COMPLETE') and q.get('phase')=='REMOTE_COMPLETE' else 'LIVE',queue_status=q['status'],updated_unix=state['updated_unix'],power_policy=q.get('power_policy','KEEP_ON'));write(folder/'receipt.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
