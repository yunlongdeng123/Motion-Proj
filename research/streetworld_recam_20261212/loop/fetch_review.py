"""Windows review transfer. Only known small review assets are accepted."""
import subprocess,sys,hashlib,json,re
from pathlib import Path
run,expected=sys.argv[1:]
assert re.fullmatch('r[0-9]+',run)
root=f'/root/autodl-tmp/_wsjob/streetworld_recam_20261212/loop/{run}/review'
out=Path('D:/worldsim_artifacts/streetworld_recam_20261212')/run
out.mkdir(exist_ok=True,parents=True)
subprocess.run(['scp',f'wm-vgpu-1011:{root}/sha.json',str(out)],check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(out/'sha.json')==expected
rows=json.loads((out/'sha.json').read_text())
assert sum(v['bytes'] for v in rows.values())<48*1024*1024
cmd=[]
for file,info in rows.items():
    assert re.fullmatch(r'(recam|yield|brake|blind|oracle|native)-[0-8]\.webp|paired\.mp4|(labels|scenes|gpu|diagnostic)\.json',file)
    if not (out/file).exists() or sha(out/file)!=info['sha256']:
        cmd.append(f'get "{root}/{file}" "{(out/file).as_posix()}"')
if cmd:subprocess.run(['sftp','-q','-b','-','wm-vgpu-1011'],input=('\n'.join(cmd)+'\n').encode(),stdout=subprocess.DEVNULL,check=True)
for file,info in rows.items():
    assert sha(out/file)==info['sha256'] and (out/file).stat().st_size==info['bytes']
print(run,expected,len(rows),sum(v['bytes'] for v in rows.values()))
