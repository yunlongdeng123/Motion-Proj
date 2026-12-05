"""按内容复用本地已归档资产，只传缺失文件；不改变生成输入。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib,zipfile,shutil
from common import *

WORK=WS/'_remote/S1_fixed_reference_108_complete_20261205'
CACHE=WORK/'cache';BLOBS=CACHE/'blobs'

def inventory():
    script=f'''from pathlib import Path
import json,hashlib
r=Path({REMOTE!r});cp=r/'evidence/prefetch_hash_cache.json';cache=json.loads(cp.read_text()) if cp.exists() else {{}};rows=[]
for name in ['code','run/assets','run/groups/A/04_composite','run/groups/C','run/groups/N','run/exports/C','run/exports/N','query','smoke/groups/C','smoke_replay/groups/C']:
 for p in (r/name).rglob('*'):
  if not p.is_file() or p.suffix in ['.tmp','.pyc'] or '__pycache__' in p.parts:continue
  st=p.stat();key=f'{{st.st_dev}}:{{st.st_ino}}:{{st.st_size}}:{{st.st_mtime_ns}}'
  if key not in cache:cache[key]=hashlib.sha256(p.read_bytes()).hexdigest()
  rows.append(dict(path='replay/'+p.relative_to(r).as_posix(),bytes=st.st_size,sha256=cache[key]))
cp.parent.mkdir(exist_ok=True);cp.write_text(json.dumps(cache));print(json.dumps(rows))'''
    return json.loads(ssh(script))

def local_sources(rows):
    CACHE.mkdir(parents=True,exist_ok=True);BLOBS.mkdir(exist_ok=True)
    wanted={x['sha256'] for x in rows};sizes={x['bytes'] for x in rows}
    result={h:str(BLOBS/h) for h in wanted if (BLOBS/h).exists()}
    table=CACHE/'source_stat_cache.json';cache=read(table) if table.exists() else {}
    roots=[WS/'_remote/S1_history_dual57_20261205/raw',LOCAL/'native_frames',LOCAL/'frames',LOCAL/'smoke_review']
    for root in roots:
        for p in root.rglob('*'):
            if not p.is_file():continue
            st=p.stat()
            if st.st_size not in sizes or p.suffix in ['.zip','.tar','.gz','.tmp']:continue
            key=f'{p.resolve()}:{st.st_size}:{st.st_mtime_ns}'
            if key not in cache:cache[key]=sha(p)
            h=cache[key]
            if h in wanted and h not in result:result[h]=str(p.resolve())
    write(table,cache);return result

def take_missing(rows,sources):
    byhash={x['sha256']:x for x in rows if x['sha256'] not in sources}
    if not byhash:return sources
    request=CACHE/'request.json';write(request,list(byhash.values()))
    subprocess.run(['scp',str(request),'wm-vgpu-1011:'+REMOTE+'/evidence/content_request.json'],check=True)
    script=f'''from pathlib import Path
import json,zipfile,hashlib,time
r=Path({REMOTE!r});rows=json.loads((r/'evidence/content_request.json').read_text());folder=r/f'evidence/content_{{time.time_ns()}}';folder.mkdir();chunks=[];batch=[];size=0
def flush():
 global batch,size
 if not batch:return
 p=folder/f'part_{{len(chunks):03d}}.zip'
 with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:
  for x in batch:
   source=(r/x['path'].removeprefix('replay/')).resolve();assert source.is_relative_to(r.resolve());assert source.stat().st_size==x['bytes'];z.write(source,x['sha256'])
 chunks.append(dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),members=batch));batch=[];size=0
for x in rows:
 if size and size+x['bytes']>64*1024*1024:flush()
 batch.append(x);size+=x['bytes']
flush();print(json.dumps(chunks))'''
    chunks=json.loads(ssh(script));folder=CACHE/'transfers'/Path(chunks[0]['path']).parent.name;folder.mkdir(parents=True)
    def download(chunk):
        target=folder/Path(chunk['path']).name
        subprocess.run(['scp','wm-vgpu-1011:'+chunk['path'],str(target)],check=True)
        assert sha(target)==chunk['sha256']
        with zipfile.ZipFile(target) as z:
            assert set(z.namelist())=={x['sha256'] for x in chunk['members']}
            for x in chunk['members']:
                data=z.read(x['sha256']);assert len(data)==x['bytes'] and hashlib.sha256(data).hexdigest()==x['sha256']
                p=BLOBS/x['sha256']
                if p.exists():assert sha(p)==x['sha256']
                else:
                    temp=p.with_suffix(f'.{os.getpid()}.tmp');temp.write_bytes(data);temp.replace(p)
        return chunk
    with ThreadPoolExecutor(max_workers=4) as pool:done=list(pool.map(download,chunks))
    for h in byhash:sources[h]=str(BLOBS/h)
    write(CACHE/'last_transfer.json',dict(unique_files=len(byhash),bytes=sum(x['bytes'] for x in done),chunks=len(done),receipt=done))
    return sources

def synchronize(rows):
    sources=local_sources(rows);sources=take_missing(rows,sources);write(CACHE/'source_map.json',sources);return sources

def reconstruct(rows,receipt,target):
    sources=synchronize(rows);assert receipt['archive_format']=='deterministic_stored_fixed_date'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_STORED) as z:
        for row in rows:
            p=Path(sources[row['sha256']]);assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
            info=zipfile.ZipInfo(row['path'],(2026,12,5,0,0,0));info.create_system=3;info.external_attr=0o100644<<16;info.file_size=row['bytes']
            with p.open('rb') as src,z.open(info,'w') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
        info=zipfile.ZipInfo('file_manifest.json',(2026,12,5,0,0,0));info.create_system=3;info.external_attr=0o100644<<16
        z.writestr(info,json.dumps(rows,ensure_ascii=False,indent=2).encode('utf-8'))
    assert sha(target)==receipt['sha256'] and target.stat().st_size==receipt['bytes']
    write(CACHE/'reconstruction.json',dict(passed=True,files=len(rows),archive_sha256=receipt['sha256'],both_archives_identical=True))
