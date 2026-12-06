"""Bundle only this task's code/evidence; verify member bytes and original source pins."""
import ast,hashlib,json,shutil,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parents[1]/'deliverables/research/hugsim_control_alignment_20261207'


def main():
    sources=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
    for row in sources['files']:assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
    files=[]
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ['.py','.js','.html','.md','.json','.jsonl']:files.append(p)
    for directory in ['frozen_hugsim','sources','gpu_job']:
        files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files=sorted(set(files));files=[p for p in files if p.name not in ['package_receipt.json','delivery_complete.json','publication_manifest.json','git_receipt.json']]
    members={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=json.dumps(dict(files=members),indent=2).encode('utf-8')
    target=OUT/'source_bundle.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,digest in members.items():
            data=(ROOT/name).read_bytes();assert hashlib.sha256(data).hexdigest()==digest
            info=zipfile.ZipInfo(name,date_time=(2026,12,7,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,data)
        info=zipfile.ZipInfo('BUNDLE_MANIFEST.json',date_time=(2026,12,7,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;archive.writestr(info,manifest)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name,digest in members.items():assert hashlib.sha256(archive.read(name)).hexdigest()==digest,name
    receipt=dict(status='LOCAL_BUNDLE_VERIFIED',members=len(members),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),pinned_sources_verified=len(sources['files']),remote_uploaded=False)
    for p in [ROOT/'package_receipt.json',OUT/'package_receipt.json']:p.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))


if __name__=='__main__':main()
