"""取回实际渲染的显示文件；浮点诊断和权重另行保留。"""
from pathlib import Path
import argparse,json,zipfile
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
def main(args):
    source=Path(args.source);manifest=source/'render_complete.json'
    assert manifest.is_file(),'render not complete'
    value=json.loads(manifest.read_text());assert value['status']=='NATIVE_RENDER_COMPLETE'
    files=sorted(p for p in source.rglob('*') if p.is_file() and p.suffix in ['.png','.json'])
    dest=ROOT/args.output;assert not dest.exists()
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_STORED) as z:
        for p in files:z.write(p,p.relative_to(source))
    print(json.dumps(dict(package=str(dest),bytes=dest.stat().st_size,display_files=len(files),query_views=len(value['views']))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);main(p.parse_args())
