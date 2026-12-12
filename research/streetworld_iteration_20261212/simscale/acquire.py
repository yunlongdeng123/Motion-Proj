"""Verify the pinned public metadata before any deserialization. Data stays on server."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import zipfile

D=Path('data')
O='OpenDriveLab/OpenScene/resolve/a76f840b65e972bc45e56c2adced897498e9a026/'
S='OpenDriveLab/SimScale/resolve/06a4fc88f48d8c3ac7c16cc1df05f3caab6397ae/SimScale_data/'
assets={
 'mini': (O+'openscene-v1.1/openscene_metadata_mini.tgz',534344190,'c2e08867e062ba916eccd56df191e728d42fb94de854c28f2226eed14cecd8be'),
 'test': (O+'openscene-v1.1/openscene_metadata_test.tgz',476034809,'871ba786da584e03f5151924674ab006e83782f796a979ee5dd144b5c6dca1ab'),
 'scenes': (O+'navsim-v2/navsim_v2.2_navhard_two_stage_scene_pickles.tar.gz',211118643,'a2e429a01e9a93afd9d1f753ed306f469c094292627467182d35fae9fb2ecad7'),
 'pdm': (S+'synthetic_reaction_pdm_v1.0-4/simscale_pdm_v1.0-4_meta_datas.tar.gz',1735941829,'53c76da576d79c282711181ea1ee14ec6eaeb581dae8a16b71b351efa30204d8'),
 'recovery': (S+'synthetic_reaction_recovery_v1.0-4/simscale_recovery_v1.0-4_meta_datas.tar.gz',989434726,'5eb2d543e4aa660689cb6c78fcb411dbf802a4e05bebc5250162dc6f3010744b'),
 'maps': ('https://motional-nuplan.s3.ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip',970997691,'0efaac6b7c603ae6f341021b35059bcc-116'),
}

def asset_path(name):
    return D/('nuplan.zip' if name=='maps' else name+'.tgz')

def checksum(path):
    md5=hashlib.md5()
    sha=hashlib.sha256()
    count=0
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            count+=1
            sha.update(chunk)
            md5.update(hashlib.md5(chunk).digest())
    return sha.hexdigest(),md5.hexdigest()+'-'+str(count)

def prepare(name, args):
    relative,size,checksum_expected=assets[name]
    url=relative if name=='maps' else 'https://huggingface.co/datasets/'+relative
    path=asset_path(name)
    source=path if path.exists() else Path(str(path)+'.part')
    if args.download and not path.exists():
        src=url if not args.mirror else url.replace('huggingface.co/','hf-mirror.com/')
        if args.modelscope and name!='maps':
            repo,resource=relative.split('/resolve/')
            suffix=resource.split('/',1)[1]
            src=f'https://www.modelscope.cn/api/v1/datasets/{repo}/repo?Revision=master&FilePath={suffix}'
        subprocess.run(['aria2c','-d',str(D.resolve()),'-o',source.name,'-c','-k','4M','-x','6','-s','6','--timeout=30',
                        '--file-allocation=none','--connect-timeout=12','--retry-wait=3','-m','12','--auto-file-renaming=false',src],check=True)
    assert not Path(str(source)+'.aria2').exists(),source
    assert source.stat().st_size==size,source
    sha,etag=checksum(source)
    assert (etag if name=='maps' else sha)==checksum_expected,(source,sha,etag)
    if not path.exists():
        source.rename(path)
    receipt=D/(name+'.json')
    if receipt.exists():
        assert json.loads(receipt.read_text())['sha256']==sha
        return
    info=dict(sha256=sha,source=url,byte_count=size,upstream_checksum=checksum_expected)
    if name=='maps':
        with zipfile.ZipFile(path) as z:
            files=[p for p in z.namelist() if p.startswith('nuplan-maps-v1.0/')]
            assert files and all('..' not in Path(p).parts for p in files)
            z.extractall(path=D,members=files)
            info['maps']=sorted(str(p.relative_to(D)) for p in D.rglob('*.gpkg'))
            assert info['maps']
    elif name in ('mini','test','scenes'):
        # Only keep the requested logs, plus native NAVSIM v2 synthetic scene files.
        out=D/('navhard_two_stage/synthetic_scene_pickles' if name=='scenes' else 'navsim_logs/'+name)
        out.mkdir(parents=True,exist_ok=True)
        written=set()
        with tarfile.open(path,'r|gz') as t:
            for entry in t:
                f=Path(entry.name)
                if not entry.isfile() or f.suffix!='.pkl':
                    continue
                if name=='scenes' and f.parent.name=='openscene_meta_datas':
                    continue
                assert f.parent.name==('synthetic_scene_pickles' if name=='scenes' else name),f
                assert f.name not in written
                written.add(f.name)
                dest=out/f.name
                if not dest.exists():
                    with t.extractfile(entry) as src, dest.open('xb') as fo:
                        shutil.copyfileobj(src,fo)
                assert dest.stat().st_size==entry.size,dest
        info['log_count']=len(written)
        assert written
    else:
        info['storage']='Stream compressed metadata directly. No sensor blobs.'
    receipt.write_text(json.dumps(info,indent=2)+'\n')
    print(name,info,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=list(assets))
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--mirror',action='store_true')
    parser.add_argument('--modelscope',action='store_true')
    args=parser.parse_args()
    D.mkdir(exist_ok=True)
    for name in args.names:
        prepare(name,args)
