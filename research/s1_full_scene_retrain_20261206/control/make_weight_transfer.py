"""Exact full-state recovery plus compact inference fields and the executed loader."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import tarfile

ROOT=Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')
sys.path.insert(0,str(ROOT/'ops'))
from fs_common import sha,write,load


def main():
    source=ROOT/'formal_added5k/complete_added_005000.pt'
    inference=ROOT/'weights/added5k_inference.pt.gz'
    out=ROOT/'transfer/weights_added5k';out.mkdir(parents=True,exist_ok=False)
    compressed=out/'complete_added_005000.pt.gz'
    raw_hash=hashlib.sha256()
    with source.open('rb') as f,compressed.open('wb') as target:
        with gzip.GzipFile(filename='',fileobj=target,mode='wb',compresslevel=1,mtime=0) as z:
            for block in iter(lambda:f.read(8<<20),b''):
                raw_hash.update(block);z.write(block)
    assert raw_hash.hexdigest()==load(str(source)+'.json')['sha256']
    entries=[(compressed,'weights/complete_added_005000.pt.gz'),(Path(str(source)+'.json'),'weights/complete_added_005000.pt.json'),
        (inference,'weights/added5k_inference.pt.gz'),(Path(str(inference)+'.json'),'weights/added5k_inference.pt.gz.json')]
    for p in (ROOT/'ops').glob('*.py'):entries.append((p,'recovery/ops/'+p.name))
    for name in ['plan.json','gpu_commands.json','data/viewpoint_packets.json','prepared/ready.json','prepared/views.json','prepared/split.json','prepared/supports.npz']:
        entries.append((ROOT/name,'recovery/'+name))
    for name in ['render_full_scene.py','check_render_api.py','export_inference_cpu.py']:
        entries.append((ROOT/'control'/name,'recovery/control/'+name))
    readme=out/'RESTORE.txt'
    readme.write_text('''S1 三摄完整场景 · 新增5K权重

1. 完整恢复：解压 complete_added_005000.pt.gz 为原名 complete_added_005000.pt，流式SHA必须匹配旁边的.json；保留全部Adam、采样器、RNG和正式步数。
2. 精简推理：added5k_inference.pt.gz不含Adam，已通过24组原生图像重放、独立0.037秒时钟、删/移A9及恢复测试。
3. 运行依赖：原AutoDL目录 /root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206；需要原S1父模型f2473563...82c428、原场景输入和DrivingEditor CUDA环境。不是独立无需父模型的渲染器。
4. recovery/保存GPU执行版源码、prepared支撑和合同。原字节代码/ready.json用于严格恢复；不要用Git行尾归一化副本直接替换。
5. JSONL入口 control/render_full_scene.py --checkpoint weights/added5k_inference.pt.gz --output 新目录。相机为OpenCV camera-to-world，K为去畸变像素标定，time_s为从首个Waymo帧开始的物理秒。支持source/map world、delete_actor_id、translation.delta_source_m、外部actor_poses。
6. 输出RGB、alpha、期望光学深度(m)、方差(m²)、owner alpha*T和alpha>=0.95可靠掩码。human_verdict保持null，模型是否升级基线由完整5K门限判断。
''',encoding='utf-8')
    entries.append((readme,'recovery/RESTORE.txt'))
    rows=[dict(path=dest,sha256=sha(p),bytes=p.stat().st_size) for p,dest in entries]
    write(out/'manifest.json',dict(kind='weights_added5k',files=rows,full_uncompressed_sha256=raw_hash.hexdigest()))
    archive=out/'payload.tar'
    with tarfile.open(archive,'w') as t:
        for src,dest in entries:t.add(src,arcname=dest,recursive=False)
        t.add(out/'manifest.json',arcname='transfer_manifests/weights_added5k.json')
    chunks=[]
    with archive.open('rb') as f:
        i=0
        while True:
            b=f.read(16<<20)
            if not b:break
            p=out/f'part_{i:03}.bin';p.write_bytes(b);chunks.append(dict(name=p.name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()));i+=1
    receipt=dict(status='READY',kind='weights_added5k',archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),files=len(rows),chunks=chunks,
        full_uncompressed_sha256=raw_hash.hexdigest())
    write(out/'receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='chunks'}))


if __name__=='__main__':main()
