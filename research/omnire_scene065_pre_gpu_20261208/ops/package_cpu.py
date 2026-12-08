"""CPU可恢复资产包，包含配置/来源/日志，不包含训练数据复制或新权重。"""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_pre_gpu_20261208')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def main():
    sources=[]
    for folder in ['ops','configs','records','attempts']:
        sources.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    sources.extend(ROOT/name for name in ['contract.json','query_packets.json','cpu_data_audit.json','cpu_loader_audit.json',
        'cpu_contract_audit.json','environment_cpu.json','reference_audit.json','data_ready.json'])
    sources.extend((ROOT/'data/processed/validation/065/instances').glob('*.json'))
    sources.extend((ROOT/'archives').glob('drivestudio*.tar.gz'))
    sources.extend(ROOT.glob('*.log'))
    sources.extend(ROOT/'publication'/name for name in ['README.md','index.html'])
    files=sorted(set(sources));assert all(p.is_file() for p in files)
    manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p)) for p in files]
    zip_path=ROOT/'archives/cpu_preparation_bundle.zip';assert not zip_path.exists()
    with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for row in manifest:z.write(ROOT/row['path'],row['path'])
        z.writestr('bundle_manifest.json',json.dumps(manifest,indent=2)+'\n')
    receipt=dict(status='CPU_PREPARATION_ARCHIVED',path=str(zip_path),bytes=zip_path.stat().st_size,sha256=digest(zip_path),files=len(files),
        dataset_storage=str(ROOT/'data/processed/validation/065'),
        dataset_manifest='records/data_manifest.json',raw_record=json.loads((ROOT/'data_ready.json').read_text()),
        no_training_weights=True,no_auto_gpu_controller=True)
    (ROOT/'cpu_bundle.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)
if __name__=='__main__':main()
