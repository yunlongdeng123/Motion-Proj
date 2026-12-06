"""Read pickle opcodes only: inspect checkpoint provenance without importing torch."""
import hashlib,json,pickletools,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    weights=ROOT.parent/'closed_loop_hugsim_20261203/weights/uniad_base_e2e_inference.pt'
    with zipfile.ZipFile(weights) as archive:
        data=archive.read(next(n for n in archive.namelist() if n.endswith('/data.pkl')))
        strings=[a for op,a,p in pickletools.genops(data) if op.name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE')]
    config=strings[strings.index('config')+1]
    keys=[s for s in strings if s.startswith('planning_head.') and s.endswith(('.weight','.bias'))]
    adapters=[s for s in keys if '.bev_adapter.' in s]
    assert len(adapters)==12 and 'with_adapter=True' in config
    (ROOT/'sources/checkpoint_config.py').write_text(config,encoding='utf-8')
    receipt=dict(status='CPU_METADATA_AUDITED',checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),bytes=weights.stat().st_size,
        official_asset_url='https://github.com/OpenDriveLab/UniAD/releases/download/v1.0/uniad_base_e2e.pth',
        checkpoint_contains_adapter_parameters=len(adapters),checkpoint_config_with_adapter=True,experiment_name=strings[strings.index('exp_name')+1],
        planning_parameter_names=keys,pristine_sim_readout_cumsum_dim=1,tagged_v1_source_readout_cumsum_dim=2,
        conclusion='Asset release tag alone does not establish trained readout version. Adapter parameters/config match enabled runtime architecture. No missing adapter initialization is indicated. Readout unchanged; capture pre/post head on GPU before deciding.',
        neural_forwards=0)
    (ROOT/'checkpoint_audit.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in receipt.items() if k!='planning_parameter_names'}))


if __name__=='__main__':main()
