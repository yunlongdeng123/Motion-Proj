"""Export immutable 40K fields, configuration audit and execution receipts."""
from pathlib import Path
import collections
import hashlib
import io
import json
import subprocess
import zipfile

import numpy as np
from omegaconf import OmegaConf

ROOT = Path('/root/autodl-tmp/_wsjob/OmniRe_scene065_gpu_20261208')
RUN = ROOT / 'runs/formal_resume_25k_to_40k_20261208'
VENDOR = ROOT / 'vendor/drivestudio'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1048576), b''):
            h.update(block)
    return h.hexdigest()


def differences(a, b, key=''):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for name in sorted(set(a) | set(b)):
            result.extend(differences(a.get(name), b.get(name), key + '.' + name))
        return result
    return [] if a == b else [dict(path=key, official=a, actual=b)]


def main():
    assert json.loads((ROOT / 'state.json').read_text())['phase'] == 'GPU_RENDERING_AND_PACKAGING_COMPLETE_KEEP_ON'
    official = OmegaConf.to_container(OmegaConf.merge(
        OmegaConf.load(VENDOR / 'configs/datasets/waymo/3cams.yaml'),
        OmegaConf.load(VENDOR / 'configs/omnire_extended_cam.yaml')), resolve=True)
    official.pop('dataset')
    actual = OmegaConf.to_container(OmegaConf.load(ROOT / 'configs/omnire_no_smpl.yaml'), resolve=True)
    without_smpl = dict(official['model'])
    without_smpl.pop('SMPLNodes')
    audit = dict(
        name='OmniRe-noSMPL / official extended-camera training configuration / scene-065 / 40K',
        native_commit=subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip(),
        vendor_status=subprocess.check_output(['git', '-C', str(VENDOR), 'status', '--porcelain'], text=True),
        official_config='configs/omnire_extended_cam.yaml',
        official_config_sha256=digest(VENDOR / 'configs/omnire_extended_cam.yaml'),
        actual_config_sha256=digest(ROOT / 'configs/omnire_no_smpl.yaml'),
        trainer_exactly_equal=official['trainer'] == actual['trainer'],
        remaining_model_configuration_exactly_equal=without_smpl == actual['model'],
        differences=differences(official, actual),
        train_resolution=[960, 640], display_resolution=[480, 320],
        fitted_times=199, fitted_images=597, heldout_images=0,
        scene_training_indices=[0, 40000], canonical_updates=40001,
        unsaved_suffix_replayed_updates=4343,
        terminology='Configuration-aligned noSMPL scene reconstruction; not a complete paper benchmark reproduction',
        official_extended_url='https://github.com/ziyc/drivestudio/blob/e59bda4fa681f829dbb1d65f0de582b0f633c450/configs/omnire_extended_cam.yaml')
    assert audit['trainer_exactly_equal'] and audit['remaining_model_configuration_exactly_equal']
    assert not audit['vendor_status']
    assert set(x['path'] for x in audit['differences']) == {
        '.data.data_root', '.data.scene_idx', '.data.preload_device', '.data.pixel_source.load_smpl',
        '.logging.saveckpt_freq', '.model.SMPLNodes'}
    source = ROOT / 'renders/40k_native'
    manifest = json.loads((source / 'render_complete.json').read_text())
    assert len(manifest['views']) == 378
    files = {}
    origins = []
    for row in manifest['views']:
        if row['camera'] != 'CAM_FRONT' or not (row['case'] == 'yaw+0' or row['case'].startswith('lat')):
            continue
        p = source / row['path'] / 'native.npz'
        with np.load(p) as z:
            stream = io.BytesIO()
            np.savez_compressed(stream, **{key: z[key] for key in ['rgb', 'depth', 'opacity']})
        name = 'fields/' + f'{row["raw"]:03}_{row["case"]}_CAM_FRONT.npz'
        files[name] = stream.getvalue()
        origins.append(dict(path=name, source=str(p), source_sha256=digest(p)))
    assert len(origins) == 66
    records = {
        'render_complete.json': source / 'render_complete.json',
        'factual_native.json': source / 'factual_native.json',
        'sparse_depth_metrics.json': ROOT / 'diagnostics/40k/sparse_depth_metrics.json',
        'sequence_complete.json': ROOT / 'sequences/40k_native/sequence_complete.json',
        'training_complete.json': RUN / 'training_complete.json',
        'config.yaml': RUN / 'config.yaml',
        'roster.json': RUN / 'roster.json',
        'resume_verified.json': ROOT / 'resume_25k_to_40k_20261208_r2/resume_verified.json',
        'resume_preflight.json': ROOT / 'resume_25k_to_40k_20261208_r2/preflight.json',
        'compression.json': ROOT / 'archives/full_040000.pt.gz.json',
        'final_queue_state.json': ROOT / 'state.json',
        'original_extended.yaml': VENDOR / 'configs/omnire_extended_cam.yaml',
        'original_waymo_3cams.yaml': VENDOR / 'configs/datasets/waymo/3cams.yaml',
    }
    for name, p in records.items():
        files['records/' + name] = p.read_bytes()
    logs = []
    for p in sorted((ROOT / 'runs').glob('*/train.jsonl')):
        lines = p.read_text().splitlines()
        if not lines:
            continue
        first, last = json.loads(lines[0]), json.loads(lines[-1])
        logs.append(dict(path=str(p), lines=len(lines), first_step=first['step'], last_step=last['step'], sha256=digest(p)))
    files['records/execution_ledger.json'] = json.dumps(logs, indent=2).encode()
    files['records/configuration_alignment.json'] = json.dumps(audit, indent=2).encode()
    files['records/field_provenance.json'] = json.dumps(origins, indent=2).encode()
    entries = [dict(path=n, bytes=len(b), sha256=hashlib.sha256(b).hexdigest()) for n, b in sorted(files.items())]
    files['manifest.json'] = json.dumps(entries, indent=2).encode()
    destination = ROOT / 'final40_evidence.zip'
    assert not destination.exists()
    temporary = destination.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_STORED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    temporary.replace(destination)
    result = dict(path=str(destination), bytes=destination.stat().st_size, sha256=digest(destination), files=len(files))
    (ROOT / 'final40_evidence_receipt.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
