"""Verify and extract completed 40K evidence into the artifact drive."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

WORK = Path('C:/Users/dengyunlong/Desktop/worldsim_cursor')
ARTIFACTS = Path('D:/worldsim_artifacts/OmniRe_scene065_gpu_20261208')


def extract(name, directory):
    archive = ARTIFACTS / name
    receipt = json.loads(archive.with_name(archive.name + '.receipt.json').read_text())
    h = hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1048576), b''):
            h.update(b)
    assert archive.stat().st_size == receipt['bytes'] and h.hexdigest() == receipt['sha256']
    target = ARTIFACTS / directory
    target.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for item in z.infolist():
            destination = (target / item.filename).resolve()
            assert destination.is_relative_to(target.resolve())
        z.extractall(target)
        count = len(z.infolist())
    result = dict(files=count, archive_sha256=h.hexdigest(), zip_crc_checked=True)
    if (target / 'manifest.json').exists():
        entries = json.loads((target / 'manifest.json').read_text())
        for e in entries:
            p = target / e['path']
            assert p.stat().st_size == e['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest() == e['sha256']
        result['manifest_files_verified'] = len(entries)
    (target / 'local_extraction_receipt.json').write_text(json.dumps(result, indent=2))
    print(directory, result, flush=True)
    return target


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fields', action='store_true')
    args = parser.parse_args()
    if args.fields:
        extract('final40_evidence.zip', 'final40_evidence')
    else:
        views = extract('views_40k_display.zip', 'views40k')
        extract('diagnostics_40k.zip', 'diagnostics40k')
        extract('sequence_40k_display.zip', 'sequence40k')
        destination = WORK / 'deliverables/research/OmniRe_scene065_gpu_20261208/results/40k'
        assert not destination.exists()
        shutil.copytree(views, destination)
