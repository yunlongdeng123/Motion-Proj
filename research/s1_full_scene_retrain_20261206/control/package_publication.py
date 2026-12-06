"""Build a small overlay; reuse the three verified native result archives remotely."""
from pathlib import Path
import gzip
import hashlib
import io
import json
import tarfile
from PIL import Image

WORKSPACE = Path(__file__).resolve().parents[3]
HERE = WORKSPACE/'deliverables/research/S1_full_scene_retrain_20261206'
STAGE = WORKSPACE/'_remote/S1_full_scene_retrain_20261206/publication'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    STAGE.mkdir(exist_ok=True)
    for source, box, name in [
        ('yawp15_contact.jpg', (0, 688, 1440, 1032), '119_yaw15_comparison.jpg'),
        ('side_and_small_lateral_contact.jpg', (0, 0, 1440, 344), '119_lateral1m_comparison.jpg')]:
        with Image.open(HERE/'review'/source) as image:
            image.crop(box).save(HERE/'review'/name, quality=94)
    rows = [dict(path=p.relative_to(HERE).as_posix(), sha256=sha(p), bytes=p.stat().st_size)
            for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
            and p.name not in ['final_manifest.json', 'publication.json', 'delivery_complete.json']]
    manifest = dict(schema='S1.full_scene.publication.v1', status='FINAL_ARTIFACTS_FROZEN', files=rows)
    text = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
    (HERE/'final_manifest.json').write_bytes(text)
    (STAGE/'final_manifest.json').write_bytes(text)
    out = STAGE/'publication_overlay.tar.gz'
    with out.open('wb') as f:
        with gzip.GzipFile(filename='', fileobj=f, mode='wb', compresslevel=1, mtime=0) as z:
            with tarfile.open(fileobj=z, mode='w') as t:
                for row in rows:
                    if row['path'].split('/')[0] in ['results', 'reference', 'records', 'transfer_manifests']:
                        continue
                    t.add(HERE/row['path'], arcname=row['path'], recursive=False)
                info = tarfile.TarInfo('final_manifest.json')
                info.size = len(text)
                t.addfile(info, io.BytesIO(text))
    receipt = dict(status='LOCAL_PUBLICATION_FROZEN', files=len(rows), bytes=sum(r['bytes'] for r in rows),
                   manifest_sha256=sha(STAGE/'final_manifest.json'), overlay_sha256=sha(out), overlay_bytes=out.stat().st_size)
    (STAGE/'local_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
