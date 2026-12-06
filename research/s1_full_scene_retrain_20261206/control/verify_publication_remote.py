"""Assemble frozen local report using existing remote image archives and exact SHA."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT = Path('/root/autodl-tmp/_wsjob/S1_full_scene_retrain_20261206')


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    stage = ROOT/'publication_transfer'
    receipt = json.loads((stage/'local_receipt.json').read_text())
    overlay = stage/'publication_overlay.tar.gz'
    assert sha(overlay) == receipt['overlay_sha256']
    target = ROOT/('publication_verified_'+receipt['manifest_sha256'][:12])
    target.mkdir(exist_ok=True)
    for archive in [ROOT/'transfer'/k/'payload.tar.gz' for k in ['baseline', 'added5k', 'hugsim', 'receipts']]+[overlay]:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                p = (target/m.name).resolve()
                assert m.isfile() and target.resolve() in p.parents
                p.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as source, p.open('wb') as f:
                    for b in iter(lambda: source.read(8 << 20), b''):
                        f.write(b)
    assert sha(target/'final_manifest.json') == receipt['manifest_sha256']
    manifest = json.loads((target/'final_manifest.json').read_text())
    for row in manifest['files']:
        p = target/row['path']
        assert p.stat().st_size == row['bytes'] and sha(p) == row['sha256'], row['path']
    expected = {r['path'] for r in manifest['files']} | {'final_manifest.json'}
    actual = {p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()}
    assert expected == actual, (list(expected-actual)[:10], list(actual-expected)[:10])
    result = dict(receipt, status='PUBLICATION_DUAL_END_SHA_VERIFIED', remote_directory=str(target))
    (stage/'verified.json').write_text(json.dumps(result, indent=2))
    docs = ROOT/'source_git/docs/autoresearch/s1_full_scene_retrain_20261206'
    figures = docs/'figures'; figures.mkdir(exist_ok=True)
    for name in ['architecture.svg','final_verification.json','cpu_metric_replay.json','weights_and_runtime.json','final_manifest.json']:
        (docs/name).write_bytes((target/name).read_bytes())
    for name in ['119_yaw15_comparison.jpg','119_lateral1m_comparison.jpg']:
        (figures/name).write_bytes((target/'review'/name).read_bytes())
    print(json.dumps(result))


if __name__ == '__main__':
    main()
