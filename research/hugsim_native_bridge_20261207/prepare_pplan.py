import hashlib
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parent
archive = Path('/root/autodl-tmp/_wsjob/closed_loop_hugsim_20261203/HUGSIM_62c690d39fd9.tar.gz')
manifest = json.loads((root / 'official_source_manifest.json').read_text())
with tarfile.open(archive) as tar:
    for item in tar.getmembers():
        parts = Path(item.name).parts
        if not item.isfile() or '/'.join(parts[1:3]) != 'submodules/Pplan':
            continue
        relative = Path(*parts[1:])
        data = tar.extractfile(item).read()
        target = root / 'vendor/HUGSIM' / relative
        assert not target.exists() or target.read_bytes() == data
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest[relative.as_posix()] = hashlib.sha256(data).hexdigest()
(root / 'official_source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print('official files', len(manifest), flush=True)
