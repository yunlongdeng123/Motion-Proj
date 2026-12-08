"""Prepare content manifests and a small artifact delta for remote archiving."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

from build_lateral40_report import WORK, MAIN, REPORT, ARTIFACTS, write


def entry(path, parent):
    return dict(path=path.relative_to(parent).as_posix(), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    source = Path(__file__).parent
    output = source / 'final40_delivery'
    output.mkdir(exist_ok=True)
    ops = REPORT / 'ops'
    ops.mkdir(exist_ok=True)
    names = ['build_lateral40_report.py', 'lateral40_template.html', 'prepare_local40.py',
             'package_final40_evidence.py', 'verify_final40_state_cpu.py', 'verify_final40.py',
             'validate_final40_browser.py', 'validate_main40.py', 'finalize_local40_main.py',
             'plot_depth_curves.py', 'build_analysis_fragment.py', 'build_viewer.py',
             'chunk_download.py', 'receive_checkpoint.py', 'write_runtime_index.py',
             'publish_final40.py', 'package_publish_final40.py']
    for name in names:
        shutil.copy2(source / name, ops / name)
    for name in ['views_40k_display.zip', 'diagnostics_40k.zip', 'sequence_40k_display.zip', 'final40_evidence.zip']:
        shutil.copy2(ARTIFACTS / (name+'.receipt.json'), REPORT / 'records' / (name+'.receipt.json'))
    shutil.copy2(REPORT / 'main_viewer_validation.json', MAIN / 'final40_browser_validation.json')
    main_files = [p for p in sorted(MAIN.iterdir()) if p.is_file() and p.name not in ['publication_manifest.json', 'final40_publication_manifest.json']]
    main_files += sorted((MAIN / 'sequences/40k_native').iterdir())
    main_rows = [entry(p, MAIN) for p in main_files]
    write(MAIN / 'final40_publication_manifest.json', main_rows)
    shutil.copy2(MAIN / 'final40_publication_manifest.json', REPORT / 'records/main_publication_manifest.json')
    excluded = {'publication_manifest.json', 'delivery_complete.json', 'git_receipt.json', 'publication_verified.json', 'final_keep_on.json'}
    report_files = [p for p in sorted(REPORT.rglob('*')) if p.is_file() and p.name not in excluded]
    write(REPORT / 'publication_manifest.json', [entry(p, REPORT) for p in report_files])
    archive = output / 'report_delta.tar.gz'
    assert not archive.exists()
    with tarfile.open(archive, 'w:gz') as tar:
        for p in report_files + [REPORT / 'publication_manifest.json']:
            relative = p.relative_to(REPORT)
            if relative.parts[0] not in ['images', 'videos']:
                tar.add(p, arcname=REPORT.name+'/'+relative.as_posix())
        for p in main_files + [MAIN / 'final40_publication_manifest.json']:
            if p.suffix != '.mp4':
                tar.add(p, arcname=MAIN.name+'/'+p.relative_to(MAIN).as_posix())
    receipt = dict(bytes=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   report_files=len(report_files), main_files=len(main_files),
                   report_manifest_sha256=hashlib.sha256((REPORT/'publication_manifest.json').read_bytes()).hexdigest(),
                   main_manifest_sha256=hashlib.sha256((MAIN/'final40_publication_manifest.json').read_bytes()).hexdigest())
    write(output / 'delta_receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
