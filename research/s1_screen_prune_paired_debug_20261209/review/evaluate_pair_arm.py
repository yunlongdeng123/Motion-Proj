"""Compare a short debug checkpoint at the frozen physical camera queries."""

import argparse
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "S1_front3_10k_20261209"
DIAG = ROOT.parent / "S1_front3_20k_20261209/diag"


def run(args):
    import torch

    torch.set_num_threads(2)
    assert torch.cuda.is_available(), "The native pair evaluation requires the CUDA rasterizer"
    sys.path[:0] = [str(DIAG), str(BASE / "review")]
    import attribute_occlusion as audit

    checkpoint = args.checkpoint.resolve(strict=True)
    receipt = audit.read(checkpoint.with_suffix(".pt.json"))
    digest = audit.sha(checkpoint)
    assert receipt["step"] == args.step and digest == receipt["sha256"] and receipt["bytes"] == checkpoint.stat().st_size
    review = args.review.resolve()
    diagnosis = args.diagnosis.resolve()
    assert review.is_relative_to(ROOT) and diagnosis.is_relative_to(ROOT)
    review.mkdir(parents=True, exist_ok=False)
    diagnosis.mkdir(parents=True, exist_ok=False)
    runtime = diagnosis / "runtime"
    runtime.mkdir()
    train, isolated, transform = audit.frozen_runtime(args.source_root.resolve(strict=True), runtime)
    setup = runtime / "setup"
    setup.mkdir()
    cli = SimpleNamespace(method="SH", phase="formal", until=args.step, output=str(setup),
                          resume=str(checkpoint), shared=False, min_seconds=0,
                          shadow_geometry="R", shadow_objective="domain",
                          evaluate_only=True, full_interface=False, checkpoint_only=True)
    with isolated:
        _, bundle, _, counters, origin, step, _ = train.setup(cli, setup, write_restore_probe=False)
    assert step == args.step and step == counters["optimizer_updates"]
    for model in (bundle.static, bundle.dynamic):
        model.optimizer.state.clear()
    bundle.set_step(step)
    standard = importlib.import_module("render_milestone")
    queries_path = BASE / "review/original_camera_queries.json"
    queries = audit.read(queries_path)
    original_cases = set(audit.CASES)
    probes = []
    physical = {}
    with torch.no_grad():
        for query in queries:
            raw, name = query["raw"], query["camera"]
            camera, errors = standard.physical_camera(bundle, query, transform)
            rendered = standard.rgb(bundle.render(camera, aux=False)["render"])
            assert rendered.shape == (320, 480, 3)
            filename = f"{raw:03d}_{name}.png"
            Image.fromarray(rendered).save(review / filename)
            row = {"raw": raw, "camera": name, "image": filename, "sha256": audit.sha(review / filename),
                   "cohort": "holdout" if raw % 5 == 4 else "fit", **errors}
            probes.append(row)
            if (raw, name) in original_cases:
                physical[raw, name] = (camera, row)
        heldout = standard.evaluate_holdout(bundle, list(range(4, 199, 5)))
    assert len(probes) == 18 and heldout["count"] == 117
    source = {"step": step, "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
              "optimizer_updates_added": 0, "restore_origin": origin,
              "queries_sha256": audit.sha(queries_path)}
    audit.seal(review / "metrics.json", dict(
        status="MILESTONE_EVALUATED", **source, probes=probes, heldout=heldout, optimize_updates=0,
    ))
    audit.seal(diagnosis / "restore.json", source)
    for case in audit.CASES:
        camera, row = physical[case]
        folder = diagnosis / f"{case[0]:03d}_{case[1]}"
        folder.mkdir()
        audit.run_case(bundle, camera, bundle.scene.inner.physical_views.rows[case],
                       review / row["image"], row, folder, case)
        print(json.dumps({"completed": str(folder)}), flush=True)
    files = [p for folder in sorted(diagnosis.glob("???_CAM_*")) for p in sorted(folder.iterdir())]
    audit.seal(diagnosis / "manifest.json", dict(
        status="READ_ONLY_GPU_ATTRIBUTION_COMPLETE", **source,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        files=[{"path": str(p.relative_to(diagnosis)), "bytes": p.stat().st_size,
                "sha256": audit.sha(p)} for p in files],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
