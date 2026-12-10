"""Run the native SH trainer from the filtered 10K state using the audited 20K entry."""
import argparse
from pathlib import Path
import sys
from importlib.util import module_from_spec, spec_from_file_location

from run_front3 import ROOT, read, sha, write


NATIVE = ROOT / "code/train.py"
NATIVE_SHA = "25ec0f98a17d0bdd9287fe5c3d9e4af8e4cbf0986d8d31ef51e1eea6b50708d8"
ORIGINAL = ROOT.parent / "S1_front3_20k_20261209"
ARCHIVE = ORIGINAL / "train/continue_front3.py"
ARCHIVE_SHA = "412caa57c0858e370eaab8b418eeeee7f2f831002f151bdc10f75ad671752370"
PREFIX_CONTRACT = "1fc45a3740df8af7f91ce537af4865ba6033dde231caf64533c32b2054d61ce6"
EXTENSION = ROOT / "extension20"


def load_bound(name, path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed source file {path}")
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compiler():
    module = load_bound("native_continuation", ARCHIVE, ARCHIVE_SHA)
    module.SOURCE_ROOT = ROOT
    module.NATIVE_TRAIN_SHA = NATIVE_SHA
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("formal", "formal-recovery", "smoke", "replay"), required=True)
    p.add_argument("--binding", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--resume-sha256")
    p.add_argument("--min-seconds", type=float, default=0)
    p.add_argument("--anchor", type=int)
    args = p.parse_args()
    bound = read(args.binding)
    assert args.binding.resolve().parent == EXTENSION and bound["contract_sha256"] == PREFIX_CONTRACT
    assert sha(ROOT / "checks/front3_contract.json") == PREFIX_CONTRACT
    contract = read(EXTENSION / "contract.json")
    assert sha(Path(__file__)) == contract["files"]["ops/extend20_entry.py"]
    assert read(ROOT / "config_C.json")["position_lr_max_steps"] == 30000
    baseline = compiler()
    baseline.PARENT_CHECKPOINT = Path(bound["path"])
    baseline.PARENT_SHA = bound["sha256"]
    assert baseline.PARENT_CHECKPOINT.is_relative_to(ROOT / "runs")
    if args.mode in ("replay", "formal-recovery"):
        r = args.resume.resolve(strict=True)
        assert r.is_relative_to(ROOT / "runs") and r.relative_to(ROOT / "runs").parts[0].startswith("twenty_")
        previous = r.parent.parent if r.parent.name == "rolling" else r.parent
        assert read(previous / "continuation_entry.json")["ten_k_sha256"] == bound["sha256"]
    source = baseline.compile_main(NATIVE, args.anchor)
    resume, digest, start = baseline.verify_resume(args)
    out = args.output.resolve()
    rel = out.relative_to(ROOT / "runs")
    assert len(rel.parts) == 2 and rel.parts[0].startswith("twenty_")
    out.mkdir(exist_ok=False)
    write(out / "continuation_entry.json", {
        "mode": args.mode, "start_step": start, "minimum_stop_step": args.until, "min_seconds": args.min_seconds,
        "anchor_step": args.anchor, "resume": str(resume), "resume_sha256": digest, "ten_k_sha256": bound["sha256"],
        "native_phase": "formal", "native_trainer_sha256": NATIVE_SHA, "entry_sha256": sha(Path(__file__)),
        "original_entry_sha256": ARCHIVE_SHA, "lr_horizon": 30000,
    })
    sys.path.insert(0, str(NATIVE.parent))
    import train
    assert Path(train.__file__).resolve() == NATIVE
    context = dict(train.__dict__)
    exec(source, context)
    sys.argv = [str(NATIVE), "--method", "SH", "--phase", "formal", "--until", str(args.until),
                "--output", str(out), "--resume", str(resume), "--shadow-geometry", "R",
                "--shadow-objective", "domain", "--checkpoint-only"]
    if args.min_seconds:
        sys.argv.extend(["--min-seconds", str(args.min_seconds)])
    context["main"]()


if __name__ == "__main__":
    main()
