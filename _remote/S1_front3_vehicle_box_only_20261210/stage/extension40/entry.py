"""Resume the sealed native SH model without changing its 30K learning-rate calendar."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ops"))
from extend20_entry import NATIVE, NATIVE_SHA, PREFIX_CONTRACT, compiler
from run_front3 import read, sha, write

PARENT_SHA = "93e69c41fed12f262ee5ae0efbc05495d14264760c465547130f7688a15f8477"
PARENT = ROOT / "runs/twenty_r1/formal_10k_to_20k/complete_020000.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "replay", "formal"])
    parser.add_argument("resume", type=Path)
    parser.add_argument("until", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    resume = args.resume.resolve(strict=True)
    output = args.output.resolve()
    assert output.parent.parent == ROOT / "runs" and output.parent.name.startswith("adaptive_")
    assert sha(ROOT / "checks/front3_contract.json") == PREFIX_CONTRACT
    assert sha(NATIVE) == NATIVE_SHA and read(ROOT / "config_C.json")["position_lr_max_steps"] == 30000
    previous = read(ROOT / "extension20/state.json")
    assert previous["stages"]["formal_10k_to_20k"]["checkpoint_sha256"] == PARENT_SHA
    assert read(ROOT / "extension20/power_policy.json")["policy"] == "KEEP_ON"
    meta = read(resume.with_suffix(".pt.json"))
    digest = sha(resume)
    start = meta["step"]
    assert meta["status"] == "COMPLETE_STATE_SAVED" and meta["method"] == "SH"
    assert resume.stat().st_size == meta["bytes"] and digest == meta["sha256"]
    assert start < args.until <= 40000
    if start == 20000:
        assert resume == PARENT and digest == PARENT_SHA and args.mode != "replay"
    else:
        run = resume.parent.parent if resume.parent.name == "rolling" else resume.parent
        assert run.parent.parent == ROOT / "runs" and run.parent.name.startswith("adaptive_")
        provenance = read(run / "entry.json")
        assert provenance["parent_20k_sha256"] == PARENT_SHA
        assert provenance["mode"] == ("smoke" if args.mode == "replay" else "formal")
        assert args.mode != "smoke"
    if args.mode == "smoke":
        assert start == 20000 and args.until == 20111
    if args.mode == "replay":
        assert start == 20100 and args.until == 20111
    if args.mode == "formal":
        assert args.until in (25000, 30000, 35000, 40000)
    compiled = compiler()
    compiled.FINAL_STEP = 40000
    body = compiled.compile_main(NATIVE, 20100 if args.mode == "smoke" else None)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "entry.json", dict(mode=args.mode, start_step=start, until=args.until,
          resume=str(resume), resume_sha256=digest, parent_20k_sha256=PARENT_SHA,
          native_trainer_sha256=NATIVE_SHA, entry_sha256=sha(Path(__file__)), lr_horizon=30000))
    sys.path.insert(0, str(NATIVE.parent))
    import train
    assert Path(train.__file__).resolve() == NATIVE
    env = dict(train.__dict__)
    exec(body, env)
    sys.argv = [str(NATIVE), "--method", "SH", "--phase", "formal", "--shadow-geometry", "R",
                "--shadow-objective", "domain", "--until", str(args.until), "--output", str(output),
                "--resume", str(resume), "--checkpoint-only"]
    if args.mode == "smoke":
        sys.argv.extend(["--min-seconds", "605"])
    env["main"]()


if __name__ == "__main__":
    main()
