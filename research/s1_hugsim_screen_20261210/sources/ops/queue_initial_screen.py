"""Run on the active GPU, using the shared phase lock when authorized."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from run_front3 import ROOT, write


BASE = ROOT.parent
PRECEDING = BASE / "S1_free_space_20261209"


def preceding_controller_running():
    with (PRECEDING / "run.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def observe_gpu():
    response = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True,
    ).strip().splitlines()
    gpu, free_mib = response[0].split(", ")
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True,
    ).strip().splitlines()
    return gpu, int(free_mib), [int(pid) for pid in active if pid.isdigit()]


def main():
    arguments = sys.argv[1:]
    parallel = "--parallel" in arguments
    if parallel:
        arguments.remove("--parallel")
        assert (ROOT / "coordination").resolve(strict=True) == (PRECEDING / "coordination").resolve(strict=True)
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        while True:
            gpu, free_mib, active = observe_gpu()
            preceding = preceding_controller_running()
            shared_workers = []
            for pid in active:
                try:
                    if Path(f"/proc/{pid}/cwd").resolve(strict=True) == PRECEDING:
                        shared_workers.append(pid)
                except FileNotFoundError:
                    pass
            can_share = parallel and set(active) == set(shared_workers) and free_mib >= 17 * 1024
            waiting = (preceding or bool(active)) and not can_share
            write(ROOT / "queue.json", {"status": "waiting_for_gpu" if waiting else "starting",
                                      "pid": os.getpid(), "gpu": gpu, "boot_id": boot, "free_mib": free_mib,
                                      "compute_pids": active, "shared_gpu_workers": shared_workers,
                                      "parallel_authorized": parallel, "preceding_controller_running": preceding,
                                      "updated_unix": time.time()})
            if not waiting:
                break
            time.sleep(15)
        subprocess.run([sys.executable, "-u", str(ROOT / "ops/run_initial_screen.py"), *arguments],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
