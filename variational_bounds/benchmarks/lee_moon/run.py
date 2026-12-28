"""Run one or more pairs sequentially on the same logical CPU under Linux."""

import argparse
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", type=int, nargs="+", choices=(10, 24, 128))
    parser.add_argument("--cpu", type=int, help="logical CPU, defaults to first available")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("The timed driver needs Linux for CPU affinity and the memory limit.")
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if args.cpu is None else args.cpu
    if cpu not in allowed:
        parser.error(f"CPU {cpu} is unavailable. Allowed CPUs are {sorted(allowed)}.")
    os.sched_setaffinity(0, {cpu})
    cap = 4 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY and hard < cap:
        parser.error("The process address space limit is below the 4 GiB protocol.")
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    root = Path(__file__).resolve().parent
    if "ISING_128_DIR" in os.environ:
        os.environ["ISING_128_DIR"] = str(Path(os.environ["ISING_128_DIR"]).expanduser().resolve())
    os.chdir(root)
    Path("runs").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="pair-", dir="runs"))
    print(f"CPU {cpu}, logs and results in {out.resolve()}", flush=True)
    if 10 in args.sizes:
        subprocess.run([sys.executable, "prep.py"], check=True)
    for n in dict.fromkeys(args.sizes):
        left, right = out / f"pair{n}LZ", out / f"pair{n}LM"
        for target, argv in [(left, []), (right, [str(left)])]:
            print(f"Running {target.name}", flush=True)
            with target.open("w") as log:
                subprocess.run([sys.executable, "paired.py", str(n), *argv],
                               stdout=log, check=True)
        subprocess.run([sys.executable, "summarize.py", str(out)], check=True)


if __name__ == "__main__":
    run()
