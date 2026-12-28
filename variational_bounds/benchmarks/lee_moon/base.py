"""Common input conventions and process accounting for the Ising runs."""

import json
import math
import os
from pathlib import Path
import resource
import sys
import time

# Keep BLAS serial even when a worker is invoked without run.py.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT.parents[1] / "src"))

import numpy as np
import scipy.linalg as la
from mpdo_bounds.common import compress, dephasing, load_case, validate


def read(n):
    """Return the two normalized MPS, local environment and total angle error."""
    if n == 24:
        return validate(*load_case("Z_24"))
    if n == 128:
        directory = Path(os.environ.get("ISING_128_DIR", DATA)).expanduser()
        states = []
        theta = 0.0
        for j in (0, 1):
            path = directory / f"hi_128_{j}.npz"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}. Set ISING_128_DIR to the directory with both "
                    "128-site MPS files. See README.md for the input convention."
                )
            with np.load(path, allow_pickle=False) as z:
                states.append([z[f"arr_{i}"] for i in range(n)])
                theta += 2 * math.asin(float(z["err"]) / 2)
        x, y = states
    elif n in (4, 6, 8, 10):
        path = DATA / f"Z_{n}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Run python prep.py to generate {path.name}.")
        with np.load(path, allow_pickle=False) as z:
            x, y = ([z[f"{k}{i}"] for i in range(n)] for k in "xy")
            theta = float(z["theta"])
    else:
        raise ValueError("Supported sizes are 4, 6, 8, 10, 24 and 128.")
    return validate(x, y, dephasing(0.15), theta)


def time0():
    global t0, w0
    t0 = time.process_time()
    w0 = time.monotonic()


def stats():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(cpu=time.process_time() - t0, wall=time.monotonic() - w0,
                rss_mb=rss / (1024**2 if sys.platform == "darwin" else 1024))


def record(**kwargs):
    print(json.dumps({**kwargs, **stats()}, default=float), flush=True)
