"""Reproduce the opening comparison in README.md using NumPy and the saved CSV.

Run python3 variational_bounds/docs/talk/ten_sites.py from the repository root.
For fresh variational endpoints use prep.py and paired.py 10 in benchmarks/lee_moon.
"""

import csv
from pathlib import Path

import numpy as np


def dense_reference():
    """Compute root fidelity and trace distance in the even sector of the ring."""
    n, p = 10, 0.15
    weights = np.array([s.bit_count() for s in range(1 << n)])
    even = np.flatnonzero(weights % 2 == 0)
    # H = -sum_j (X_j X_{j+1} + Z_j), including the periodic bond.
    h = np.diag(2.0 * weights[even] - n)
    for j in range(n):
        flipped = even ^ (1 << j) ^ (1 << ((j + 1) % n))
        h[np.arange(len(even)), np.searchsorted(even, flipped)] -= 1
    _, states = np.linalg.eigh(h)
    x, y = states[:, :2].T

    # Independent Z errors attenuate each differing bit by 1 - 2p.
    kernel = (1 - 2 * p) ** weights[even[:, None] ^ even[None, :]]
    rho = np.outer(x, x) * kernel
    sigma = np.outer(y, y) * kernel
    distance = np.abs(np.linalg.eigvalsh(rho - sigma)).sum() / 2
    # Cholesky factors are purification matrices for these full-rank blocks.
    b, c = np.linalg.cholesky(rho), np.linalg.cholesky(sigma)
    fidelity = np.linalg.svd(b.T @ c, compute_uv=False).sum()
    return fidelity, distance


def main():
    path = Path(__file__).resolve().parents[2] / "benchmarks/lee_moon/Ising_Z_matched.csv"
    with path.open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if int(r["N"]) == 10)
    lower, upper = float(row["F_L"]), float(row["F_U"])
    fidelity, distance = dense_reference()
    old = np.sqrt(1 - distance**2)
    np.testing.assert_allclose(fidelity, float(row["exact_F"]), atol=1e-11, rtol=0)
    if not lower <= fidelity < upper < old:
        raise ValueError("The archived interval or the comparison has changed.")
    print(f"Root fidelity {fidelity:.9f}    Trace distance {distance:.9f}")
    print(f"Trace-distance upper {old:.9f}    Excess {old - fidelity:.9f}")
    print(f"Archived interval [{lower:.9f}, {upper:.9f}]    Excess {upper - fidelity:.9f}")
    print(f"Ratio of upper excesses {(old - fidelity) / (upper - fidelity):.4f}")


if __name__ == "__main__":
    main()
