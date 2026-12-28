"""Shared conventions for real open-boundary MPS and local dephasing."""

from importlib.resources import files
from operator import index

import numpy as np
from scipy.linalg import svd


# Each tuple gives the saved input, number of sites and probability per error.
# The q=0.2 test reuses exactly the same dual MPS as Q_64.
CASES = {
    "Z_24": ("Z_24", 24, 0.15),
    "Z_64": ("Z_64", 64, 0.15),
    "X_24": ("X_24", 24, 0.15),
    "X_64": ("X_64", 64, 0.15),
    "Q_24": ("Q_24", 24, 0.10),
    "Q_64": ("Q_64", 64, 0.10),
    "Q_64_q20": ("Q_64", 64, 0.20),
    "T_64": ("T_64", 64, 0.10),
}


def dephasing(probability):
    """Return h[s,e] for eigenvalues (+1,-1) and error bits (0,1)."""
    p = float(probability)
    if not 0 <= p <= 1:
        raise ValueError("The error probability must lie in [0, 1].")
    c, s = np.sqrt(1.0 - p), np.sqrt(p)
    return np.array([[c, s], [c, -s]])


def load_case(name):
    """Return (x, y, env, theta) for a benchmark in the supplied noise basis.

    Each MPS is a fresh list of (left, physical, right) arrays. The last
    argument is the sum of the supplied input angle allowances in radians.
    """
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}. Choose from {', '.join(CASES)}.")
    stem, n, p = CASES[name]
    path = files("mpdo_bounds").joinpath("data", stem + ".npz")
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
        x = [data[f"x{i}"] for i in range(n)]
        if stem[0] in "QT":
            # The XXZ two-spin probe is a diagonal sign string in dual variables.
            y = [site.copy() for site in x]
            for site in y[n // 4 : 3 * n // 4]:
                site[:, 1, :] *= -1
        else:
            y = [data[f"y{i}"] for i in range(n)]
        theta = float(data["theta"])
    return x, y, dephasing(p), theta


def _real_array(value, label):
    a = np.asarray(value)
    if np.iscomplexobj(a):
        raise ValueError(f"{label} must be real.")
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{label} contains a nonfinite entry.")
    return a


def _check_mps(chain, label):
    tensors = []
    gram = np.ones((1, 1))
    for i, tensor in enumerate(chain):
        a = _real_array(tensor, f"{label}[{i}]")
        if a.ndim != 3 or a.shape[:2] != (len(gram), 2) or a.shape[2] == 0:
            raise ValueError(f"{label}[{i}] must have shape ({len(gram)}, 2, right).")
        gram = sum(a[:, s].T @ gram @ a[:, s] for s in range(2))
        tensors.append(a)
    if not tensors or gram.shape != (1, 1):
        raise ValueError(f"{label} must have open boundaries and at least one site.")
    if not np.isclose(gram.item(), 1.0, rtol=0, atol=1e-10):
        raise ValueError(f"{label} must be normalized, got squared norm {gram.item()}.")
    return tensors


def validate(x, y, env, theta):
    """Check the assumptions used to interpret a contraction as root fidelity."""
    x = _check_mps(x, "x")
    y = _check_mps(y, "y")
    if len(x) != len(y):
        raise ValueError("The two MPS must have the same length.")
    env = _real_array(env, "env")
    if env.shape != (2, 2) or not np.allclose(
        np.sum(env**2, axis=1), 1, rtol=0, atol=1e-13
    ):
        raise ValueError("env must be a 2 by 2 matrix with unit-norm rows.")
    theta = float(theta)
    if not 0 <= theta <= np.pi:
        raise ValueError("The sum of the two input angles must lie in [0, pi].")
    return x, y, env, theta


def compress(chain, chi=128, tol=1e-14, normalize=True):
    """Right-canonicalize, then truncate by SVD from left to right.

    Works with physical dimension 2 for an MPS or 4 for a vectorized MPO.
    The input tensors are never overwritten. Use normalize=False to keep
    the scale of the cross operator or of the half-amplitude initial guess.
    """
    chi = index(chi)
    if chi < 1:
        raise ValueError("chi must be positive.")
    a = [site.copy() for site in chain]
    for i in range(len(a) - 1, 0, -1):
        left, d, right = a[i].shape
        q, r = np.linalg.qr(a[i].reshape(left, d * right).T)
        a[i] = q.T.copy().reshape(-1, d, right)
        a[i - 1] = a[i - 1] @ r.T
    for i in range(len(a) - 1):
        left, d, right = a[i].shape
        block = a[i].reshape(left * d, right)
        try:
            u, s, vh = svd(block, full_matrices=False, check_finite=False)
        except np.linalg.LinAlgError:
            u, s, vh = svd(block, full_matrices=False, lapack_driver="gesvd")
        rank = min(chi, max(1, np.count_nonzero(s > tol)))
        a[i] = u[:, :rank].copy().reshape(left, d, rank)
        a[i + 1] = np.tensordot(s[:rank, None] * vh[:rank], a[i + 1], 1)
    if normalize:
        norm = np.linalg.norm(a[-1])
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Cannot normalize a zero or nonfinite chain.")
        a[-1] /= norm
    return a
