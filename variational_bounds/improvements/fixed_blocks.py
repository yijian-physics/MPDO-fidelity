"""Lower bound from two reflections on disjoint environmental windows.

This separate XXZ option uses the probe locations. See FIXED_BLOCKS.md.
"""

import argparse
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg import eigh

from mpdo_bounds import load_case
from mpdo_bounds.common import validate


@dataclass(frozen=True)
class BlockResult:
    value: float
    raw: float
    left_start: int
    right_start: int
    subspace_size: int
    reverse_error: float


def _reverse(chain):
    return [site.transpose(2, 1, 0) for site in reversed(chain)]


def _trace(x, y, boundary):
    """Sum the physical spin at sites outside the two windows."""
    for a, b in zip(x, y):
        boundary = sum(a[:, s].T @ boundary @ b[:, s] for s in range(2))
    return boundary


def _strings(x, y, boundary):
    """Keep the spin configurations on half a window open."""
    block = boundary[None, :, :]
    for a, b in zip(x, y):
        rows = [a[:, s].T @ block @ b[:, s] for s in range(2)]
        block = np.stack(rows, axis=1).reshape(-1, a.shape[-1], b.shape[-1])
    return block.reshape(len(block), -1)


def _weights(x, y, left, right):
    """Signed weights on one window in increasing binary order."""
    m = len(x) // 2
    prefix = _strings(x[:m], y[:m], left)
    suffix = _strings(_reverse(x[m:]), _reverse(y[m:]), right)
    weights = (prefix @ suffix.T).reshape((-1,) + (2,) * m)
    return weights.transpose(0, *range(m, 0, -1)).ravel()


def _insert(x, y, left, response):
    """Multiply each spin string by its expectation of a window reflection."""
    m = len(x) // 2
    prefix = _strings(x[:m], y[:m], left)
    z = response.reshape(1 << m, -1).T @ prefix
    z = z.reshape(-1, len(x[m]), len(y[m]))
    for a, b in zip(x[m:], y[m:]):
        zero, one = np.split(z, 2)
        z = a[:, 0].T @ zero @ b[:, 0] + a[:, 1].T @ one @ b[:, 1]
    return z[0]


def _basis(env, width, cutoff, angle):
    """Rows label input configurations. Columns label retained rotated strings."""
    c, s = np.cos(angle), np.sin(angle)
    rotated = env @ np.array([[c, -s], [s, c]])
    ids = np.array([i for i in range(1 << width) if i.bit_count() <= cutoff])
    rows = np.ones((1, len(ids)))
    for bit in reversed(range(width)):
        values = rotated[:, (ids >> bit) & 1]
        rows = (rows[:, None, :] * values).reshape(-1, len(ids))
    return rows


def _reflection(weights, basis):
    projected = basis.T @ (weights[:, None] * basis)
    values, vectors = eigh(projected, driver="evd", overwrite_a=True)
    # Use +1 on every omitted basis vector. This includes its contribution
    # to the expectation even when the training projection is very small.
    negative = vectors[:, values < 0]
    response = 1 - 2 * np.sum((basis @ negative) ** 2, axis=1)
    expected = weights.sum() - 2 * values[values < 0].sum()
    if (np.max(np.abs(response)) > 1 + 1e-9
            or not np.isclose(response @ weights, expected, atol=1e-10, rtol=0)):
        raise ArithmeticError("Projected reflection failed the score check.")
    return response


def fixed_blocks(x, y, env, *, width=12, cutoff=5, angle=0.31, theta=0.0):
    """Fit right and then left reflections. Score both on the original MPS.

    Sites are numbered from zero and centered at cuts N/4 and 3N/4.
    Memory scales as 2**width times the dimension of the retained subspace,
    plus its square. Increase width cautiously.
    """
    x, y, env, theta = validate(x, y, env, theta)
    n = len(x)
    width, cutoff = index(width), index(cutoff)
    if n % 4 or width < 2 or width % 2 or 2 * width > n:
        raise ValueError("Require N divisible by 4 and even width from 2 through N/2.")
    if not 0 <= cutoff <= width or not np.isfinite(angle):
        raise ValueError("Require 0 <= cutoff <= width and a finite rotation angle.")
    first = n // 4 - width // 2
    second = first + n // 2
    a = slice(first, first + width)
    b = slice(second, second + width)
    gap = slice(a.stop, b.start)
    start = np.ones((1, 1))
    left = _trace(x[:first], y[:first], start)
    right = _trace(_reverse(x[b.stop:]), _reverse(y[b.stop:]), start)
    basis = _basis(env, width, cutoff, angle)

    # Start with identity on the left window.
    before_b = _trace(x[:second], y[:second], start)
    r = _reflection(_weights(x[b], y[b], before_b, right), basis)
    backward = r.reshape((2,) * width).T.ravel()
    after_a = _insert(_reverse(x[b]), _reverse(y[b]), right, backward)
    after_a = _trace(_reverse(x[gap]), _reverse(y[gap]), after_a)
    p = _weights(x[a], y[a], left, after_a)
    l = _reflection(p, basis)

    # Contract the resulting witness in the opposite direction as a check.
    before_b = _trace(x[gap], y[gap], _insert(x[a], y[a], left, l))
    overlap = float(_weights(x[b], y[b], before_b, right) @ r)
    error = abs(overlap - float(p @ l))
    if not np.isfinite(overlap) or error > 1e-10 or abs(overlap) > 1 + 1e-10:
        raise ArithmeticError("Inconsistent full-input contraction.")
    raw = min(abs(overlap), 1.)
    total_angle = np.arccos(raw) + theta
    value = float(np.cos(total_angle)) if total_angle < np.pi / 2 else 0.
    return BlockResult(value, raw, first, second, basis.shape[1], error)


def main():
    presets = {"Q_64": (12, 5, 0.21), "Q_64_q20": (12, 5, 0.31), "T_64": (14, 4, 0.23)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(presets), nargs="?", default="Q_64_q20")
    name = parser.parse_args().case
    width, cutoff, angle = presets[name]
    x, y, env, theta = load_case(name)
    result = fixed_blocks(x, y, env, theta=theta, width=width, cutoff=cutoff, angle=angle)
    print(f"{name} two-window lower bound = {result.value:.12f}")
    print(f"Subspace dimension = {result.subspace_size}, reverse error = {result.reverse_error:.3g}")


if __name__ == "__main__":
    main()
