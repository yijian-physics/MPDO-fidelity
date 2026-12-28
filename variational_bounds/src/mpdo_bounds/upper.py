"""Variational upper bound on unsquared fidelity for real dephasing inputs.

See pages 5–8 of the accompanying note. Training uses a compressed first
input, but every stage is scored on the original pair in both directions.
"""

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from scipy.fft import dct
from scipy.linalg import qr

from .common import compress, validate
from ._upper_contractions import (
    Gram, advance, boundary, interchange, linear, mpo, pack, reverse, transpose,
    unpack,
)

# Each tuple specifies (A bond cap, C bond cap, first MPS cap, one-way passes).
STANDARD_STAGES = ((8, 10, 10, 6), (16, 14, 12, 6), (24, 20, 16, 6), (32, 26, 20, 6))
EXTENDED_STAGES = STANDARD_STAGES + ((36, 30, 22, 4), (36, 30, 22, 2))


@dataclass(frozen=True)
class StageResult:
    """One full-input score. The four contractions precede rescaling C."""

    value: float
    raw: float
    training: float
    product: float
    residual: float
    scale: float
    reverse_error: float
    n1: float
    n2: float
    n3: float
    g0: float


@dataclass(frozen=True)
class UpperResult:
    """Best score and its MPOs. C already includes the optimal scale."""

    value: float
    raw: float
    stage: int
    history: tuple[StageResult, ...]
    A: tuple[np.ndarray, ...] = field(repr=False)
    C: tuple[np.ndarray, ...] = field(repr=False)


def _lift(chain, env):
    return [
        (site[:, :, None, :] * env[None, :, :, None]).reshape(len(site), 4, -1)
        for site in chain
    ]


def _move(chain, i, forward):
    """Shift the center by QR and absorb the triangular factor next door."""
    site = chain[i] if forward else reverse(chain[i])
    left, _, right = site.shape
    q, r = qr(site.reshape(-1, right), mode='economic', check_finite=False)
    center = q.reshape(left, 4, -1)
    if forward:
        chain[i] = center
        chain[i + 1] = (r @ chain[i + 1].reshape(right, -1)).reshape(len(r), 4, -1)
    else:
        chain[i] = reverse(center)
        chain[i - 1] = chain[i - 1] @ r.T


def _grow(chain, cap):
    """Enlarge bonds without changing the operator, centered at site zero."""
    n = len(chain)
    for i in range(n - 1, 0, -1):
        _move(chain, i, False)
    for i in range(n - 1, 0, -1):
        rank = len(chain[i])
        extra = min(cap, 4 ** min(i, n - i)) - rank
        if extra <= 0:
            continue
        # A deterministic cosine rotation mixes the unused columns of Q.
        q, _ = qr(chain[i].reshape(rank, -1).T, mode='full', check_finite=False)
        complement = dct(q[:, rank:].T, axis=0, norm='ortho')[:extra]
        chain[i] = np.concatenate((chain[i], complement.reshape(extra, 4, -1)))
        chain[i - 1] = np.pad(chain[i - 1], ((0, 0), (0, 0), (0, extra)))
        _move(chain, i, False)


def _dot(a, b):
    return float(np.dot(a.ravel(), b.ravel()))


def _pcg(gradient, apply, diagonal, steps, tol):
    """Solve T d = -g from zero using a diagonal preconditioner."""
    floor = max(float(diagonal.max()) * np.finfo(np.float32).eps, np.finfo(float).tiny)
    pre = 1 / np.maximum(diagonal, floor)
    residual = -gradient
    direction = residual * pre
    delta = np.zeros_like(gradient)
    rho = _dot(residual, direction)
    threshold = max(1e-30, rho * tol**2)
    for _ in range(steps):
        if rho <= threshold:
            break
        image = apply(direction)
        curvature = _dot(direction, image)
        if curvature <= 0:
            break
        alpha = rho / curvature
        delta += alpha * direction
        residual -= alpha * image
        z = residual * pre
        new = _dot(residual, z)
        direction = z + (new / rho) * direction
        rho = new
    return delta


def _cost(n1, n2, n3, g0):
    p = max(0.0, n1)**0.5
    q = max(0.0, n2)**0.5
    t = max(0.0, 1 - 2 * g0 + n3)**0.5
    return p * q + t, p, q, t


def _visit(left, right, sites, cg_steps, cg_tol):
    """One tangent-majorization step for A, then one for C (page 7)."""
    x, y, a, c = map(mpo, sites)
    ab = Gram(left[0], right[0], x)
    ac = Gram(left[1], right[1], c)
    h = linear(left[2], right[2], y, c, open_a=True)
    pa = transpose(ab(transpose(a)))
    qa = ac(a)
    cost, p, q, t = _cost(_dot(a, pa), _dot(c, c), _dot(a, qa), _dot(a, h))

    # Skip singular majorizations. They do not affect feasibility.
    if min(p, q, t) > 0:
        ratio = q / p
        gradient = ratio * pa + (qa - h) / t
        diagonal = ratio * transpose(ab.diag) + ac.diag / t

        def apply(v):
            return ratio * transpose(ab(transpose(v))) + ac(v) / t

        d = _pcg(gradient, apply, diagonal, cg_steps, cg_tol)
        pd, qd = transpose(ab(transpose(d))), ac(d)
        curvature = ratio * _dot(d, pd) + _dot(d, qd) / t
        if curvature > 0:
            step = -_dot(gradient, d) / curvature
            trial = a + step * d
            candidate = _cost(
                _dot(trial, pa + step * pd), _dot(c, c),
                _dot(trial, qa + step * qd), _dot(trial, h),
            )
            if candidate[0] < cost:
                a = trial
                cost, p, q, t = candidate
    del ab, ac

    # C is in mixed canonical form, so the local action for n2 is I.
    if min(p, q, t) > 0:
        ratio = q / p
        h = linear(left[2], right[2], y, a, open_a=False)
        ca = Gram(interchange(left[1], len(c)), interchange(right[1], c.shape[-1]), a)
        qc = ca(c)
        gradient = c / ratio + (qc - h) / t
        diagonal = 1 / ratio + ca.diag / t
        d = _pcg(gradient, lambda v: v / ratio + ca(v) / t, diagonal, cg_steps, cg_tol)
        qd = ca(d)
        curvature = _dot(d, d) / ratio + _dot(d, qd) / t
        if curvature > 0:
            step = -_dot(gradient, d) / curvature
            trial = c + step * d
            candidate = _cost(
                p * p, _dot(trial, trial), _dot(trial, qc + step * qd), _dot(trial, h)
            )
            if candidate[0] < cost:
                c, cost = trial, candidate[0]

    return a.reshape(sites[2].shape), c.reshape(sites[3].shape), cost


def _optimize(x, y, a, c, passes, cg_steps, cg_tol):
    n = len(x)

    def sites(i):
        return x[i], y[i], a[i], c[i]

    env = boundary()
    cache = [pack(env)]
    for i in range(n - 1, 0, -1):
        env = advance(env, sites(i), False)
        cache.append(pack(env))

    for j in range(passes):
        forward = j % 2 == 0
        order = range(n) if forward else range(n - 1, -1, -1)
        env = boundary()
        back = [pack(env)]
        for i in order:
            far = unpack(cache.pop())
            left, right = (env, far) if forward else (far, env)
            a[i], c[i], cost = _visit(left, right, sites(i), cg_steps, cg_tol)
            if i != order[-1]:
                _move(a, i, forward)
                _move(c, i, forward)
                env = advance(env, sites(i), forward)
                if j + 1 < passes:
                    back.append(pack(env))
        cache = back
    return cost


def _scalars(x, y, a, c, forward):
    """Four closed networks in Fig. 4b, without packing or truncation."""
    env = boundary()
    norm = np.ones((1, 1))
    for i in (range(len(x)) if forward else reversed(range(len(x)))):
        env = advance(env, (x[i], y[i], a[i], c[i]), forward)
        site = c[i] if forward else reverse(c[i])
        norm = sum(z.T @ norm @ z for z in site.transpose(1, 0, 2))
    n1, n3, g0 = (z.item() for z in env)
    return n1, norm.item(), n3, g0


def _rescale(n1, n2, n3, g0):
    """Analytic minimization over a nonnegative overall factor on C."""
    if not np.isfinite([n1, n2, n3, g0]).all() or min(n1, n2, n3) < -1e-9:
        raise ArithmeticError("Invalid norm in full MPO contraction")
    if n3 - g0**2 < -1e-9 * max(1., n3):
        raise ArithmeticError("Cross contraction violates Cauchy–Schwarz")
    v = (max(0., n1) * max(0., n2))**0.5
    if g0 <= v or n3 <= v**2:
        return 1., 0., 1., 0.
    scale = (g0 - v * (max(0., n3 - g0**2) / (n3 - v**2))**0.5) / n3
    raw, p, q, t = _cost(n1, n2 * scale**2, n3 * scale**2, g0 * scale)
    if raw > 1.:
        return 1., 0., 1., 0.
    return raw, p * q, t, scale


def _measure(x, y, a, c, theta, training):
    forward = _scalars(x, y, a, c, True)
    reverse_values = _scalars(x, y, a, c, False)
    raw, product, residual, scale = _rescale(*forward)
    error = max(abs(u - v) for u, v in zip(forward, reverse_values))
    error = max(error, abs(raw - _rescale(*reverse_values)[0]))
    if error > 1e-7:
        raise ArithmeticError(f"Forward and reverse contractions disagree by {error:g}")
    value = float(np.cos(max(0., np.arccos(raw) - theta))) if theta else raw
    return StageResult(value, raw, training, product, residual, scale, error, *forward)


def _positive(n):
    return isinstance(n, Integral) and not isinstance(n, bool) and n > 0


def upper_bound(
    x, y, env, *, theta=0.0, stages=STANDARD_STAGES, cg_steps=9, cg_tol=1e-6,
    initial_rank=8,
):
    """Minimize ||AB||_F ||C||_F + ||Y - A.T C||_F over real MPOs.

    x and y are normalized open-boundary qubit MPS in (left, spin, right)
    order. env[s, e] gives the shared two-component environment vector for
    spin s. theta is the total input angle allowance in radians.

    Each warm-started stage is (D_A, D_C, chi, passes), with nondecreasing
    MPO caps D_A and D_C. Only the first MPS is truncated to chi for
    training. For a quick small example use stages=((4, 4, 4, 2),).
    The starting rank of the second MPS is limited by the first C cap.

    Return an UpperResult with the smallest rescored bound, its one-based
    stage number, the stage history and its MPO witness in four-leg
    (left, row, column, right) order. All bounds use unsquared fidelity.
    """
    x, y, env, theta = validate(x, y, env, theta)
    stages = tuple(stages)
    if not stages or any(len(s) != 4 or not all(map(_positive, s)) for s in stages):
        raise ValueError("Specify at least one stage of four positive integers")
    if any(b[0] < a[0] or b[1] < a[1] for a, b in zip(stages, stages[1:])):
        raise ValueError("MPO bond caps must be nondecreasing")
    if not _positive(cg_steps) or not _positive(initial_rank) or not 0 < cg_tol < 1:
        raise ValueError("Use positive cg_steps and initial_rank, and 0 < cg_tol < 1")

    full_x, full_y = _lift(x, env), _lift(y, env)
    a = [np.eye(2).reshape(1, 4, 1) for _ in x]
    c = _lift(compress(y, min(initial_rank, stages[0][1]), normalize=False), env)
    c[0] *= 0.5
    history = []
    best = None
    for stage, (cap_a, cap_c, chi, passes) in enumerate(stages, 1):
        _grow(a, cap_a)
        _grow(c, cap_c)
        small_x = _lift(compress(x, chi), env)
        training = _optimize(small_x, full_y, a, c, passes, cg_steps, cg_tol)
        score = _measure(full_x, full_y, a, c, theta, training)
        history.append(score)
        if best is None or score.raw < best.raw:
            best, selected = score, stage
            best_a = tuple(mpo(t).copy() for t in a)
            best_c = tuple(mpo(t).copy() for t in c)
            # Change the saved witness only. Keep the warm start unscaled.
            best_c[0][...] *= score.scale
    return UpperResult(best.value, best.raw, selected, tuple(history), best_a, best_c)
