"""Independent lower bound on the *exact rational target* on the same compressed MPO.

P projects onto <= m spins in the less probable local environment state.
For any contractions induced by tied sequential gates, the trace norm of
their terminal image of P M is <= ||P M||_1 <= sum_{j<=rank P} s_j(M).
The latter is bounded by f/(1-eps) + rank(P) * ell * ||M||_F by splitting
the singular values at the spectral cutoff. This diagnostic is not used
as input to either timed solver.
"""
import sys, math
from base import np, la, read, record, time0
from mpdo_bounds import _lower_train as train
from cross import full_cross, unfold
from lm import coefficients


def local_projectors(angle):
    v = np.array([math.cos(angle), math.sin(angle)])
    u = np.outer(v, v)
    return (u, np.eye(2) - u)


def weight_projectors(count, angle):
    p, q = local_projectors(angle)
    parts = [np.ones((1, 1))]
    for _ in range(count):
        z = [np.zeros((len(parts[0]) * 2,) * 2) for _ in range(len(parts) + 1)]
        for j, T in enumerate(parts):
            z[j] += np.kron(T, p)
            z[j + 1] += np.kron(T, q)
        parts = z
    return np.stack(parts)


def terminal(A, w, e, gates, k, mmax, angle):
    b = len(A) - len(gates)
    r = 2 ** k
    start = train._prefix(w[:k])
    end = train._suffix(w[k + len(gates):])
    p, q = local_projectors(angle)
    init = weight_projectors(k, angle)
    tail = weight_projectors(b - k, angle)
    z = np.zeros((mmax + 1, len(start), r, r))
    z[:k + 1] = init[:, None] @ start
    for W, g in zip(A[k:], gates):
        v = W.shape[-1]
        moved = np.zeros((mmax + 1, v, r, r))
        # The first physical leg of M is projected, the second is unchanged.
        gg = g.reshape(2, r, 2, r)
        for s, row in enumerate(e):
            cur = (W[s].T @ z.reshape(mmax + 1, len(W[0]), -1)).reshape(mmax + 1, v, r, r)
            for block in gg:
                G = np.einsum('aib,i->ab', block, row)
                Gp = np.einsum('aib,i->ab', block, p @ row)
                buf = cur @ G.T
                moved += Gp @ buf
                moved[1:] += (G - Gp) @ buf[:-1]
        z = moved
    out = np.zeros((mmax + 1, 2 ** b, 2 ** b))
    for j, pj in enumerate(tail):
        d = len(pj)
        block = z[:mmax + 1 - j].transpose(0, 2, 3, 1).reshape(-1, len(end)) @ (pj @ end).reshape(len(end), -1)
        out[j:] += block.reshape(-1, r, r, d, d).transpose(0, 1, 3, 2, 4).reshape(-1, 2 ** b, 2 ** b)
    return np.cumsum(out, axis=0)


def selftest():
    n = 6
    k = 2
    angle = 0.29
    x, y, e, _ = read(n)
    A, f, w = full_cross(x, y, e, 8)
    g = [np.linalg.qr(np.random.default_rng(i).normal(size=(2 << k, 2 << k)))[0] for i in range(n - 3)]
    terms = terminal(A, w, e, g, k, n, angle)
    M = unfold(w)
    Ps = weight_projectors(n, angle).cumsum(axis=0)
    for m in range(n + 1):
        Z = Ps[m] @ M
        for i, U in enumerate(g):
            d = 2 ** (n - i - 1 - k)
            perm = U.reshape(2 << k, 2, 1 << k).transpose(0, 2, 1).reshape(2 << k, 2 << k)
            op = np.kron(perm, np.eye(d))
            Z = op @ Z @ op.T
            half = len(Z) // 2
            Z = Z[:half, :half] + Z[half:, half:]
        assert np.max(abs(terms[m] - Z)) < 1e-12


def train_prefix(x, y, e, mode):
    if mode == 'quick':
        k0, sw, b, ev, chi, cap = (3, (12, 8, 5), 7, 9, 12, 24)
    elif mode == 'mid':
        k0, sw, b, ev, chi, cap = (3, (28, 12), 7, 8, 16, 32)
    else:
        raise ValueError(mode)
    w = train.cross_mpo(x, y, e, chi, cap)
    gates = [np.eye(2 << k0) for _ in range(len(x) - b)]
    for j, c in enumerate(sw):
        if j:
            gates = train.lift(gates)
        k = k0 + j
        gates = train.fit_stage(w, gates, k, c)
    return (gates[:len(x) - ev], k)


if __name__ == '__main__':
    selftest()
    n = 128
    mode = sys.argv[1]
    x, y, e, theta = read(n)
    time0()
    g, k = train_prefix(x, y, e, mode)
    record(phase='prefix', mode=mode, k=k)
    angle = np.arctan2(2 * (2 / np.pi) * np.sqrt(0.15 * 0.85), 0.7) / 2
    for D in map(int, sys.argv[2:]):
        A, f, w = full_cross(x, y, e, D)
        lower = train.training_score(w, g, k) * f
        ts = terminal(A, w, e, g, k, 17, angle)
        projected = {m: f * la.svdvals(ts[m]).sum() for m in [8, 9, 10, 11, 13, 14, 15, 16, 17]}
        for ell, r in [(1e-12, 30), (1e-18, 34), (1e-18, 44)]:
            eps = coefficients(ell, r)[1]
            candidates = {
                m: (1 - eps) * (v - ell * f * sum(math.comb(n, j) for j in range(m + 1)))
                for m, v in projected.items()
            }
            m = max(candidates, key=candidates.get)
            record(phase='rational_check', mode=mode, n=n, D=D, hs=f, raw=lower,
                ell=ell, r=r, m=m, angle=angle, projected=projected, rank=sum((math.comb(n, j) for j in range(m + 1))),
                lower=candidates[m])
