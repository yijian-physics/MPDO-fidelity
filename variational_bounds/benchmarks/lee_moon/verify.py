"""Independent checks for the cross MPO, local normal equations and readouts.

Run from this directory after running prep.py.
The lifted small matrices below use the error vectors directly. No other
solver's estimated value is used to tune the benchmark.
"""
from base import DATA, np, la, read
from cross import unfold, full_cross
from lm import solve, seed, audit, dense, coefficients, edge, inject, update, local
from ladder import expand
from audit_cut import selftest


def state(v):
    z = np.ones((1, 1))
    for j in v:
        z = (z @ j.reshape(len(j), -1)).reshape(-1, j.shape[2])
    return z.ravel()


def raw(n):
    x, y, e, _ = read(n)
    ev = np.ones((1, 1))
    for _ in x:
        ev = np.kron(ev, e)
    return ev.T @ ((state(x) * state(y))[:, None] * ev)


def check_cross():
    for n in (4, 6, 8, 10):
        x, y, e, _ = read(n)
        A, f, w = full_cross(x, y, e, 2 ** (n // 2))
        M = raw(n)
        assert la.norm(M - f * unfold(w)) < 1e-12
        d = abs(la.eigvalsh(M))
        s = np.load(DATA / ('spectrum_%d.npy' % n))
        discrepancy = np.max(abs(np.sort(d)[len(s):] - np.sort(s)))
        assert discrepancy < 1e-12
        print('exact-cross', n, 'max |delta s|', discrepancy, 'F', s.sum(), flush=True)
        if n == 10:
            print('N=10 exact rational estimate', dense(s, f, 1e-07, 18)[0])
            assert abs(dense(s, f, 1e-07, 18)[0] - 0.6097363198918765) < 1e-11


def test_local():
    # Independently form the linear map from one local tensor to the dense
    # operator X, then solve the dense least squares problem directly.
    n = 4
    k = 2
    x, y, e, _ = read(n)
    A, f, w = full_cross(x, y, e, 4)
    M = raw(n) / f
    X = seed(w, 3)
    for i in range(k):
        a = X[i]
        q, t = np.linalg.qr(a.reshape(-1, a.shape[-1]))
        X[i] = q.reshape(a.shape)
        X[i + 1] = (t @ X[i + 1].reshape(len(t), -1)).reshape(X[i + 1].shape)
    left = edge()
    right = edge()
    K = e @ e.T
    for j in range(k):
        left = update(inject(left, A[j], K), X[j], e)
    for j in range(n - 1, k, -1):
        right = update(inject(right, A[j].transpose(0, 2, 1), K), X[j].transpose(2, 1, 0), e)
    mats = []
    for u in np.eye(X[k].size):
        Y = X.copy()
        Y[k] = u.reshape(X[k].shape)
        mats.append(unfold(Y))
    B = np.stack(mats)
    P = B.reshape(len(B), -1)
    np.testing.assert_allclose(P @ P.T, np.eye(len(P)), atol=1e-11)
    T = (M @ B).reshape(len(B), -1)
    for c in (0.7, 0.001, 1e-07):
        z, val = local(inject(left, A[k], K), right, e, np.linalg.inv(e), np.linalg.inv(K), c, [0, 0])
        exact = la.solve(T @ T.T + c * (P @ P.T), P @ M.ravel())
        diff = la.norm(z.ravel() - exact) / la.norm(exact)
        assert diff < 1e-08
        print('local relative tensor error', c, diff)
    # Sufficient rank gives the full resolvent traces. These compare every
    # term to the analytic singular-value sum for a genuinely dense M.
    s = abs(la.eigvalsh(M))
    for c in (0.3, 0.001, 1e-07):
        sol = expand(seed(w, 4), 16)
        v, _, diag, _ = solve(A, sol, e, c, 4)
        ref = sum(s * s / (s * s + c))
        assert abs(v - ref) < 2e-09 and diag[0] == 0
        Y = unfold(sol)
        independent = 2 * np.sum(Y * M) - la.norm(M @ Y) ** 2 - c * la.norm(Y) ** 2
        assert abs(v - independent) < 2e-09 and abs(v - audit(A, sol, e, c)) < 2e-09
        print('dense resolvent, full-rank sweep', c, ref, v)
    # Neither low rank nor incomplete convergence should beat the exact
    # quadratic maximum, up to roundoff.
    for n in [6, 8]:
        x, y, e, _ = read(n)
        A, f, w = full_cross(x, y, e, 2 ** (n // 2))
        M = raw(n) / f
        s = abs(la.eigvalsh(M))
        for c in (0.3, 0.001, 1e-07):
            sol = seed(w, 6)
            v, hist, diag, _ = solve(A, sol, e, c, 4)
            Y = unfold(sol)
            val = 2 * np.sum(Y * M) - la.norm(M @ Y) ** 2 - c * la.norm(Y) ** 2
            assert abs(val - v) < 1e-07 and val <= sum(s * s / (s * s + c)) + 1e-08 and (min(np.diff(hist)) > -1e-08)


def equioscillation():
    # Phi(ell/dn(j K'/(2r+1))) alternates at the known extremal points.
    import mpmath as mp
    for ell, r in [(1e-07, 18), (1e-10, 26), (1e-12, 30), (1e-18, 44), (1e-18, 34), (1e-12, 20)]:
        norm, eps, c, a = coefficients(ell, r)
        with mp.workdps(80):
            ell0 = mp.mpf(str(ell))
            m = 1 - ell0 ** 2
            K = mp.ellipk(m)
            pts = np.array([float(ell0 / mp.ellipfun('dn', j * K / (2 * r + 1),
                m)) for j in range(2 * r + 2)])
        Z = norm * pts * (1 + (a[None, :] / (pts[:, None] ** 2 + c[None, :])).sum(axis=1))
        error = np.max(abs(Z - 1 - eps * (-1.0) ** (np.arange(len(pts)) + 1)))
        assert error < 2e-12
        print('partial fractions checked at extrema', ell, r, error)


if __name__ == '__main__':
    equioscillation()
    check_cross()
    test_local()
    selftest()
    print('Dense verification of the projected readout passed.')
