"""One-site Lee-Moon variational linear solves for real dephasing.

S. Lee and E.-G. Moon, arXiv:2606.11882v1, Eqs. (1)-(7), App. A.
We work with root fidelity and normalize by the Frobenius norm, a safe
upper bound on the spectral radius. Use eigenvalue normalization for
special dense checks only. The normalization is restored on output.
"""
import math, sys
from base import np, la, compress, read, record, time0
from cross import full_cross, reflect, frob
import mpmath as mp


def coefficients(ell, r):
    # Partial fractions of the type (2r+1,2r) sign approximant.
    with mp.workdps(max(55, 30 + 2 * int(abs(math.log10(float(ell)))))):
        ell = mp.mpf(str(ell))
        m = 1 - ell ** 2
        K = mp.ellipk(m)

        def c(i):
            u = i * K / (2 * r + 1)
            return (ell * mp.ellipfun('sn', u, m) / mp.ellipfun('cn', u, m)) ** 2
        num = [c(i) for i in range(2, 2 * r + 1, 2)]
        den = [c(i) for i in range(1, 2 * r, 2)]

        def raw(v):
            return v * mp.fprod(((v * v + a) / (v * v + b) for a, b in zip(num, den)))
        norm = 2 / (raw(1) + raw(ell))
        err = abs(raw(1) * norm - 1)
        weights = [mp.fprod((a - b for a in num)) / mp.fprod((x - b for x in den if x != b)) for b in den]
        assert min(weights) > 0
        for x in (mp.mpf(1), ell, mp.sqrt(ell), ell / 100):
            assert mp.almosteq(
                1 + sum(w / (x * x + b) for w, b in zip(weights, den)),
                raw(x) / x, rel_eps=mp.mpf('1e-30'),
            )
        return (float(norm), float(err), np.array(den, dtype=float), np.array(weights, dtype=float))


def dense(s, scale, ell, r):
    norm, err, c, a = coefficients(ell, r)
    sq = (s / scale) ** 2
    poles = (sq[None, :] / (sq[None, :] + c[:, None])).sum(axis=1)
    return (norm * scale * (sq.sum() + a @ poles), poles)


def edge():
    return (np.ones((1, 1, 1, 1)), np.ones((1, 1)))


def inject(left, W, k):
    # A_s[a,b] are W. K_st = e_s dot e_t. Both input and output
    # physical matrix legs of M are indexed by the same spin s.
    G, L = left
    _, a, b = W.shape
    u = L.shape[-1]
    l = W.transpose(0, 2, 1) @ L
    # T_st[b,d,p,q] = sum_ac W_s[a,b] G[a,c,p,q] W_t[c,d] K_st
    v = (W.transpose(0, 2, 1) @ G.reshape(a, -1)).reshape(2, b, a, u * u)
    t = np.empty((3, b * b, u * u))
    for j, (s, h) in enumerate(((0, 0), (0, 1), (1, 1))):
        t[j] = (W[h].T @ v[s]).reshape(b * b, -1) * k[s, h]
    return (t, l)


def update(part, X, e):
    # X is shaped (left, row * 2 + column, right).
    t, l = part
    b, u = l.shape[1:]
    v = X.shape[2]
    x = X.reshape(u, 2, 2, v)
    z = (e @ x.reshape(u, 2, -1)).transpose(1, 0, 2).reshape(2, u, 2, v)
    # linear overlap with M
    vlin = (z.transpose(0, 1, 3, 2) @ e[:, None, :, None]).reshape(2, u, v)
    newl = l[0] @ vlin[0] + l[1] @ vlin[1]

    def pair(s, h):
        return (
            z[s].transpose(0, 2, 1).reshape(u * v, 2)
            @ z[h].transpose(0, 2, 1).reshape(u * v, 2).T
        ).reshape(u, v, u, v).transpose(0, 2, 1, 3).reshape(u * u, v * v)

    cross = (t[1] @ pair(0, 1)).reshape(b, b, v, v)
    base = (t[0] @ pair(0, 0) + t[2] @ pair(1, 1)).reshape(b, b, v, v)
    gram = base + cross + cross.transpose(1, 0, 3, 2)
    return ((gram + gram.transpose(1, 0, 3, 2)) * 0.5, newl)


def equation(part, right, e):
    T, L = part
    G, R = right
    b, u = L.shape[1:]
    v = R.shape[-1]
    n = u * v
    # variables in the basis e X. The shift metric is then K^-1.
    prods = (T.transpose(0, 2, 1) @ G.reshape(b * b, -1)).reshape(3, u, u, v, v)
    z = prods.transpose(0, 1, 3, 2, 4).reshape(3, n, n)
    h = np.empty((2 * n, 2 * n))
    h[:n, :n] = z[0]
    h[n:, n:] = z[2]
    h[:n, n:] = z[1]
    h[n:, :n] = z[1].T
    rhs = (L.transpose(0, 2, 1) @ R).reshape(2, n, 1) * e[:, None, :]
    return (h, rhs.reshape(2 * n, 2))


def local(part, right, e, inv, kinv, c, diag):
    H, b = equation(part, right, e)
    n = len(H) // 2
    H.flat[::2 * n + 1] += c * kinv[0, 0]
    H[:n, n:].flat[::n + 1] += c * kinv[0, 1]
    H[n:, :n].flat[::n + 1] += c * kinv[0, 1]
    h = H
    try:
        cf = la.cho_factor(h, check_finite=False)
        z = la.cho_solve(cf, b, check_finite=False)
    except la.LinAlgError:
        # Mark unstable systems, never hide the number of fallbacks.
        diag[0] += 1
        d, V = la.eigh((H + H.T) / 2, driver='evd', check_finite=False)
        diag[1] = min(diag[1], float(d[0] / max(d[-1], 1e-300)))
        z = V @ (V.T @ b / np.maximum(d, max(c * 0.5, 2e-15 * d[-1]))[:, None])
    u = part[1].shape[-1]
    v = right[1].shape[-1]
    x = (inv @ z.reshape(2, -1)).reshape(2, u, v, 2).transpose(1, 0, 3, 2).reshape(u, 4, v)
    return (x, float((b * z).sum()))


def seed(w, chi):
    # form a right-canonical warm start with room for all local ranks
    return reflect(compress(reflect(w), chi, tol=0.0, normalize=True))


def right_env(A, x, e, k):
    right = edge()
    store = [right]
    for i in range(len(A) - 1, 0, -1):
        right = update(inject(right, A[i].transpose(0, 2, 1), k), x[i].transpose(2, 1, 0), e)
        store.append(right)
    return store


def solve(A, x, e, c, passes, tol=1e-06, init=None):
    k = e @ e.T
    inv = np.linalg.inv(e)
    kinv = np.linalg.inv(k)
    start = right_env(A, x, e, k) if init is None else init
    diag = [0, 0.0]
    prev = None
    vals = []
    alt = [m.transpose(0, 2, 1) for m in A[::-1]]
    for step in range(passes):
        l = edge()
        back = [l]
        forward = step % 2 == 0
        for i, W in enumerate(A if forward else alt):
            right = start.pop()
            partial = inject(l, W, k)
            z, val = local(partial, right, e, inv, kinv, c, diag)
            if i < len(A) - 1:
                u = z.shape[0]
                q, _ = np.linalg.qr(z.reshape(4 * u, -1))
                z = q.reshape(u, 4, -1)
                l = update(partial, z, e)
                back.append(l)
            if forward:
                x[i] = z
            else:
                x[-i - 1] = z.transpose(2, 1, 0).copy()
        start = back
        vals.append(val)
        if not np.isfinite(val) or val < 0:
            raise ArithmeticError('unstable objective')
        rel = abs(1 - prev / val) if prev is not None else 1.0
        if not forward and rel < tol:
            break
        prev = val
    # The center is optimized exactly, giving b.T H^-1 b. Both legs of
    # the objective can also be independently contracted via audit().
    assert not forward
    return (val, vals, diag, start)


def audit(A, x, e, c):
    k = e @ e.T
    left = edge()
    gram = np.ones((1, 1))
    for a, v in zip(A, x):
        left = update(inject(left, a, k), v, e)
        gram = sum((q.T @ gram @ q for q in v.transpose(1, 0, 2)))
    return left[1].item() * 2 - left[0].item() - c * gram.item()


def run(n, D, chi, ell, r, passes, refine=2, way='down', tol=1e-06, check=False):
    x, y, e, theta = read(n)
    assert passes >= 2 and passes % 2 == 0
    time0()
    A, scale, w = full_cross(x, y, e, D, refine)
    norm, err, c, a = coefficients(ell, r)
    tag = dict(n=n, method='LM', D=D, chi=chi, ell=ell, r=r, passes=passes,
        refine=refine, way=way, tol=tol)
    record(**tag, phase='start', hs=scale, norm=frob(w), uniform_error=err)
    X = seed(w, chi)
    pol = np.zeros(r)
    total = 0
    fails = 0
    unconv = 0
    env = None
    for j in range(r - 1, -1, -1) if way == 'down' else range(r):
        value, vals, diag, env = solve(A, X, e, c[j], passes, tol, env)
        total += len(vals)
        fails += diag[0]
        conv = abs(1 - vals[-2] / vals[-1])
        unconv += int(conv >= tol)
        pol[j] = value
        record(**tag, phase='pole', pole=j, shift=c[j], value=value, w=a[j],
            term=scale * norm * a[j] * value, hist=vals, rel=conv, fail=diag,
            applied_check=audit(A, X, e, c[j]) / value - 1 if check else None)
    record(**tag, phase='end', estimate=scale * norm * (1 + a @ pol), hs=scale,
        fail=fails, nonconverged=unconv, steps=total)


if __name__ == '__main__':
    n, D, chi = map(int, sys.argv[1:4])
    ell = float(sys.argv[4])
    r, passes = map(int, sys.argv[5:7])
    run(n, D, chi, ell, r, passes, way=sys.argv[7] if len(sys.argv) > 7 else 'down',
        check='check' in sys.argv)
