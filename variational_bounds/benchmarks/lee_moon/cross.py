"""Build the symmetric cross MPO with a controlled cap but no input MPS truncation.

The physical two-dimensional orthonormal subspace spans the two local
projectors e_s e_s^T. Each internal MPS has shape (in,2,out). Projection
onto that subspace is exact. Virtual bond truncation generally is not.
"""
from base import np, la, compress


def physical(e):
    rows = (e[:, :, None] * e[:, None, :]).reshape(2, 4)
    q, r = np.linalg.qr(rows.T)
    return (r.T, q.T)


def project(l, x, y):
    # l[p,a,b] times X[a,s,c] Y[b,s,d] -> tensor [p,s,c,d]
    return np.stack([x[:, s, :].T @ l @ y[:, s, :] for s in (0, 1)], axis=1)


def boundary():
    return np.ones((1, 1, 1))


def zipup(x, y, h, cap):
    # Right canonical input, sweep left to right. A subsequent alternating
    # projection removes most of the bias from intermediate truncations.
    l = boundary()
    w = []
    for i, (a, b) in enumerate(zip(x, y)):
        p = project(l, a, b)
        z = (h.T @ p.reshape(len(l), 2, -1)).reshape(len(l) * 2, -1)
        if i == len(x) - 1:
            w.append(z.reshape(len(l), 2, 1))
            break
        if z.shape[1] > 256 and z.shape[1] > z.shape[0] * 4:
            d, u = la.eigh(z @ z.T, driver='evd', check_finite=False)
            rank = min(cap, max(1, int(np.count_nonzero(d > 1e-19 * d[-1]))))
            u = u[:, -rank:][:, ::-1].copy()
        else:
            u, s, _ = la.svd(z, full_matrices=False, check_finite=False)
            rank = min(cap, max(1, int(np.count_nonzero(s > 1e-14 * s[0]))))
            u = u[:, :rank].copy()
        w.append(u.reshape(len(l), 2, rank))
        l = (u.T @ z).reshape(rank, a.shape[-1], b.shape[-1])
    return w


def reflect(a):
    return [b.transpose(2, 1, 0).copy() for b in reversed(a)]


def overlap_step(l, a, b, u, h):
    z = project(l, a, b).reshape(len(l), 2, -1)
    return ((h @ u).reshape(len(l) * 2, -1).T @ z.reshape(len(l) * 2, -1)).reshape(-1, a.shape[-1], b.shape[-1])


def refine(x, y, w, h, passes):
    if not passes:
        return w
    l = boundary()
    cache = [l]
    for a, b, u in zip(x[:-1], y[:-1], w[:-1]):
        l = overlap_step(l, a, b, u, h)
        cache.append(l)
    for j in range(passes):
        x, y, w = map(reflect, (x, y, w))
        l = boundary()
        back = [l]
        for i, (a, b) in enumerate(zip(x, y)):
            r = cache.pop()
            p = project(l, a, b).reshape(len(l), 2, -1)
            z = (h.T @ p).reshape(2 * len(l), -1) @ r.reshape(len(r), -1).T
            if i + 1 == len(w):
                w[i] = z.reshape(len(l), 2, 1)
                break
            q, _ = np.linalg.qr(z)
            w[i] = q.reshape(len(l), 2, -1)
            l = (q.T @ (h.T @ p).reshape(len(l) * 2, -1)).reshape(-1, a.shape[-1], b.shape[-1])
            back.append(l)
        cache = back
    return reflect(w) if passes % 2 else w


def full_cross(x, y, e, cap, passes=2):
    h, q = physical(e)
    # Transpose left-canonical chains to start from the other boundary.
    x = reflect(compress(x, max((u.shape[-1] for u in x)), tol=0))
    y = reflect(compress(y, max((u.shape[-1] for u in y)), tol=0))
    w = zipup(x, y, h, cap)
    w = refine(x, y, w, h, passes)
    norm = np.linalg.norm(w[0 if passes % 2 else -1])
    w[0 if passes % 2 else -1] /= norm
    w = reflect(w)
    # W[a,i,j,b] = sum_s e[s,i] e[s,j] A[s,a,b]
    inv = np.linalg.inv(h.T)
    tensors = [(inv @ u).transpose(1, 0, 2).copy() for u in w]
    return (tensors, norm, [q.T @ u for u in w])


def frob(w):
    l = np.ones((1, 1))
    for u in w:
        l = sum((z.T @ l @ z for z in u.transpose(1, 0, 2)))
    return float(l.item()) ** 0.5


def unfold(w):
    z = np.ones((1, 1))
    for a in w:
        z = (z @ a.reshape(len(a), -1)).reshape(-1, a.shape[-1])
    return z.reshape([2] * (2 * len(w))).transpose(
        *range(0, 2 * len(w), 2), *range(1, 2 * len(w), 2)
    ).reshape(2 ** len(w), -1)
