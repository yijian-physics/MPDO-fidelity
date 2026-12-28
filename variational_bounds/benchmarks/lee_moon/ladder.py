"""Lee-Moon continuation in chi for each pole, with warm starts and timed checkpoints."""
import sys
from base import np, read, record, time0
from lm import solve, seed, audit, coefficients
from cross import full_cross, frob


def expand(X, chi):
    # Performing full economic QR on the enlarged zero-padded state keeps
    # the old objective feasible. Added directions enlarge the local subspace.
    n = len(X)
    out = []
    for i, x in enumerate(X):
        a = min(chi, 4 ** min(i, n - i))
        b = min(chi, 4 ** min(i + 1, n - 1 - i))
        u = np.zeros((a, 4, b))
        u[:len(x), :, :x.shape[-1]] = x
        out.append(u)
    for j in range(n - 1, 0, -1):
        x = out[j]
        q, r = np.linalg.qr(x.reshape(len(x), -1).T)
        out[j] = q.T.reshape(x.shape).copy()
        out[j - 1] = out[j - 1] @ r.T
    return out


def ladder(n, D, ell, r, stages, refine=2, tol=1e-06):
    x, y, e, theta = read(n)
    time0()
    A, scale, w = full_cross(x, y, e, D, refine)
    norm, err, c, a = coefficients(ell, r)
    tag = dict(n=n, method='LM-ladder', D=D, ell=ell, r=r, refine=refine, tol=tol)
    record(**tag, phase='start', hs=scale, norm=frob(w), uniform_error=err)
    keep = [None] * r
    objectives = np.zeros(r)
    for level, (chi, passes) in enumerate(stages):
        env = None
        meta = dict(**tag, level=level, chi=chi, passes=passes)
        failures = 0
        unconv = 0
        total = 0
        for j in range(r - 1, -1, -1):
            if level:
                X = expand(keep[j], chi)
                env = None
            elif j == r - 1:
                X = seed(w, chi)
            val, vals, diag, env = solve(A, X, e, c[j], passes, tol, env)
            chk = audit(A, X, e, c[j]) / val - 1
            rel = abs(1 - vals[-2] / vals[-1])
            total += len(vals)
            failures += diag[0]
            unconv += int(rel >= tol)
            if not np.isfinite(chk) or abs(chk) > 0.001:
                raise ArithmeticError('failed contraction audit')
            # Only the best completed feasible witness for this pole is retained.
            if val >= objectives[j]:
                objectives[j] = val
                keep[j] = X.copy()
            record(**meta, phase='pole', pole=j, shift=c[j], value=val,
                w=a[j], term=norm * scale * a[j] * val, hist=vals, rel=rel,
                fail=diag, applied_check=chk)
        record(**meta, phase='end', estimate=norm * scale * (1 + a @ objectives),
            hs=scale, steps=total, fail=failures, nonconverged=unconv)


if __name__ == '__main__':
    n, D, ell, r = sys.argv[1:5]
    stages = [tuple(map(int, v.split(','))) for v in sys.argv[5:]]
    ladder(int(n), int(D), float(ell), int(r), stages)
