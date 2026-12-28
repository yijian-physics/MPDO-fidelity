"""Extra control on a different, deliberately low-input-bond pair.

The 128-site high-bond states are rounded ONCE to bond four and normalized
before either method. All product virtual indices (4*4=16) of the cross
operator for that new pair are retained. This is separate from the main
timed benchmark and is not an estimate for the high-bond reference pair.
"""
from base import np, compress, read, time0, record
from lm import solve, audit, coefficients, seed
from cross import frob
from mpdo_bounds import lower_bound, upper_bound
from ladder import expand


def make(x, y, e):
    # No zip-up or cap on M. Work directly in the two spin projectors.
    w = []
    for a, b in zip(x, y):
        w.append(np.stack([np.kron(a[:, s], b[:, s]) for s in range(2)]))
    proj = (e[:, :, None] * e[:, None, :]).reshape(2, 4)
    sites = [proj.T @ a.transpose(1, 0, 2) for a in w]
    hs = frob(sites)
    # Spread the normalization over the lattice to avoid ill-scaled prefixes.
    factor = hs ** (-1 / len(x))
    return ([z * factor for z in w], [z * factor for z in sites], hs)


def test(n=128):
    x, y, e, _ = read(n)
    x, y = (compress(x, 4), compress(y, 4))
    time0()
    lo = lower_bound(x, y, e, memory=3, sweeps=(12, 8, 5), b_train=7, b_eval=(8, 9), chi=4, cap=16)
    hi = upper_bound(x, y, e, stages=((8, 10, 4, 6), (16, 14, 4, 6)))
    record(phase='LZ', n=n, input_bond=4, lower=lo.raw, upper=hi.raw, lower_training=lo.training_score)
    time0()
    A, w, scale = make(x, y, e)
    assert abs(frob(w) - 1) < 1e-11
    norm, err, c, a = coefficients(1e-12, 30)
    keep = [None] * len(c)
    poles = np.zeros(len(c))
    for h, (chi, passes) in enumerate([(6, 8), (10, 10)]):
        env = None
        uc = 0
        check = 0
        for j in range(len(c) - 1, -1, -1):
            if h == 0:
                if not keep[-1]:
                    X = seed(w, chi)
            else:
                X = expand(keep[j], chi)
                env = None
            v, s, d, env = solve(A, X, e, c[j], passes, 1e-06, env)
            check = max(check, abs(audit(A, X, e, c[j]) / v - 1))
            assert d[0] == 0 and check < 0.001
            if v > poles[j]:
                keep[j] = X.copy()
                poles[j] = v
            uc += int(abs(s[-2] / s[-1] - 1) > 1e-06)
        record(phase='LM', chi=chi, D=16, hs=scale, n=n, input_bond=4, estimate=scale * norm * (1 + a @ poles),
            unconverged=uc, recheck=check)


if __name__ == '__main__':
    test()
