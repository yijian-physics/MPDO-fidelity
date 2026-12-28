"""Independent dense checks of the optional XXZ upper bound."""
import unittest

import numpy as np
from scipy.linalg import expm

if __package__:
    from . import weighted
else:
    import weighted


def kron(ops):
    result = np.ones((1, 1))
    for op in ops:
        result = np.kron(result, op)
    return result


def dense(cores):
    result = np.ones((1, 1, 1))
    for site in cores:
        result = np.einsum("abl,lijr->aibjr", result, site).reshape(2*len(result), 2*len(result), -1)
    return result[:, :, 0]


def example(n):
    rng = np.random.default_rng(2026)
    x = [rng.normal(size=(3 if i else 1, 2, 3 if i < n-1 else 1)) for i in range(n)]
    x[0] /= weighted._norm(x)
    y = [u.copy() for u in x]
    for site in y[n//4 : 3*n//4]:
        site[:, 1] *= -1
    env = np.array([[np.sqrt(.9), np.sqrt(.1)], [np.sqrt(.9), -np.sqrt(.1)]])
    return x, y, env


class WeightedTests(unittest.TestCase):
    def test_optimization_and_contraction(self):
        n = 8
        x, y, env = example(n)
        w = weighted.fit(x, y, env, sweeps=4)
        result = weighted.score(x, y, env, w)
        first = weighted.score(x, y, env, weighted.fit(x, y, env, sweeps=1))
        self.assertLess(result.upper, first.upper)
        self.assertAlmostEqual(result.coefficients[0], 1., places=9)

        # Reconstruct both purifications, the positive metric and the
        # anti-Hermitian operator without using the transfer code.
        b, target = [dense([np.einsum("aib,ie->aieb", t, env) for t in state])
                     for state in (x, y)]
        exact = np.linalg.svd(b.T @ target, compute_uv=False).sum()
        eye, sx, sz = np.eye(2), np.eye(2)[::-1], np.diag([1., -1.])
        d = kron([expm(h * sz / 2) for h in w.h])
        log_g = sum(w.g[i] * kron([eye]*(i-1) + [sx, sz, sx] + [eye]*(n-i-2))
                    for i in range(1, n - 1))
        h = d @ expm(log_g) @ d
        skew = dense([weighted._operator(t) for t in w.cores])
        np.testing.assert_allclose(skew + skew.T, 0., atol=1.e-12)
        ratio = np.linalg.norm(np.linalg.solve(d, target)) / np.linalg.norm(d @ b)
        k = ratio * result.coefficients[0] * (d @ skew @ d)
        residual = target - k @ b
        value = np.sqrt(np.sum(b * (h @ b)) * np.sum(residual * np.linalg.solve(h, residual)))
        self.assertAlmostEqual(value, result.upper, places=11)
        self.assertLessEqual(exact, result.upper + 1.e-12)
        self.assertLess(result.upper, 1.)

        both = weighted.score(x, y, env, w, reflection=True)
        reverse = np.arange(2**n).reshape([2] * n).T.ravel()
        skew_r = skew[np.ix_(reverse, reverse)]
        a, bcoef = both.coefficients
        residual = target - ratio * d @ (a * skew + bcoef * skew_r) @ d @ b
        value = np.sqrt(np.sum(b * (h @ b)) * np.sum(residual * np.linalg.solve(h, residual)))
        self.assertAlmostEqual(value, both.upper, places=11)
        self.assertLessEqual(both.upper, result.upper + 1.e-12)

    def test_reject_incompatible_inputs(self):
        x, y, env = example(4)
        w = weighted.fit(x, y, env, sweeps=1)
        with self.assertRaises(ValueError):
            weighted.score(x, x, env, w)
        w.cores[-1][~weighted._mask(*w.charges[-2:])] = 1.
        with self.assertRaises(ValueError):
            weighted.score(x, y, env, w)

    def test_checkpoint_structure(self):
        for name in weighted.CHECKPOINTS:
            weighted.load_witness(name).check(64)
        w = weighted.load_witness()
        self.assertEqual(max(map(len, w.charges)), 52)
        np.testing.assert_allclose(weighted.fields(64), [w.h, w.g])


if __name__ == "__main__":
    unittest.main()
