"""Independent dense verification of the optional two-window measurement."""

import unittest

import numpy as np

from mpdo_bounds import dephasing

if __package__:
    from .fixed_blocks import fixed_blocks
else:
    from fixed_blocks import fixed_blocks


def _example(rng):
    mps = [rng.normal(size=(1 if i == 0 else 2, 2, 1 if i == 7 else 2))
           for i in range(8)]
    v = mps[0]
    for site in mps[1:]:
        v = np.tensordot(v, site, axes=1)
    norm = np.linalg.norm(v)
    mps[0] /= norm
    return mps, v.ravel() / norm


class TestWindows(unittest.TestCase):
    def test_different_measurements(self):
        rng = np.random.default_rng(351)
        x, psi = _example(rng)
        y, phi = _example(rng)
        env = dephasing(0.2)
        vecs = np.ones((1, 1))
        for _ in x:
            vecs = np.kron(vecs, env)
        cross = vecs.T @ ((psi * phi)[:, None] * vecs)
        exact = np.linalg.svd(cross, compute_uv=False).sum()
        angle = 0.31
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        window = np.kron(rotation, rotation)

        def reflect(weights, cutoff):
            cols = [j for j in range(4) if j.bit_count() <= cutoff]
            subspace = window[:, cols]
            vals, basis = np.linalg.eigh(subspace.T @ weights @ subspace)
            neg = subspace @ basis[:, vals < 0]
            reflection = np.eye(4) - 2 * neg @ neg.T
            np.testing.assert_allclose(reflection @ reflection, np.eye(4), atol=1e-13)
            return reflection

        # N=8, width=2. Trace away the three untouched regions of lengths 1,2,1.
        full = cross.reshape(2, 4, 4, 4, 2, 2, 4, 4, 4, 2)
        pair = np.einsum("abcdeafcge->bdfg", full)
        for cutoff in (0, 1, 2):
            right = reflect(np.einsum("bdbg->dg", pair), cutoff)
            left = reflect(np.einsum("bdfg,dg->bf", pair, right), cutoff)
            dense = abs(np.einsum("bdfg,bf,dg", pair, left, right))
            result = fixed_blocks(x, y, env, width=2, cutoff=cutoff, angle=angle)
            self.assertAlmostEqual(result.raw, dense, places=12)
            self.assertLessEqual(result.raw, exact + 1e-12)
            self.assertLess(result.reverse_error, 1e-12)

    def test_overlapping_windows(self):
        x, _ = _example(np.random.default_rng(7))
        with self.assertRaises(ValueError):
            fixed_blocks(x, x, dephasing(0.1), width=6)


if __name__ == "__main__":
    unittest.main()
