"""Small dense checks of the product-plus-residual algorithm."""

import unittest

import numpy as np

from mpdo_bounds import dephasing
from mpdo_bounds._upper_contractions import Gram
from mpdo_bounds.upper import _rescale, _scalars, upper_bound


def _dense(chain):
    """Contract either MPS or MPO tensors with open boundaries."""
    block = chain[0]
    for site in chain[1:]:
        block = np.tensordot(block, site, axes=1)
    block = block[0, ..., 0]
    if chain[0].ndim == 3:
        return block.ravel()
    axes = list(range(block.ndim))
    return block.transpose(axes[::2] + axes[1::2]).reshape(2**len(chain), -1)


def _mps(rng, bonds):
    chain = [rng.normal(size=(l, 2, r)) for l, r in zip(bonds, bonds[1:])]
    chain[-1] /= np.linalg.norm(_dense(chain))
    return chain


def _fuse(mpo):
    return [site.reshape(len(site), 4, -1) for site in mpo]


class TestUpper(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(74)
        self.x = _mps(self.rng, (1, 2, 3, 3, 2, 1))
        self.y = _mps(self.rng, (1, 2, 4, 3, 2, 1))
        self.env = dephasing(0.15)
        lift = self.env
        for _ in self.x[1:]:
            lift = np.kron(lift, self.env)
        self.b = _dense(self.x)[:, None] * lift
        self.target = _dense(self.y)[:, None] * lift

    def test_four_networks(self):
        def random_mpo(bonds):
            return [self.rng.normal(size=(l, 2, 2, r)) / 2
                    for l, r in zip(bonds, bonds[1:])]

        def lift(chain):
            return _fuse([t[:, :, None, :] * self.env[None, :, :, None] for t in chain])

        a = random_mpo((1, 2, 4, 3, 1, 1))
        c = random_mpo((1, 1, 2, 2, 3, 1))
        ab = _dense(a) @ self.b
        ac = _dense(a).T @ _dense(c)
        expected = (np.sum(ab**2), np.sum(_dense(c)**2),
                    np.sum(ac**2), np.sum(self.target * ac))
        for forward in (False, True):
            actual = _scalars(lift(self.x), lift(self.y), _fuse(a), _fuse(c), forward)
            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)

    def test_local_gram_matches_explicit_matrix(self):
        # The left and right environments are Gram matrices of the two
        # pairs of virtual bonds. Only this tiny test forms the full action.
        def environment(c, a):
            z = self.rng.normal(size=(c, a, 5))
            return np.einsum("uxp,vyp->uvxy", z, z)

        left = environment(2, 3)
        right = environment(3, 2)
        fixed = self.rng.normal(size=(2, 2, 2, 3))
        action = Gram(left.reshape(4, 3, 3), right.reshape(9, 2, 2), fixed)
        matrix = np.einsum(
            "uvab,uiqk,vjql,klmn,st->aismbjtn",
            left, fixed, fixed, right, np.eye(2), optimize=True,
        ).reshape(24, 24)
        z = self.rng.normal(size=(3, 2, 2, 2))
        np.testing.assert_allclose(action(z).ravel(), matrix @ z.ravel(), atol=1e-12)
        diagonal = np.broadcast_to(action.diag, z.shape)
        np.testing.assert_allclose(diagonal.ravel(), matrix.diagonal(), atol=1e-12)

    def test_witness_on_full_inputs(self):
        # Training keeps just one first-MPS bond in stage one.
        stages = ((3, 2, 1, 1), (5, 4, 2, 2))
        result = upper_bound(self.x, self.y, self.env, theta=0.01, stages=stages)
        a, c = _dense(result.A), _dense(result.C)
        product = np.linalg.norm(a @ self.b) * np.linalg.norm(c)
        residual = np.linalg.norm(self.target - a.T @ c)
        exact = np.linalg.svd(self.b.T @ self.target, compute_uv=False).sum()
        best = result.history[result.stage - 1]
        self.assertAlmostEqual(product, best.product, places=12)
        self.assertAlmostEqual(residual, best.residual, places=12)
        self.assertAlmostEqual(product + residual, result.raw, places=12)
        self.assertGreaterEqual(result.raw + 1e-12, exact)
        self.assertLess(result.raw, 1)
        self.assertAlmostEqual(result.raw, min(s.raw for s in result.history))
        self.assertAlmostEqual(result.value, np.cos(np.arccos(result.raw) - 0.01))
        self.assertTrue(all(s.reverse_error < 1e-12 for s in result.history))

    def test_scale(self):
        # g0 <= sqrt(n1*n2) gives the trivial bound at zero scale.
        self.assertEqual(_rescale(1, 1, 1, 0.5), (1., 0., 1., 0.))
        # An exact factorization reaches the kink at zero residual.
        self.assertEqual(_rescale(1, 1, 4, 2), (0.5, 0.5, 0., 0.5))

    def test_small_chain_and_angle_saturation(self):
        x = [np.array([1., 0.]).reshape(1, 2, 1)]
        y = [np.array([0., 1.]).reshape(1, 2, 1)]
        result = upper_bound(x, y, self.env, theta=np.pi, stages=((2, 2, 2, 1),))
        self.assertEqual(result.value, 1.)
        self.assertLess(result.raw, 1.)

    def test_invalid_budget(self):
        for invalid in ((), ((0, 1, 2, 1),), ((4, 4, 2, 1), (3, 4, 2, 1))):
            with self.assertRaises(ValueError):
                upper_bound(self.x, self.y, self.env, stages=invalid)


if __name__ == "__main__":
    unittest.main()
