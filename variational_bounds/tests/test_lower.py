"""Compare the tied circuit with direct dense contractions on small chains."""

import unittest

import numpy as np

from mpdo_bounds import _lower_train as train
from mpdo_bounds.common import dephasing
from mpdo_bounds.lower import lower_bound, score_circuit


def amplitudes(chain):
    state = chain[0]
    for site in chain[1:]:
        state = np.tensordot(state, site, axes=1)
    return state.ravel()


def random_state(rng, n, bond):
    bonds = [1] + [bond] * (n - 1) + [1]
    state = [rng.normal(size=(a, 2, b)) for a, b in zip(bonds, bonds[1:])]
    state[-1] /= np.linalg.norm(amplitudes(state))
    return state


def dense_cross(x, y, env):
    basis = np.ones((1, 1))
    for _ in x:
        basis = np.kron(basis, env)
    return (amplitudes(x)[:, None] * basis).T @ (amplitudes(y)[:, None] * basis)


def dense_score(cross, gates, memory):
    """Explicitly build the forward unitary and trace out its emitted bits."""
    size = len(cross)
    r = 1 << memory
    v = np.eye(size)
    for i, gate in enumerate(gates):
        state = v.reshape(1 << i, r, 2, -1, size)
        v = np.einsum("dmeu,pueqi->pdmqi", gate.reshape(2, r, 2, r), state)
    v = v.reshape(size, size)
    emitted = 1 << len(gates)
    terminal = size // emitted
    folded = (v @ cross @ v.T).reshape(emitted, terminal, emitted, terminal)
    z = np.trace(folded, axis1=0, axis2=2)
    return np.linalg.svd(z, compute_uv=False).sum()


class LowerBoundTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(247)
        self.x = random_state(rng, 8, 3)
        self.y = random_state(rng, 8, 2)
        self.env = dephasing(0.23)
        self.inputs = self.x, self.y, self.env

    def test_fitted_prefix_against_dense_unitary(self):
        result = lower_bound(
            *self.inputs, memory=1, sweeps=(2, 2), b_train=3, b_eval=(3, 4),
            chi=2, cap=3, theta=0.01,
        )
        cross = dense_cross(*self.inputs)
        raw = dense_score(cross, result.gates, result.memory)
        self.assertAlmostEqual(result.raw, raw, places=12)
        replay = score_circuit(*self.inputs, result.gates, result.memory)
        self.assertAlmostEqual(replay, raw, places=12)
        self.assertAlmostEqual(result.value, np.cos(np.arccos(raw) + 0.01), places=12)
        self.assertLessEqual(raw, np.linalg.svd(cross, compute_uv=False).sum() + 1e-12)
        self.assertLess(result.orthogonality_error, 1e-12)
        self.assertGreaterEqual(result.scores[4] + 1e-12, result.scores[3])

    def test_lift_preserves_overlap_with_zero_extra_sweeps(self):
        opts = dict(memory=1, b_train=3, b_eval=3)
        narrow = lower_bound(*self.inputs, sweeps=(2,), **opts)
        lifted = lower_bound(*self.inputs, sweeps=(2, 0), **opts)
        self.assertAlmostEqual(narrow.raw, lifted.raw, places=12)

    def test_one_sweep_with_lossless_training_ranks(self):
        # Here the largest possible cross bond is 3 * 2 = 6.
        opts = dict(memory=2, b_train=3, b_eval=3, chi=4, cap=9)
        initial = lower_bound(*self.inputs, sweeps=(0,), **opts)
        updated = lower_bound(*self.inputs, sweeps=(1,), **opts)
        self.assertGreater(updated.raw, initial.raw)
        self.assertAlmostEqual(updated.training_score, updated.raw, places=12)

    def test_empty_prefix_exact_and_large_angle_saturates(self):
        exact = np.linalg.svd(dense_cross(*self.inputs), compute_uv=False).sum()
        result = lower_bound(
            *self.inputs, memory=2, sweeps=(0,), b_train=8, b_eval=8, theta=np.pi
        )
        self.assertAlmostEqual(result.raw, exact, places=12)
        self.assertEqual(result.value, 0.0)

    def test_zero_cross_and_empty_suffix(self):
        x = [np.array([1.0, 0.0]).reshape(1, 2, 1)] * 4
        y = [np.array([0.0, 1.0]).reshape(1, 2, 1)] * 4
        opts = dict(memory=1, sweeps=(1,), b_train=1, b_eval=1)
        self.assertEqual(lower_bound(x, y, self.env, **opts).raw, 0.0)
        self.assertAlmostEqual(lower_bound(x, x, self.env, **opts).raw, 1.0)

    def test_four_site_pilot(self):
        keep = (1, 2, 4, 5)
        # Tracing even one of these four Z operators gives zero.
        mpo = [np.diag([1.0, -1.0 if j in keep else 1.0]).reshape(1, 4, 1)
               for j in range(10)]
        gates, sites = train.pilot_start(mpo)
        self.assertEqual(sites, keep)
        self.assertEqual(len(gates), 2)
        for g in gates:
            np.testing.assert_array_equal(g.T @ g, np.eye(32))

    def test_invalid_width_and_nonorthogonal_gate_rejected(self):
        with self.assertRaises(ValueError):
            lower_bound(*self.inputs, memory=2, sweeps=(1, 2), b_train=2, b_eval=4)
        with self.assertRaises(ValueError):
            score_circuit(*self.inputs, [2 * np.eye(4)], memory=1)


if __name__ == "__main__":
    unittest.main()
