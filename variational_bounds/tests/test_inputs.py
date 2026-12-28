"""Input conventions, packaged data and command-line presets."""

import json
import unittest

import numpy as np

from mpdo_bounds import CASES, dephasing, load_case
from mpdo_bounds.__main__ import _lower_settings, _upper_stages, run_case
from mpdo_bounds.common import validate


class TestInputs(unittest.TestCase):
    def test_installed_inputs(self):
        self.assertEqual(len(CASES), 8)
        for name, (_, n, _) in CASES.items():
            with self.subTest(name=name):
                x, y, env, theta = validate(*load_case(name))
                self.assertEqual(len(x), n)
                if name[0] in "QT":
                    self.assertEqual(theta, 0)
                    for i in range(n):
                        sign = -1 if n // 4 <= i < 3 * n // 4 else 1
                        np.testing.assert_array_equal(x[i][:, 0], y[i][:, 0])
                        np.testing.assert_array_equal(sign * x[i][:, 1], y[i][:, 1])
                else:
                    self.assertGreater(theta, 0)
        np.testing.assert_allclose(load_case("Q_64_q20")[2], dephasing(0.2))

    def test_quick_json(self):
        result = run_case("X_24")
        self.assertTrue(0 < result["lower"] <= result["upper"] <= 1)
        self.assertEqual(result["preset"], "quick")
        self.assertLess(result["upper_history"][0]["reverse_error"], 1e-10)
        json.dumps(result, allow_nan=False)

    def test_long_chain_schedules(self):
        self.assertEqual(len(_upper_stages("Z_64", True)), 6)
        self.assertEqual(len(_upper_stages("T_64", True)), 5)
        self.assertEqual(len(_upper_stages("Q_64_q20", True)), 4)
        self.assertEqual(len(list(_lower_settings("X_64", True))), 1)
        self.assertEqual(len(list(_lower_settings("Q_64", True))), 2)

    def test_invalid_data(self):
        site = np.array([1., 0.]).reshape(1, 2, 1)
        with self.assertRaises(ValueError):
            dephasing(float("nan"))
        for bad in ([], [site * 2], [site.astype(complex)], [site, site],
                    [site.T.repeat(2, axis=2)], [site * np.nan]):
            with self.assertRaises(ValueError):
                validate([site], bad, np.eye(2), 0.)
        with self.assertRaises(ValueError):
            validate([site], [site], np.ones((2, 2)), 0.)


if __name__ == "__main__":
    unittest.main()
