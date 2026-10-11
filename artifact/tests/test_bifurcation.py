import unittest

from mta_revision.bifurcation import (
    MeanFieldParameters,
    access_parameterization,
    enumerate_equilibria,
    fold_points,
)


class BifurcationTests(unittest.TestCase):
    def test_reviewer_regression_has_three_roots(self) -> None:
        parameters = MeanFieldParameters(n=100, a=0.02, tau=50, p=0.24)
        roots = enumerate_equilibria(parameters)
        self.assertEqual(len(roots), 3)
        expected = [0.0094181445, 0.0242378914, 0.0341736057]
        for actual, target in zip(roots, expected):
            self.assertAlmostEqual(actual.q, target, places=9)
            self.assertLess(actual.residual, 2e-13)
        self.assertEqual([root.stability for root in roots], ["stable", "unstable", "stable"])

    def test_equilibrium_parameterization_round_trip(self) -> None:
        p = access_parameterization(0.0094181445, 100, 0.02, 50)
        self.assertAlmostEqual(p, 0.24, places=8)

    def test_fold_is_returned_as_tangential_root(self) -> None:
        physical = [fold for fold in fold_points(100, 0.02, 50) if fold.admissible]
        self.assertEqual(len(physical), 2)
        for fold in physical:
            self.assertIsNotNone(fold.p)
            parameters = MeanFieldParameters(100, 0.02, 50, float(fold.p))
            roots = enumerate_equilibria(parameters)
            self.assertTrue(any(abs(root.q - fold.q) < 2e-9 for root in roots))
            self.assertAlmostEqual(fold.map_slope, 1.0, places=9)

    def test_outside_fold_window_has_one_root(self) -> None:
        folds = sorted(
            fold.p for fold in fold_points(100, 0.02, 50) if fold.admissible and fold.p is not None
        )
        for p in (0.5 * folds[0], min(1.0, 1.1 * folds[-1])):
            roots = enumerate_equilibria(MeanFieldParameters(100, 0.02, 50, p))
            self.assertEqual(len(roots), 1)

    def test_nonpositive_b_has_unique_root(self) -> None:
        roots = enumerate_equilibria(MeanFieldParameters(n=20, a=0.8, tau=1, p=0.7))
        self.assertEqual(len(roots), 1)
        self.assertLess(roots[0].residual, 1e-12)

    def test_zero_access_and_single_device_edges(self) -> None:
        zero = enumerate_equilibria(MeanFieldParameters(10, 0.1, 4, 0.0))
        self.assertEqual(zero[0].q, 0.0)
        one = enumerate_equilibria(MeanFieldParameters(1, 0.1, 4, 0.3))
        self.assertEqual(len(one), 1)
        self.assertLess(one[0].residual, 1e-14)


if __name__ == "__main__":
    unittest.main()

