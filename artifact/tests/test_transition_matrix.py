import unittest

import numpy as np

from mta_revision.transition_matrix import (
    tail_aggregated_transition_matrix,
    validate_tail_aggregation,
)


class TransitionMatrixTests(unittest.TestCase):
    def test_rows_are_stochastic(self) -> None:
        matrix = tail_aggregated_transition_matrix(0.07, 8, 0.23, 30)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=2e-15)
        self.assertTrue(np.all(matrix >= 0.0))

    def test_tail_aggregate_matches_closed_form_and_balance(self) -> None:
        result = validate_tail_aggregation(0.02, 50, 0.071, 100)
        self.assertLess(result.balance_residual_l1, 2e-12)
        self.assertLess(result.normalization_residual, 2e-14)
        np.testing.assert_allclose(
            result.stationary,
            result.analytical_aggregate,
            atol=2e-13,
            rtol=2e-12,
        )
        self.assertAlmostEqual(
            result.mean_pre_aoii,
            result.analytical_mean_pre_aoii,
            places=10,
        )

    def test_tau_one_edge_case(self) -> None:
        result = validate_tail_aggregation(0.2, 1, 1.0, 12)
        self.assertLess(result.balance_residual_l1, 1e-12)
        self.assertAlmostEqual(result.mean_pre_aoii, result.analytical_mean_pre_aoii, places=11)


if __name__ == "__main__":
    unittest.main()

