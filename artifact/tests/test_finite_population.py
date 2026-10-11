import unittest

import numpy as np

from mta_revision.batch_simulator import simulate_symmetric_batch
from mta_revision.finite_population import (
    exact_occupancy_reference,
    solve_active_count_closure,
    solve_pair_closure,
)


class FinitePopulationTests(unittest.TestCase):
    def test_pair_closure_is_exact_for_two_devices(self) -> None:
        pair = solve_pair_closure(2, 0.1, 3, 0.4)
        occupancy = exact_occupancy_reference(2, 0.1, 3, 0.4)
        self.assertAlmostEqual(pair.q, occupancy.q, places=10)
        self.assertAlmostEqual(pair.throughput, occupancy.throughput, places=10)
        self.assertAlmostEqual(pair.mean_pre_aoii, occupancy.mean_pre_aoii, places=9)
        self.assertLess(pair.stationarity_residual_l1, 1e-11)
        self.assertLess(pair.fixed_point_residual, 1e-9)

    def test_exact_occupancy_one_device_matches_pair_free_reference(self) -> None:
        occupancy = exact_occupancy_reference(1, 0.2, 4, 0.3)
        from mta_revision.analytics import single_device_stationary

        analytical = single_device_stationary(0.2, 4, 0.3)
        self.assertAlmostEqual(occupancy.mean_pre_aoii, analytical.mean_pre_aoii, places=10)
        self.assertAlmostEqual(occupancy.q, 0.3 * analytical.active_probability, places=11)

    def test_state_guard_prevents_accidental_explosion(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeding"):
            exact_occupancy_reference(100, 0.02, 50, 0.2, max_states=10_000)

    def test_pair_result_has_valid_probabilities(self) -> None:
        pair = solve_pair_closure(20, 0.05, 6, 0.2)
        self.assertTrue(0.0 <= pair.joint_active_probability <= pair.active_probability <= 1.0)
        self.assertTrue(-1.0 <= pair.active_correlation <= 1.0)
        self.assertLess(pair.fixed_point_residual, 1e-8)

    def test_active_count_is_exact_for_tau_one(self) -> None:
        count = solve_active_count_closure(4, 0.1, 1, 0.3)
        occupancy = exact_occupancy_reference(4, 0.1, 1, 0.3)
        self.assertAlmostEqual(count.q, occupancy.q, places=11)
        self.assertAlmostEqual(count.throughput, occupancy.throughput, places=11)
        self.assertAlmostEqual(count.mean_pre_aoii, occupancy.mean_pre_aoii, places=10)

    def test_active_count_matches_exact_small_system_reasonably(self) -> None:
        count = solve_active_count_closure(5, 0.1, 3, 0.3)
        occupancy = exact_occupancy_reference(5, 0.1, 3, 0.3)
        relative_error = abs(count.mean_pre_aoii / occupancy.mean_pre_aoii - 1.0)
        self.assertLess(relative_error, 0.03)
        self.assertLess(count.entry_residual, 1e-8)

    def test_batch_simulator_obeys_attempt_identity(self) -> None:
        result = simulate_symmetric_batch(
            4, 0.1, 2, 0.3, slots=4_000, burn=500, replicas=3, seed=11
        )
        np.testing.assert_allclose(
            result.attempt_probability,
            0.3 * result.active_probability,
            atol=0.006,
        )
        self.assertEqual(int(result.active_count_histogram.sum()), 3 * 3_500)


if __name__ == "__main__":
    unittest.main()
