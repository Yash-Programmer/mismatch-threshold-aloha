import math
import unittest

from mta_revision.analytics import (
    simplified_active_probability,
    single_device_stationary,
)
from mta_revision.simulator import SimulationConfig, simulate_mta


class StationaryAnalysisTests(unittest.TestCase):
    def test_stationary_mass_normalizes(self) -> None:
        a, tau, s = 0.07, 8, 0.23
        metrics = single_device_stationary(a, tau, s)
        x = 1.0 - a
        silent_mass = metrics.u1 * sum(x**j for j in range(tau - 1))
        active_mass = metrics.u1 * x ** (tau - 1) / (1.0 - metrics.beta)
        self.assertAlmostEqual(metrics.u0 + silent_mass + active_mass, 1.0, places=12)

    def test_compact_active_probability_matches_stationary_form(self) -> None:
        for a, tau, s in [(0.02, 1, 0.1), (0.02, 50, 0.07), (0.2, 8, 0.6)]:
            direct = single_device_stationary(a, tau, s).active_probability
            compact = simplified_active_probability(a, tau, s)
            self.assertAlmostEqual(direct, compact, places=13)

    def test_no_transmission_floor(self) -> None:
        for a in (0.02, 0.1, 0.35):
            for tau in (1, 4, 20):
                mean = single_device_stationary(a, tau, 0.0).mean_pre_aoii
                self.assertAlmostEqual(mean, 1.0 / (2.0 * a), places=10)

    def test_one_device_monte_carlo_matches_stationary_law(self) -> None:
        a, tau, p = 0.1, 4, 0.3
        analytical = single_device_stationary(a, tau, p)
        simulated = simulate_mta(
            SimulationConfig(
                n=1,
                a01=a,
                a10=a,
                tau=tau,
                p=p,
                slots=50_000,
                burn=3_000,
                seed=20260818,
            )
        )
        self.assertLess(abs(simulated.mean_pre_aoii - analytical.mean_pre_aoii), 0.12)
        self.assertLess(
            abs(simulated.throughput - p * analytical.active_probability),
            0.01,
        )
        self.assertTrue(math.isfinite(simulated.attempts_per_success))


if __name__ == "__main__":
    unittest.main()

