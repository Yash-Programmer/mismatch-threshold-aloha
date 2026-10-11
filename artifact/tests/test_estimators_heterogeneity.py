import os
import sys
import unittest

import numpy as np


SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from mta_revision.analytics import single_device_stationary
from mta_revision.estimators import (
    BinaryMarkovSource,
    map_stabilization_horizon,
    open_loop_map_estimate,
    probability_one,
)
from mta_revision.heterogeneous import (
    SourceClass,
    heterogeneous_fixed_point_map,
    local_transition_matrix,
    solve_heterogeneous_mean_field,
    solve_local_class,
)
from mta_revision.heterogeneous_simulator import simulate_heterogeneous_batch


class EstimatorTests(unittest.TestCase):
    def test_asymmetric_map_switches_at_eight(self):
        source = BinaryMarkovSource(0.02, 0.10)
        self.assertEqual(map_stabilization_horizon(source), 8)
        self.assertEqual(open_loop_map_estimate(source, 1, 7), 1)
        self.assertEqual(open_loop_map_estimate(source, 1, 8), 0)
        self.assertEqual(open_loop_map_estimate(source, 0, 100), 0)

    def test_symmetric_open_loop_map_equals_hold(self):
        source = BinaryMarkovSource(0.02, 0.02)
        self.assertIsNone(map_stabilization_horizon(source))
        for last in (0, 1):
            for elapsed in (0, 1, 2, 10, 100, 10_000):
                self.assertEqual(open_loop_map_estimate(source, last, elapsed), last)

    def test_closed_form_posterior(self):
        source = BinaryMarkovSource(0.02, 0.10)
        self.assertAlmostEqual(probability_one(source, 0, 0), 0.0)
        self.assertAlmostEqual(probability_one(source, 1, 0), 1.0)
        self.assertAlmostEqual(probability_one(source, 0, 1), 0.02)
        self.assertAlmostEqual(probability_one(source, 1, 1), 0.90)


class LocalChainTests(unittest.TestCase):
    def test_rows_are_stochastic_for_both_estimators(self):
        for estimator in ("decode_hold", "open_loop_map"):
            model = SourceClass(
                estimator,
                count=20,
                a01=0.02,
                a10=0.10,
                tau=8,
                p=0.2,
                estimator=estimator,
            )
            _, transition = local_transition_matrix(model, 0.41)
            np.testing.assert_allclose(transition.sum(axis=1), 1.0, atol=3e-13)
            self.assertGreaterEqual(float(transition.min()), -2e-15)

    def test_symmetric_chain_matches_closed_form(self):
        model = SourceClass(
            "symmetric",
            count=1,
            a01=0.08,
            a10=0.08,
            tau=5,
            p=0.3,
            estimator="decode_hold",
        )
        silence = 0.47
        metrics = solve_local_class(model, silence)
        reference = single_device_stationary(0.08, 5, model.p * silence)
        self.assertAlmostEqual(metrics.active_probability, reference.active_probability, places=11)
        self.assertAlmostEqual(metrics.mean_pre_aoii, reference.mean_pre_aoii, places=10)

    def test_stationary_activity_derivative(self):
        model = SourceClass(
            "asymmetric",
            count=50,
            a01=0.02,
            a10=0.10,
            tau=8,
            p=0.12,
            estimator="open_loop_map",
        )
        silence = 0.43
        step = 1e-5
        center = solve_local_class(model, silence)
        plus = solve_local_class(model, silence + step)
        minus = solve_local_class(model, silence - step)
        numerical = (plus.active_probability - minus.active_probability) / (2.0 * step)
        self.assertAlmostEqual(
            center.active_derivative_wrt_silence,
            numerical,
            delta=max(1e-9, abs(numerical) * 1e-6),
        )

    def test_symmetric_estimators_have_identical_local_metrics(self):
        common = dict(count=100, a01=0.02, a10=0.02, tau=8, p=0.1)
        hold = solve_local_class(SourceClass("hold", estimator="decode_hold", **common), 0.4)
        olmap = solve_local_class(SourceClass("map", estimator="open_loop_map", **common), 0.4)
        self.assertEqual(hold, olmap)


class HeterogeneousTests(unittest.TestCase):
    def test_vector_fixed_point_and_jacobian(self):
        classes = (
            SourceClass("sym", 50, 0.02, 0.02, 8, 0.10, "decode_hold"),
            SourceClass("asym", 50, 0.02, 0.10, 8, 0.10, "open_loop_map"),
        )
        result = solve_heterogeneous_mean_field(classes)
        self.assertLess(result.fixed_point_residual_inf, 1e-9)
        self.assertEqual(result.jacobian.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(result.jacobian)))
        self.assertGreaterEqual(result.spectral_radius, 0.0)
        self.assertLessEqual(result.throughput, 1.0 + 1e-12)
        numerical = np.empty_like(result.jacobian)
        step = 1e-5
        for column in range(2):
            plus = result.q.copy()
            minus = result.q.copy()
            plus[column] += step
            minus[column] -= step
            numerical[:, column] = (
                heterogeneous_fixed_point_map(classes, plus)
                - heterogeneous_fixed_point_map(classes, minus)
            ) / (2.0 * step)
        np.testing.assert_allclose(result.jacobian, numerical, rtol=1e-5, atol=2e-8)

    def test_simulator_symmetric_estimator_equivalence(self):
        common = dict(count=20, a01=0.04, a10=0.04, tau=5, p=0.15)
        hold = simulate_heterogeneous_batch(
            (SourceClass("x", estimator="decode_hold", **common),),
            slots=2_000,
            burn=200,
            replicas=2,
            seed=19,
        )
        olmap = simulate_heterogeneous_batch(
            (SourceClass("x", estimator="open_loop_map", **common),),
            slots=2_000,
            burn=200,
            replicas=2,
            seed=19,
        )
        np.testing.assert_array_equal(hold.mean_pre_aoii, olmap.mean_pre_aoii)
        np.testing.assert_array_equal(hold.network_throughput, olmap.network_throughput)


if __name__ == "__main__":
    unittest.main()
