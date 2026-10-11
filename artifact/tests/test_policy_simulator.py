import os
import sys
import unittest

import numpy as np


SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from mta_revision.policy_simulator import (
    FeedbackSpec,
    PolicyExperiment,
    PolicySimulationConfig,
    aoi_threshold,
    aoii_schedule,
    flat_mta,
    random_aloha,
    simulate_policy_batch,
)


class PolicySimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = PolicySimulationConfig(
            n=8,
            a01=0.12,
            a10=0.12,
            slots=2_000,
            burn=200,
            replicas=3,
            seed_base=71_000,
        )

    def test_flat_schedule_is_pathwise_identical_to_mta(self) -> None:
        result = simulate_policy_batch(
            (
                PolicyExperiment("mta", flat_mta("mta", 4, 0.35)),
                PolicyExperiment(
                    "schedule",
                    aoii_schedule("schedule", (4,), (0.35,)),
                ),
            ),
            self.config,
        )
        np.testing.assert_array_equal(result.mean_pre_aoii[0], result.mean_pre_aoii[1])
        np.testing.assert_array_equal(result.attempts[0], result.attempts[1])
        np.testing.assert_array_equal(result.unique_decodes[0], result.unique_decodes[1])

    def test_counter_random_paths_pair_source_occupancy(self) -> None:
        result = simulate_policy_batch(
            (
                PolicyExperiment("mta", flat_mta("mta", 4, 0.35)),
                PolicyExperiment("aoi", aoi_threshold("aoi", 4, 0.35)),
                PolicyExperiment("random", random_aloha("random", 0.08)),
            ),
            self.config,
        )
        for index in range(1, len(result.names)):
            np.testing.assert_array_equal(
                result.source_one_probability[0], result.source_one_probability[index]
            )

    def test_perfect_ack_keeps_beliefs_synchronized_and_mta_nonvoid(self) -> None:
        result = simulate_policy_batch(
            (PolicyExperiment("mta", flat_mta("mta", 3, 0.4)),),
            self.config,
        )
        np.testing.assert_array_equal(result.belief_disagreement_probability, 0.0)
        np.testing.assert_array_equal(result.void_attempts, 0)

    def test_ack_erasure_can_desynchronize_belief(self) -> None:
        result = simulate_policy_batch(
            (
                PolicyExperiment(
                    "lost",
                    flat_mta("lost", 1, 1.0),
                    FeedbackSpec(ack_erasure=1.0),
                ),
            ),
            PolicySimulationConfig(
                n=1,
                a01=0.2,
                a10=0.2,
                slots=3_000,
                burn=200,
                replicas=2,
                seed_base=72_000,
            ),
        )
        self.assertTrue(np.all(result.belief_disagreement_probability > 0.0))
        self.assertTrue(np.all(result.void_attempts > 0))

    def test_count_and_energy_identities(self) -> None:
        result = simulate_policy_batch(
            (
                PolicyExperiment("mta", flat_mta("mta", 3, 0.4)),
                PolicyExperiment("aoi", aoi_threshold("aoi", 3, 0.4)),
            ),
            self.config,
        )
        self.assertTrue(np.all(result.attempts >= result.unique_decodes))
        self.assertTrue(np.all(result.unique_decodes >= result.semantic_corrections))
        self.assertTrue(np.all(result.feedback_listens == result.attempts))
        device_slots = (self.config.slots - self.config.burn) * self.config.n
        energy = result.normalized_energy(
            rx_tx_ratio=0.1,
            idle_tx_ratio=0.0,
            observed_device_slots=device_slots,
        )
        np.testing.assert_allclose(
            energy,
            1.1 * result.attempts / device_slots,
            rtol=0.0,
            atol=1e-15,
        )

    def test_event_partitions_hold_in_compiled_kernel(self) -> None:
        result = simulate_policy_batch(
            (
                PolicyExperiment(
                    "event",
                    flat_mta("event", 2, 0.4),
                    track_events=True,
                ),
            ),
            PolicySimulationConfig(
                n=10,
                a01=0.08,
                a10=0.2,
                slots=4_000,
                burn=300,
                replicas=2,
                seed_base=73_000,
            ),
        )
        np.testing.assert_array_equal(
            result.completed_critical_events,
            result.missed_critical_events + result.detected_completed_events,
        )
        np.testing.assert_array_equal(
            result.completed_critical_events,
            result.conditional_onset_zero_completed + result.onset_gateway_one_completed,
        )
        self.assertTrue(
            np.all(
                result.conditional_onset_zero_missed
                <= result.conditional_onset_zero_completed
            )
        )

    def test_batching_does_not_change_a_single_configuration(self) -> None:
        experiment = PolicyExperiment("mta", flat_mta("mta", 4, 0.35))
        alone = simulate_policy_batch((experiment,), self.config)
        batched = simulate_policy_batch(
            (
                experiment,
                PolicyExperiment("random", random_aloha("random", 0.08)),
            ),
            self.config,
        )
        np.testing.assert_array_equal(alone.mean_pre_aoii[0], batched.mean_pre_aoii[0])
        np.testing.assert_array_equal(alone.attempts[0], batched.attempts[0])


if __name__ == "__main__":
    unittest.main()
