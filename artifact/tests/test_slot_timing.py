import unittest

import numpy as np

from mta_revision.slot import NetworkState, complete_slot, prepare_slot


class SlotTimingTests(unittest.TestCase):
    def test_correct_state_without_flip_stays_zero(self) -> None:
        state = NetworkState(np.array([0]), np.array([0]), np.array([0]))
        prepared = prepare_slot(state, np.array([0]), tau=1)
        outcome = complete_slot(prepared, np.array([False]))
        self.assertEqual(prepared.pre_age.tolist(), [0])
        self.assertEqual(prepared.active.tolist(), [False])
        self.assertEqual(outcome.next_state.post_age.tolist(), [0])

    def test_first_mismatch_becomes_age_one(self) -> None:
        state = NetworkState(np.array([0]), np.array([0]), np.array([0]))
        prepared = prepare_slot(state, np.array([1]), tau=1)
        outcome = complete_slot(prepared, np.array([False]))
        self.assertEqual(prepared.pre_age.tolist(), [1])
        self.assertEqual(prepared.active.tolist(), [True])
        self.assertEqual(outcome.next_state.post_age.tolist(), [1])

    def test_self_correction_resets_before_access(self) -> None:
        state = NetworkState(np.array([1]), np.array([0]), np.array([4]))
        prepared = prepare_slot(state, np.array([0]), tau=1)
        outcome = complete_slot(prepared, np.array([False]))
        self.assertEqual(prepared.pre_age.tolist(), [0])
        self.assertEqual(prepared.active.tolist(), [False])
        self.assertEqual(outcome.next_state.post_age.tolist(), [0])

    def test_unique_success_clears_post_age(self) -> None:
        state = NetworkState(np.array([1]), np.array([0]), np.array([4]))
        prepared = prepare_slot(state, np.array([1]), tau=1)
        outcome = complete_slot(prepared, np.array([True]))
        self.assertEqual(prepared.pre_age.tolist(), [5])
        self.assertEqual(outcome.success_index, 0)
        self.assertEqual(outcome.next_state.gateway_estimate.tolist(), [1])
        self.assertEqual(outcome.next_state.post_age.tolist(), [0])

    def test_success_then_next_slot_flip_becomes_age_one(self) -> None:
        state = NetworkState(np.array([1]), np.array([0]), np.array([4]))
        first = complete_slot(
            prepare_slot(state, np.array([1]), tau=1),
            np.array([True]),
        )
        second = prepare_slot(first.next_state, np.array([0]), tau=1)
        self.assertEqual(first.next_state.post_age.tolist(), [0])
        self.assertEqual(second.pre_age.tolist(), [1])

    def test_collision_preserves_estimates_and_advances_age(self) -> None:
        state = NetworkState(
            np.array([1, 1]),
            np.array([0, 0]),
            np.array([2, 3]),
        )
        prepared = prepare_slot(state, np.array([1, 1]), tau=1)
        outcome = complete_slot(prepared, np.array([True, True]))
        self.assertIsNone(outcome.success_index)
        self.assertEqual(outcome.next_state.gateway_estimate.tolist(), [0, 0])
        self.assertEqual(outcome.next_state.post_age.tolist(), [3, 4])

    def test_attempt_below_threshold_is_rejected(self) -> None:
        state = NetworkState(np.array([0]), np.array([0]), np.array([0]))
        prepared = prepare_slot(state, np.array([1]), tau=2)
        with self.assertRaisesRegex(ValueError, "below the threshold"):
            complete_slot(prepared, np.array([True]))

    def test_inconsistent_carried_state_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive post_age"):
            NetworkState(np.array([1]), np.array([0]), np.array([0]))


if __name__ == "__main__":
    unittest.main()

