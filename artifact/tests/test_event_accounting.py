import math
import unittest

import numpy as np

from mta_revision.event_accounting import (
    CriticalEventReliabilityTracker,
    CriticalEventTracker,
)


class EventAccountingTests(unittest.TestCase):
    def test_preburn_event_is_excluded_when_window_opens(self) -> None:
        tracker = CriticalEventTracker(1)
        tracker.observe_transition(np.array([0]), np.array([1]))
        tracker.begin_observation()
        tracker.observe_transition(np.array([1]), np.array([0]))
        result = tracker.snapshot()
        self.assertEqual(result.completed, 0)
        self.assertTrue(math.isnan(result.missed_detection_probability))

    def test_event_starting_at_boundary_is_eligible_and_missed(self) -> None:
        tracker = CriticalEventTracker(1)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]))
        tracker.observe_transition(np.array([1]), np.array([0]))
        result = tracker.snapshot()
        self.assertEqual((result.completed, result.missed), (1, 1))
        self.assertEqual(result.missed_detection_probability, 1.0)

    def test_same_slot_success_detects_new_event(self) -> None:
        tracker = CriticalEventTracker(1)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]))
        tracker.observe_success(0, np.array([1]))
        tracker.observe_transition(np.array([1]), np.array([0]))
        result = tracker.snapshot()
        self.assertEqual((result.completed, result.missed), (1, 0))
        self.assertEqual(result.missed_detection_probability, 0.0)

    def test_open_postburn_event_is_right_censored_not_missed(self) -> None:
        tracker = CriticalEventTracker(2)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0, 0]), np.array([1, 0]))
        result = tracker.snapshot()
        self.assertEqual((result.completed, result.missed, result.right_censored), (0, 0, 1))

    def test_detection_does_not_leak_between_events(self) -> None:
        tracker = CriticalEventTracker(1)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]))
        tracker.observe_success(0, np.array([1]))
        tracker.observe_transition(np.array([1]), np.array([0]))
        tracker.observe_transition(np.array([0]), np.array([1]))
        tracker.observe_transition(np.array([1]), np.array([0]))
        result = tracker.snapshot()
        self.assertEqual((result.completed, result.missed), (2, 1))


class EventReliabilityAccountingTests(unittest.TestCase):
    def test_onset_gateway_one_is_detected_with_zero_delay(self) -> None:
        tracker = CriticalEventReliabilityTracker(1, delay_cap=8)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]), np.array([1]))
        tracker.observe_post_access(np.array([1]), np.array([1]))
        tracker.observe_transition(np.array([1]), np.array([0]), np.array([1]))
        result = tracker.snapshot()
        self.assertEqual(result.completed, 1)
        self.assertEqual(result.onset_gateway_one_completed, 1)
        self.assertEqual(result.detected_completed, 1)
        self.assertEqual(result.detection_delay_histogram[0], 1)
        self.assertEqual(result.mean_detection_delay, 0.0)

    def test_delayed_detection_has_declared_delay_and_duration_fraction(self) -> None:
        tracker = CriticalEventReliabilityTracker(1, delay_cap=8)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]), np.array([0]))
        tracker.observe_post_access(np.array([1]), np.array([0]))
        tracker.observe_transition(np.array([1]), np.array([1]), np.array([0]))
        tracker.observe_post_access(np.array([1]), np.array([1]))
        tracker.observe_transition(np.array([1]), np.array([0]), np.array([1]))
        result = tracker.snapshot()
        self.assertEqual(result.conditional_onset_zero_completed, 1)
        self.assertEqual(result.conditional_onset_zero_missed, 0)
        self.assertEqual(result.mean_detection_delay, 1.0)
        self.assertEqual(result.detection_delay_histogram[1], 1)
        self.assertEqual(result.detected_duration_fraction, 0.5)

    def test_missed_and_detected_partition_completed_events(self) -> None:
        tracker = CriticalEventReliabilityTracker(1)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]), np.array([0]))
        tracker.observe_post_access(np.array([1]), np.array([0]))
        tracker.observe_transition(np.array([1]), np.array([0]), np.array([0]))
        result = tracker.snapshot()
        self.assertEqual(result.completed, result.missed + result.detected_completed)
        self.assertEqual(result.conditional_missed_detection_probability, 1.0)

    def test_right_censoring_is_not_added_to_completed_metrics(self) -> None:
        tracker = CriticalEventReliabilityTracker(1)
        tracker.begin_observation()
        tracker.observe_transition(np.array([0]), np.array([1]), np.array([0]))
        tracker.observe_post_access(np.array([1]), np.array([1]))
        result = tracker.snapshot()
        self.assertEqual((result.completed, result.right_censored), (0, 1))
        self.assertTrue(math.isnan(result.mean_detection_delay))


if __name__ == "__main__":
    unittest.main()
