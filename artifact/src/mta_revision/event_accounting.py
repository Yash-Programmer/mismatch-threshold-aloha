"""Critical-event accounting with an explicit observation-window boundary.

An event is a maximal interval during which a binary source is in state one.
Only events that *start* after the observation window opens and finish before
the horizon enter the missed-detection denominator.  Events still open at the
horizon are reported as right-censored observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class EventAccountingSnapshot:
    completed: int
    missed: int
    right_censored: int

    @property
    def missed_detection_probability(self) -> float:
        return float("nan") if self.completed == 0 else self.missed / self.completed


class CriticalEventTracker:
    """Track completed, missed, and censored state-one events.

    The tracker deliberately has no knowledge of burn-in slot indices.  The
    caller opens the observation window immediately before the source
    transition of the first measured slot.
    """

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("n must be positive")
        self._eligible = np.zeros(n, dtype=np.bool_)
        self._detected = np.zeros(n, dtype=np.bool_)
        self._observing = False
        self._completed = 0
        self._missed = 0

    @property
    def observing(self) -> bool:
        return self._observing

    def begin_observation(self) -> None:
        """Open a fresh window and exclude every already-open event."""

        self._eligible.fill(False)
        self._detected.fill(False)
        self._completed = 0
        self._missed = 0
        self._observing = True

    def observe_transition(self, previous_source: IntArray, next_source: IntArray) -> None:
        if not self._observing:
            return
        previous = np.asarray(previous_source, dtype=np.int64)
        current = np.asarray(next_source, dtype=np.int64)
        if previous.shape != self._eligible.shape or current.shape != self._eligible.shape:
            raise ValueError("source arrays do not match tracker size")
        if np.any((previous < 0) | (previous > 1)) or np.any((current < 0) | (current > 1)):
            raise ValueError("sources must be binary")

        ended = (previous == 1) & (current == 0)
        completed = ended & self._eligible
        self._completed += int(completed.sum())
        self._missed += int((completed & ~self._detected).sum())
        self._eligible[ended] = False
        self._detected[ended] = False

        started = (previous == 0) & (current == 1)
        self._eligible[started] = True
        self._detected[started] = False

    def observe_success(self, index: int, current_source: IntArray) -> None:
        if not self._observing:
            return
        source = np.asarray(current_source, dtype=np.int64)
        if source.shape != self._eligible.shape:
            raise ValueError("source array does not match tracker size")
        if not 0 <= index < source.size:
            raise IndexError("success index is out of range")
        if source[index] == 1 and self._eligible[index]:
            self._detected[index] = True

    def snapshot(self) -> EventAccountingSnapshot:
        return EventAccountingSnapshot(
            completed=self._completed,
            missed=self._missed,
            right_censored=int(self._eligible.sum()) if self._observing else 0,
        )


@dataclass(frozen=True)
class CriticalEventReliabilitySnapshot:
    """Complete-event reliability metrics under the Phase 4 convention."""

    completed: int
    missed: int
    conditional_onset_zero_completed: int
    conditional_onset_zero_missed: int
    onset_gateway_one_completed: int
    detected_completed: int
    detection_delay_sum: int
    detection_delay_histogram: NDArray[np.int64]
    completed_duration_sum: int
    detected_duration_sum: int
    right_censored: int

    @property
    def missed_detection_probability(self) -> float:
        return float("nan") if self.completed == 0 else self.missed / self.completed

    @property
    def conditional_missed_detection_probability(self) -> float:
        denominator = self.conditional_onset_zero_completed
        return float("nan") if denominator == 0 else self.conditional_onset_zero_missed / denominator

    @property
    def onset_gateway_one_probability(self) -> float:
        return (
            float("nan")
            if self.completed == 0
            else self.onset_gateway_one_completed / self.completed
        )

    @property
    def mean_detection_delay(self) -> float:
        return (
            float("nan")
            if self.detected_completed == 0
            else self.detection_delay_sum / self.detected_completed
        )

    @property
    def detected_duration_fraction(self) -> float:
        return (
            float("nan")
            if self.completed_duration_sum == 0
            else self.detected_duration_sum / self.completed_duration_sum
        )


class CriticalEventReliabilityTracker:
    """Track onset state, detection delay, and detected event duration.

    Call order within a slot is ``observe_transition`` before access and
    ``observe_post_access`` after the gateway estimate has been updated.  Only
    events that both start after ``begin_observation`` and finish before the
    horizon contribute to completed-event metrics.
    """

    def __init__(self, n: int, delay_cap: int = 512) -> None:
        if n < 1:
            raise ValueError("n must be positive")
        if delay_cap < 1:
            raise ValueError("delay_cap must be positive")
        self._eligible = np.zeros(n, dtype=np.bool_)
        self._detected = np.zeros(n, dtype=np.bool_)
        self._onset_zero = np.zeros(n, dtype=np.bool_)
        self._duration = np.zeros(n, dtype=np.int64)
        self._detected_duration = np.zeros(n, dtype=np.int64)
        self._detection_delay = np.full(n, -1, dtype=np.int64)
        self._delay_cap = delay_cap
        self._delay_histogram = np.zeros(delay_cap + 1, dtype=np.int64)
        self._observing = False
        self._reset_totals()

    def _reset_totals(self) -> None:
        self._completed = 0
        self._missed = 0
        self._conditional_completed = 0
        self._conditional_missed = 0
        self._onset_one_completed = 0
        self._detected_completed = 0
        self._delay_sum = 0
        self._duration_sum = 0
        self._detected_duration_sum = 0
        self._delay_histogram.fill(0)

    def begin_observation(self) -> None:
        self._eligible.fill(False)
        self._detected.fill(False)
        self._onset_zero.fill(False)
        self._duration.fill(0)
        self._detected_duration.fill(0)
        self._detection_delay.fill(-1)
        self._reset_totals()
        self._observing = True

    def observe_transition(
        self,
        previous_source: IntArray,
        next_source: IntArray,
        gateway_estimate: IntArray,
    ) -> None:
        if not self._observing:
            return
        previous = np.asarray(previous_source, dtype=np.int64)
        current = np.asarray(next_source, dtype=np.int64)
        estimate = np.asarray(gateway_estimate, dtype=np.int64)
        if (
            previous.shape != self._eligible.shape
            or current.shape != self._eligible.shape
            or estimate.shape != self._eligible.shape
        ):
            raise ValueError("source/estimate arrays do not match tracker size")

        ended = (previous == 1) & (current == 0) & self._eligible
        for index in np.flatnonzero(ended):
            self._completed += 1
            self._duration_sum += int(self._duration[index])
            self._detected_duration_sum += int(self._detected_duration[index])
            if self._onset_zero[index]:
                self._conditional_completed += 1
            else:
                self._onset_one_completed += 1
            if self._detected[index]:
                delay = int(self._detection_delay[index])
                self._detected_completed += 1
                self._delay_sum += delay
                self._delay_histogram[min(delay, self._delay_cap)] += 1
            else:
                self._missed += 1
                if self._onset_zero[index]:
                    self._conditional_missed += 1

        ended_any = (previous == 1) & (current == 0)
        self._eligible[ended_any] = False
        self._detected[ended_any] = False
        self._onset_zero[ended_any] = False
        self._duration[ended_any] = 0
        self._detected_duration[ended_any] = 0
        self._detection_delay[ended_any] = -1

        started = (previous == 0) & (current == 1)
        self._eligible[started] = True
        self._onset_zero[started] = estimate[started] == 0
        self._detected[started] = estimate[started] == 1
        self._detection_delay[started & self._detected] = 0
        self._duration[started] = 0
        self._detected_duration[started] = 0

    def observe_post_access(
        self,
        current_source: IntArray,
        gateway_estimate: IntArray,
    ) -> None:
        if not self._observing:
            return
        source = np.asarray(current_source, dtype=np.int64)
        estimate = np.asarray(gateway_estimate, dtype=np.int64)
        if source.shape != self._eligible.shape or estimate.shape != self._eligible.shape:
            raise ValueError("source/estimate arrays do not match tracker size")
        active = self._eligible & (source == 1)
        newly_detected = active & ~self._detected & (estimate == 1)
        self._detection_delay[newly_detected] = self._duration[newly_detected]
        self._detected[newly_detected] = True
        self._duration[active] += 1
        self._detected_duration[active & (estimate == 1)] += 1

    def snapshot(self) -> CriticalEventReliabilitySnapshot:
        return CriticalEventReliabilitySnapshot(
            completed=self._completed,
            missed=self._missed,
            conditional_onset_zero_completed=self._conditional_completed,
            conditional_onset_zero_missed=self._conditional_missed,
            onset_gateway_one_completed=self._onset_one_completed,
            detected_completed=self._detected_completed,
            detection_delay_sum=self._delay_sum,
            detection_delay_histogram=self._delay_histogram.copy(),
            completed_duration_sum=self._duration_sum,
            detected_duration_sum=self._detected_duration_sum,
            right_censored=int(self._eligible.sum()) if self._observing else 0,
        )
