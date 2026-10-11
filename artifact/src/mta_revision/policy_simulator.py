"""Paired finite-population policy simulator for Phase 4.

The engine implements ``PRE_COST_POST_RESET_V1`` and uses counter-based random
numbers.  For a given replica, every policy sees exactly the same initial
source, source transitions, and access uniforms, independently of batching or
policy-dependent control flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

POLICY_MTA = 0
POLICY_AOI_THRESHOLD = 1
POLICY_RANDOM = 2
POLICY_TRANSITION_REACTIVE = 3
POLICY_HYBRID = 4
POLICY_AOII_SCHEDULE = 5

_KIND_TO_CODE = {
    "mta": POLICY_MTA,
    "aoi_threshold": POLICY_AOI_THRESHOLD,
    "random": POLICY_RANDOM,
    "transition_reactive": POLICY_TRANSITION_REACTIVE,
    "hybrid": POLICY_HYBRID,
    "aoii_schedule": POLICY_AOII_SCHEDULE,
}


@dataclass(frozen=True)
class PolicySpec:
    name: str
    kind: str
    tau: int = 1
    p: float = 0.0
    p_change: float = 0.0
    p_idle: float = 0.0
    schedule_edges: tuple[int, ...] = ()
    schedule_probabilities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("policy name cannot be empty")
        if self.kind not in _KIND_TO_CODE:
            raise ValueError(f"unknown policy kind: {self.kind}")
        if self.tau < 1:
            raise ValueError("tau must be at least one")
        for value in (self.p, self.p_change, self.p_idle):
            if not 0.0 <= value <= 1.0:
                raise ValueError("access probabilities must lie in [0,1]")
        if self.kind == "aoii_schedule":
            if not self.schedule_edges:
                raise ValueError("AoII schedule requires at least one bin")
            if len(self.schedule_edges) != len(self.schedule_probabilities):
                raise ValueError("schedule edges and probabilities must have equal length")
            if self.schedule_edges[0] < 1:
                raise ValueError("the first schedule edge must be positive")
            if any(
                right <= left
                for left, right in zip(self.schedule_edges, self.schedule_edges[1:])
            ):
                raise ValueError("schedule edges must be strictly increasing")
            if any(not 0.0 <= value <= 1.0 for value in self.schedule_probabilities):
                raise ValueError("schedule probabilities must lie in [0,1]")

    @property
    def feedback_required(self) -> bool:
        return self.kind in {"mta", "aoi_threshold", "aoii_schedule"}

    @property
    def parameter_count(self) -> int:
        if self.kind in {"mta", "aoi_threshold"}:
            return 2
        if self.kind in {"random", "transition_reactive"}:
            return 1
        if self.kind == "hybrid":
            return 2
        return len(self.schedule_edges) + len(self.schedule_probabilities)


@dataclass(frozen=True)
class FeedbackSpec:
    ack_erasure: float = 0.0
    ack_delay: int = 0
    resync_period: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.ack_erasure <= 1.0:
            raise ValueError("ACK erasure must lie in [0,1]")
        if self.ack_delay < 0:
            raise ValueError("ACK delay cannot be negative")
        if self.resync_period < 0:
            raise ValueError("resynchronization period cannot be negative")


@dataclass(frozen=True)
class PolicyExperiment:
    name: str
    policy: PolicySpec
    feedback: FeedbackSpec = FeedbackSpec()
    track_events: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("experiment name cannot be empty")


@dataclass(frozen=True)
class PolicySimulationConfig:
    n: int
    a01: float
    a10: float
    slots: int
    burn: int
    replicas: int
    seed_base: int
    weight_zero: float = 1.0
    weight_one: float = 1.0
    detection_delay_cap: int = 512

    def __post_init__(self) -> None:
        if self.n < 1 or self.replicas < 1:
            raise ValueError("n and replicas must be positive")
        if not 0.0 <= self.a01 <= 1.0 or not 0.0 <= self.a10 <= 1.0:
            raise ValueError("transition probabilities must lie in [0,1]")
        if self.a01 + self.a10 == 0.0:
            raise ValueError("at least one transition probability must be positive")
        if self.slots < 1 or not 0 <= self.burn < self.slots:
            raise ValueError("require 0 <= burn < slots")
        if self.weight_zero < 0.0 or self.weight_one < 0.0:
            raise ValueError("state weights cannot be negative")
        if self.detection_delay_cap < 1:
            raise ValueError("detection delay cap must be positive")


@dataclass(frozen=True)
class PolicySimulationResult:
    names: tuple[str, ...]
    policies: tuple[PolicySpec, ...]
    feedback: tuple[FeedbackSpec, ...]
    effective_seeds: IntArray
    mean_pre_aoii: FloatArray
    mean_weighted_pre_aoii: FloatArray
    source_one_probability: FloatArray
    estimate_error_probability: FloatArray
    false_alarm_probability: FloatArray
    missed_state_probability: FloatArray
    belief_disagreement_probability: FloatArray
    state_time_precision: FloatArray
    state_time_recall: FloatArray
    attempts_per_device_slot: FloatArray
    throughput: FloatArray
    correction_rate: FloatArray
    attempts_per_unique_decode: FloatArray
    attempts_per_correction: FloatArray
    void_attempt_fraction: FloatArray
    semantic_efficiency: FloatArray
    feedback_listens_per_device_slot: FloatArray
    beacon_listens_per_device_slot: FloatArray
    ack_receptions_per_device_slot: FloatArray
    completed_critical_events: IntArray
    missed_critical_events: IntArray
    conditional_onset_zero_completed: IntArray
    conditional_onset_zero_missed: IntArray
    onset_gateway_one_completed: IntArray
    detected_completed_events: IntArray
    event_missed_detection_probability: FloatArray
    conditional_event_miss_probability: FloatArray
    onset_gateway_one_probability: FloatArray
    mean_detection_delay: FloatArray
    p95_detection_delay: FloatArray
    detected_event_duration_fraction: FloatArray
    right_censored_critical_events: IntArray
    attempts: IntArray
    unique_decodes: IntArray
    semantic_corrections: IntArray
    void_attempts: IntArray
    feedback_listens: IntArray
    beacon_listens: IntArray
    ack_receptions: IntArray
    detection_delay_histogram: IntArray

    def normalized_energy(
        self,
        *,
        rx_tx_ratio: float = 0.1,
        idle_tx_ratio: float = 0.0,
        observed_device_slots: int,
    ) -> FloatArray:
        if rx_tx_ratio < 0.0 or idle_tx_ratio < 0.0:
            raise ValueError("energy ratios cannot be negative")
        return (
            self.attempts
            + rx_tx_ratio * (self.feedback_listens + self.beacon_listens)
            + idle_tx_ratio * observed_device_slots
        ) / observed_device_slots


@njit(inline="always")
def _mix64(value: np.uint64) -> np.uint64:
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@njit(inline="always")
def _uniform(seed: int, slot: int, node: int, stream: int) -> float:
    value = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    value ^= np.uint64(slot + 2) * np.uint64(0xD2B74407B1CE6E93)
    value ^= np.uint64(node + 1) * np.uint64(0xCA5A826395121157)
    value ^= np.uint64(stream + 1) * np.uint64(0x9E3779B185EBCA87)
    mixed = _mix64(value)
    return float(mixed >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def _schedule_probability(
    age: int,
    edges: IntArray,
    probabilities: FloatArray,
    bin_count: int,
) -> float:
    if bin_count == 0 or age < edges[0]:
        return 0.0
    selected = probabilities[0]
    for index in range(1, bin_count):
        if age < edges[index]:
            break
        selected = probabilities[index]
    return selected


@njit(cache=True, parallel=True)
def _simulate_policy_kernel(
    policy_codes: IntArray,
    thresholds: IntArray,
    access_probability: FloatArray,
    change_probability: FloatArray,
    idle_probability: FloatArray,
    schedule_edges: IntArray,
    schedule_probabilities: FloatArray,
    schedule_counts: IntArray,
    feedback_required: IntArray,
    ack_erasure: FloatArray,
    ack_delay: IntArray,
    resync_period: IntArray,
    track_events: IntArray,
    n: int,
    a01: float,
    a10: float,
    weight_zero: float,
    weight_one: float,
    slots: int,
    burn: int,
    replicas: int,
    seed_base: int,
    delay_cap: int,
    max_ack_delay: int,
):
    configuration_count = policy_codes.size
    run_count = configuration_count * replicas
    scalar_float = np.zeros((17, run_count), dtype=np.float64)
    scalar_int = np.zeros((18, run_count), dtype=np.int64)
    delay_histogram = np.zeros((run_count, delay_cap + 1), dtype=np.int64)
    stationary_one = a01 / (a01 + a10)
    queue_size = max_ack_delay + 1

    for run in prange(run_count):
        configuration = run // replicas
        replica = run - configuration * replicas
        seed = seed_base + 104_729 * (replica + 1)

        source = np.empty(n, dtype=np.int8)
        gateway_estimate = np.empty(n, dtype=np.int8)
        device_belief = np.empty(n, dtype=np.int8)
        gateway_post_age = np.zeros(n, dtype=np.int64)
        local_post_age = np.zeros(n, dtype=np.int64)
        local_aoi_post = np.zeros(n, dtype=np.int64)
        state_run_length = np.zeros(n, dtype=np.int64)
        packet_sequence = np.zeros(n, dtype=np.int64)
        acknowledged_sequence = np.zeros(n, dtype=np.int64)
        gateway_sequence = np.zeros(n, dtype=np.int64)
        gateway_delivery_slot = np.full(n, -1, dtype=np.int64)

        event_eligible = np.zeros(n, dtype=np.bool_)
        event_detected = np.zeros(n, dtype=np.bool_)
        event_onset_zero = np.zeros(n, dtype=np.bool_)
        event_duration = np.zeros(n, dtype=np.int64)
        event_detected_duration = np.zeros(n, dtype=np.int64)
        event_detection_delay = np.full(n, -1, dtype=np.int64)

        ack_node = np.full(queue_size, -1, dtype=np.int64)
        ack_sequence = np.zeros(queue_size, dtype=np.int64)
        ack_value = np.zeros(queue_size, dtype=np.int8)
        ack_delivery_slot = np.zeros(queue_size, dtype=np.int64)

        for node in range(n):
            initial = 1 if _uniform(seed, 0, node, 10) < stationary_one else 0
            source[node] = initial
            gateway_estimate[node] = initial
            device_belief[node] = initial

        pre_age_sum = 0.0
        weighted_sum = 0.0
        source_one_sum = 0
        estimate_one_sum = 0
        true_positive_sum = 0
        error_sum = 0
        false_alarm_sum = 0
        missed_state_sum = 0
        disagreement_sum = 0
        attempts = 0
        unique_decodes = 0
        corrections = 0
        void_attempts = 0
        feedback_listens = 0
        beacon_listens = 0
        ack_receptions = 0
        completed_events = 0
        missed_events = 0
        conditional_completed = 0
        conditional_missed = 0
        onset_one_completed = 0
        detected_completed = 0
        detection_delay_sum = 0
        completed_duration_sum = 0
        detected_duration_sum = 0

        for slot in range(slots):
            measured = slot >= burn
            if slot == burn:
                event_eligible[:] = False
                event_detected[:] = False
                event_onset_zero[:] = False
                event_duration[:] = 0
                event_detected_duration[:] = 0
                event_detection_delay[:] = -1

            queue_index = slot % queue_size
            due_node = ack_node[queue_index]
            if due_node >= 0:
                sequence = ack_sequence[queue_index]
                if sequence > acknowledged_sequence[due_node]:
                    acknowledged_sequence[due_node] = sequence
                    device_belief[due_node] = ack_value[queue_index]
                    if source[due_node] == device_belief[due_node]:
                        local_post_age[due_node] = 0
                    else:
                        local_post_age[due_node] = state_run_length[due_node]
                    elapsed = slot - 1 - ack_delivery_slot[queue_index]
                    local_aoi_post[due_node] = max(elapsed, 0)
                if measured:
                    ack_receptions += 1
                ack_node[queue_index] = -1

            period = resync_period[configuration]
            if period > 0 and slot > 0 and slot % period == 0:
                for node in range(n):
                    device_belief[node] = gateway_estimate[node]
                    acknowledged_sequence[node] = gateway_sequence[node]
                    if source[node] == device_belief[node]:
                        local_post_age[node] = 0
                    else:
                        local_post_age[node] = state_run_length[node]
                    local_aoi_post[node] = max(
                        slot - 1 - gateway_delivery_slot[node], 0
                    )
                if measured:
                    beacon_listens += n

            attempt_count = 0
            success_node = -1
            success_sequence = 0
            success_was_correction = False

            for node in range(n):
                previous_source = source[node]
                transition_probability = a01 if previous_source == 0 else a10
                changed = _uniform(seed, slot, node, 0) < transition_probability
                if changed:
                    source[node] = 1 - previous_source
                    state_run_length[node] = 1
                else:
                    state_run_length[node] += 1

                if track_events[configuration] == 1:
                    if previous_source == 1 and source[node] == 0:
                        if event_eligible[node]:
                            completed_events += 1
                            completed_duration_sum += event_duration[node]
                            detected_duration_sum += event_detected_duration[node]
                            if event_onset_zero[node]:
                                conditional_completed += 1
                            else:
                                onset_one_completed += 1
                            if event_detected[node]:
                                delay = event_detection_delay[node]
                                detected_completed += 1
                                detection_delay_sum += delay
                                delay_histogram[run, min(delay, delay_cap)] += 1
                            else:
                                missed_events += 1
                                if event_onset_zero[node]:
                                    conditional_missed += 1
                        event_eligible[node] = False
                        event_detected[node] = False
                        event_onset_zero[node] = False
                        event_duration[node] = 0
                        event_detected_duration[node] = 0
                        event_detection_delay[node] = -1
                    elif previous_source == 0 and source[node] == 1 and measured:
                        event_eligible[node] = True
                        event_onset_zero[node] = gateway_estimate[node] == 0
                        event_detected[node] = gateway_estimate[node] == 1
                        event_detection_delay[node] = 0 if event_detected[node] else -1
                        event_duration[node] = 0
                        event_detected_duration[node] = 0

                gateway_pre_age = (
                    gateway_post_age[node] + 1
                    if source[node] != gateway_estimate[node]
                    else 0
                )
                local_pre_age = (
                    local_post_age[node] + 1
                    if source[node] != device_belief[node]
                    else 0
                )
                local_aoi_pre = local_aoi_post[node] + 1

                code = policy_codes[configuration]
                probability = 0.0
                if code == POLICY_MTA:
                    if local_pre_age >= thresholds[configuration]:
                        probability = access_probability[configuration]
                elif code == POLICY_AOI_THRESHOLD:
                    if local_aoi_pre >= thresholds[configuration]:
                        probability = access_probability[configuration]
                elif code == POLICY_RANDOM:
                    probability = access_probability[configuration]
                elif code == POLICY_TRANSITION_REACTIVE:
                    probability = change_probability[configuration] if changed else 0.0
                elif code == POLICY_HYBRID:
                    probability = (
                        change_probability[configuration]
                        if changed
                        else idle_probability[configuration]
                    )
                else:
                    probability = _schedule_probability(
                        local_pre_age,
                        schedule_edges[configuration],
                        schedule_probabilities[configuration],
                        schedule_counts[configuration],
                    )

                attempted = _uniform(seed, slot, node, 1) < probability
                if attempted:
                    packet_sequence[node] += 1
                    attempt_count += 1
                    success_node = node
                    success_sequence = packet_sequence[node]

                if measured:
                    pre_age_sum += gateway_pre_age
                    weighted_sum += gateway_pre_age * (
                        weight_one if source[node] == 1 else weight_zero
                    )
                    if source[node] == 1:
                        source_one_sum += 1
                    if gateway_estimate[node] == 1:
                        estimate_one_sum += 1
                    if source[node] == 1 and gateway_estimate[node] == 1:
                        true_positive_sum += 1
                    if source[node] != gateway_estimate[node]:
                        error_sum += 1
                    if source[node] == 0 and gateway_estimate[node] == 1:
                        false_alarm_sum += 1
                    if source[node] == 1 and gateway_estimate[node] == 0:
                        missed_state_sum += 1
                    if gateway_estimate[node] != device_belief[node]:
                        disagreement_sum += 1
                    if attempted:
                        attempts += 1
                        if source[node] == gateway_estimate[node]:
                            void_attempts += 1
                        if feedback_required[configuration] == 1:
                            feedback_listens += 1

                gateway_post_age[node] = gateway_pre_age
                local_post_age[node] = local_pre_age
                local_aoi_post[node] = local_aoi_pre

            if attempt_count == 1:
                success_was_correction = (
                    source[success_node] != gateway_estimate[success_node]
                )
                gateway_estimate[success_node] = source[success_node]
                gateway_post_age[success_node] = 0
                gateway_sequence[success_node] = success_sequence
                gateway_delivery_slot[success_node] = slot
                if measured:
                    unique_decodes += 1
                    if success_was_correction:
                        corrections += 1

                if feedback_required[configuration] == 1:
                    ack_uniform = _uniform(seed, slot, success_node, 2)
                    if ack_uniform >= ack_erasure[configuration]:
                        delay = ack_delay[configuration]
                        if delay == 0:
                            if success_sequence > acknowledged_sequence[success_node]:
                                acknowledged_sequence[success_node] = success_sequence
                                device_belief[success_node] = source[success_node]
                                local_post_age[success_node] = 0
                                local_aoi_post[success_node] = 0
                            if measured:
                                ack_receptions += 1
                        else:
                            target = (slot + delay) % queue_size
                            ack_node[target] = success_node
                            ack_sequence[target] = success_sequence
                            ack_value[target] = source[success_node]
                            ack_delivery_slot[target] = slot

            if track_events[configuration] == 1 and measured:
                for node in range(n):
                    if event_eligible[node] and source[node] == 1:
                        if not event_detected[node] and gateway_estimate[node] == 1:
                            event_detected[node] = True
                            event_detection_delay[node] = event_duration[node]
                        event_duration[node] += 1
                        if gateway_estimate[node] == 1:
                            event_detected_duration[node] += 1

        right_censored = 0
        if track_events[configuration] == 1:
            for node in range(n):
                if event_eligible[node]:
                    right_censored += 1

        scalar_float[0, run] = pre_age_sum
        scalar_float[1, run] = weighted_sum
        scalar_int[0, run] = source_one_sum
        scalar_int[1, run] = estimate_one_sum
        scalar_int[2, run] = true_positive_sum
        scalar_int[3, run] = error_sum
        scalar_int[4, run] = false_alarm_sum
        scalar_int[5, run] = missed_state_sum
        scalar_int[6, run] = disagreement_sum
        scalar_int[7, run] = attempts
        scalar_int[8, run] = unique_decodes
        scalar_int[9, run] = corrections
        scalar_int[10, run] = void_attempts
        scalar_int[11, run] = feedback_listens
        scalar_int[12, run] = beacon_listens
        scalar_int[13, run] = ack_receptions
        scalar_int[14, run] = completed_events
        scalar_int[15, run] = missed_events
        scalar_int[16, run] = conditional_completed
        scalar_int[17, run] = conditional_missed
        scalar_float[2, run] = onset_one_completed
        scalar_float[3, run] = detected_completed
        scalar_float[4, run] = detection_delay_sum
        scalar_float[5, run] = completed_duration_sum
        scalar_float[6, run] = detected_duration_sum
        scalar_float[7, run] = right_censored

    return scalar_float, scalar_int, delay_histogram


def _safe_ratio(numerator: NDArray, denominator: NDArray) -> FloatArray:
    left = np.asarray(numerator, dtype=np.float64)
    right = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        left,
        right,
        out=np.full(np.broadcast_shapes(left.shape, right.shape), np.nan, dtype=np.float64),
        where=right != 0,
    )


def _ratio_with_infinity(numerator: NDArray, denominator: NDArray) -> FloatArray:
    left = np.asarray(numerator, dtype=np.float64)
    right = np.asarray(denominator, dtype=np.float64)
    return np.divide(
        left,
        right,
        out=np.full(np.broadcast_shapes(left.shape, right.shape), np.inf, dtype=np.float64),
        where=right != 0,
    )


def _histogram_quantile(histogram: IntArray, probability: float) -> FloatArray:
    output = np.full(histogram.shape[:-1], np.nan, dtype=np.float64)
    for index in np.ndindex(output.shape):
        counts = histogram[index]
        total = int(counts.sum())
        if total:
            target = int(np.ceil(probability * total))
            output[index] = int(np.searchsorted(np.cumsum(counts), target, side="left"))
    return output


def simulate_policy_batch(
    experiments: Iterable[PolicyExperiment],
    config: PolicySimulationConfig,
) -> PolicySimulationResult:
    """Simulate policy/feedback configurations on paired random paths."""

    designs = tuple(experiments)
    if not designs:
        raise ValueError("at least one experiment is required")
    if len({design.name for design in designs}) != len(designs):
        raise ValueError("experiment names must be unique")

    count = len(designs)
    max_bins = max((len(item.policy.schedule_edges) for item in designs), default=0)
    max_bins = max(max_bins, 1)
    edges = np.zeros((count, max_bins), dtype=np.int64)
    probabilities = np.zeros((count, max_bins), dtype=np.float64)
    bin_counts = np.zeros(count, dtype=np.int64)
    for index, design in enumerate(designs):
        bins = len(design.policy.schedule_edges)
        bin_counts[index] = bins
        if bins:
            edges[index, :bins] = design.policy.schedule_edges
            probabilities[index, :bins] = design.policy.schedule_probabilities

    policy_codes = np.asarray(
        [_KIND_TO_CODE[item.policy.kind] for item in designs], dtype=np.int64
    )
    thresholds = np.asarray([item.policy.tau for item in designs], dtype=np.int64)
    access = np.asarray([item.policy.p for item in designs], dtype=np.float64)
    p_change = np.asarray([item.policy.p_change for item in designs], dtype=np.float64)
    p_idle = np.asarray([item.policy.p_idle for item in designs], dtype=np.float64)
    feedback_required = np.asarray(
        [int(item.policy.feedback_required) for item in designs], dtype=np.int64
    )
    ack_erasure = np.asarray(
        [item.feedback.ack_erasure for item in designs], dtype=np.float64
    )
    ack_delay = np.asarray([item.feedback.ack_delay for item in designs], dtype=np.int64)
    resync = np.asarray([item.feedback.resync_period for item in designs], dtype=np.int64)
    track_events = np.asarray([int(item.track_events) for item in designs], dtype=np.int64)
    max_ack_delay = int(ack_delay.max(initial=0))

    scalar_float, scalar_int, delay_histogram = _simulate_policy_kernel(
        policy_codes,
        thresholds,
        access,
        p_change,
        p_idle,
        edges,
        probabilities,
        bin_counts,
        feedback_required,
        ack_erasure,
        ack_delay,
        resync,
        track_events,
        config.n,
        config.a01,
        config.a10,
        config.weight_zero,
        config.weight_one,
        config.slots,
        config.burn,
        config.replicas,
        config.seed_base,
        config.detection_delay_cap,
        max_ack_delay,
    )

    shape = (count, config.replicas)
    floats = scalar_float.reshape((scalar_float.shape[0],) + shape)
    integers = scalar_int.reshape((scalar_int.shape[0],) + shape)
    histograms = delay_histogram.reshape(shape + (config.detection_delay_cap + 1,))
    observed_slots = config.slots - config.burn
    device_slots = observed_slots * config.n

    completed = integers[14]
    missed_events = integers[15]
    conditional_completed = integers[16]
    conditional_missed = integers[17]
    onset_one_completed = floats[2].astype(np.int64)
    detected_completed = floats[3].astype(np.int64)
    detection_delay_sum = floats[4]
    completed_duration = floats[5]
    detected_duration = floats[6]
    right_censored = floats[7].astype(np.int64)

    belief_disagreement = integers[6] / device_slots
    for index, design in enumerate(designs):
        if not design.policy.feedback_required:
            belief_disagreement[index, :] = np.nan

    return PolicySimulationResult(
        names=tuple(item.name for item in designs),
        policies=tuple(item.policy for item in designs),
        feedback=tuple(item.feedback for item in designs),
        effective_seeds=np.asarray(
            [config.seed_base + 104_729 * (replica + 1) for replica in range(config.replicas)],
            dtype=np.int64,
        ),
        mean_pre_aoii=floats[0] / device_slots,
        mean_weighted_pre_aoii=floats[1] / device_slots,
        source_one_probability=integers[0] / device_slots,
        estimate_error_probability=integers[3] / device_slots,
        false_alarm_probability=integers[4] / device_slots,
        missed_state_probability=integers[5] / device_slots,
        belief_disagreement_probability=belief_disagreement,
        state_time_precision=_safe_ratio(integers[2], integers[1]),
        state_time_recall=_safe_ratio(integers[2], integers[0]),
        attempts_per_device_slot=integers[7] / device_slots,
        throughput=integers[8] / observed_slots,
        correction_rate=integers[9] / observed_slots,
        attempts_per_unique_decode=_ratio_with_infinity(integers[7], integers[8]),
        attempts_per_correction=_ratio_with_infinity(integers[7], integers[9]),
        void_attempt_fraction=_safe_ratio(integers[10], integers[7]),
        semantic_efficiency=_safe_ratio(integers[9], integers[7]),
        feedback_listens_per_device_slot=integers[11] / device_slots,
        beacon_listens_per_device_slot=integers[12] / device_slots,
        ack_receptions_per_device_slot=integers[13] / device_slots,
        completed_critical_events=completed,
        missed_critical_events=missed_events,
        conditional_onset_zero_completed=conditional_completed,
        conditional_onset_zero_missed=conditional_missed,
        onset_gateway_one_completed=onset_one_completed,
        detected_completed_events=detected_completed,
        event_missed_detection_probability=_safe_ratio(missed_events, completed),
        conditional_event_miss_probability=_safe_ratio(
            conditional_missed, conditional_completed
        ),
        onset_gateway_one_probability=_safe_ratio(onset_one_completed, completed),
        mean_detection_delay=_safe_ratio(detection_delay_sum, detected_completed),
        p95_detection_delay=_histogram_quantile(histograms, 0.95),
        detected_event_duration_fraction=_safe_ratio(
            detected_duration, completed_duration
        ),
        right_censored_critical_events=right_censored,
        attempts=integers[7],
        unique_decodes=integers[8],
        semantic_corrections=integers[9],
        void_attempts=integers[10],
        feedback_listens=integers[11],
        beacon_listens=integers[12],
        ack_receptions=integers[13],
        detection_delay_histogram=histograms,
    )


def flat_mta(name: str, tau: int, p: float) -> PolicySpec:
    return PolicySpec(name=name, kind="mta", tau=tau, p=p)


def persistent_reactive(name: str, p: float) -> PolicySpec:
    return flat_mta(name, 1, p)


def aoi_threshold(name: str, tau: int, p: float) -> PolicySpec:
    return PolicySpec(name=name, kind="aoi_threshold", tau=tau, p=p)


def random_aloha(name: str, p: float) -> PolicySpec:
    return PolicySpec(name=name, kind="random", p=p)


def transition_reactive(name: str, p: float) -> PolicySpec:
    return PolicySpec(name=name, kind="transition_reactive", p_change=p)


def random_reactive_hybrid(name: str, p_change: float, p_idle: float) -> PolicySpec:
    return PolicySpec(
        name=name,
        kind="hybrid",
        p_change=p_change,
        p_idle=p_idle,
    )


def aoii_schedule(
    name: str,
    edges: Iterable[int],
    probabilities: Iterable[float],
) -> PolicySpec:
    return PolicySpec(
        name=name,
        kind="aoii_schedule",
        schedule_edges=tuple(int(value) for value in edges),
        schedule_probabilities=tuple(float(value) for value in probabilities),
    )
