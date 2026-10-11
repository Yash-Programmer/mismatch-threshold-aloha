"""Reference Monte Carlo simulator using the canonical pure slot kernel."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .event_accounting import CriticalEventTracker
from .slot import NetworkState, complete_slot, prepare_slot


@dataclass(frozen=True)
class SimulationConfig:
    n: int
    a01: float
    a10: float
    tau: int
    p: float
    slots: int = 100_000
    burn: int = 5_000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be positive")
        if not 0.0 <= self.a01 <= 1.0 or not 0.0 <= self.a10 <= 1.0:
            raise ValueError("source transition probabilities must lie in [0,1]")
        if self.a01 + self.a10 == 0.0:
            raise ValueError("at least one source transition probability must be positive")
        if self.tau < 1:
            raise ValueError("tau must be at least one")
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must lie in [0,1]")
        if self.slots < 1 or not 0 <= self.burn < self.slots:
            raise ValueError("require 0 <= burn < slots")


@dataclass(frozen=True)
class SimulationResult:
    mean_pre_aoii: float
    mean_post_aoii: float
    throughput: float
    attempts_per_slot: float
    attempts_per_success: float
    completed_critical_events: int
    missed_critical_events: int
    missed_detection_probability: float
    right_censored_critical_events: int


def _stationary_initial_source(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    probability_one = config.a01 / (config.a01 + config.a10)
    return (rng.random(config.n) < probability_one).astype(np.int64)


def _transition_source(
    source: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    draws = rng.random(config.n)
    next_source = source.copy()
    next_source[(source == 0) & (draws < config.a01)] = 1
    next_source[(source == 1) & (draws < config.a10)] = 0
    return next_source


def simulate_mta(config: SimulationConfig) -> SimulationResult:
    """Simulate MTA and charge pre-access AoII.

    Critical-event statistics include only events that begin after burn-in and
    end before the run terminates.  Ongoing events are reported as censored,
    never silently counted as misses.
    """

    rng = np.random.default_rng(config.seed)
    source = _stationary_initial_source(config, rng)
    state = NetworkState(
        source=source,
        gateway_estimate=source,
        post_age=np.zeros(config.n, dtype=np.int64),
    )

    pre_age_sum = 0.0
    post_age_sum = 0.0
    attempts = 0
    successes = 0

    event_tracker = CriticalEventTracker(config.n)

    for slot in range(config.slots):
        if slot == config.burn:
            event_tracker.begin_observation()

        previous_source = state.source
        next_source = _transition_source(previous_source, config, rng)

        event_tracker.observe_transition(previous_source, next_source)

        prepared = prepare_slot(state, next_source, config.tau)
        slot_attempts = prepared.active & (rng.random(config.n) < config.p)
        outcome = complete_slot(prepared, slot_attempts)

        if slot >= config.burn:
            pre_age_sum += float(outcome.pre_age.sum())
            post_age_sum += float(outcome.next_state.post_age.sum())
            attempts += int(outcome.attempts.sum())
            successes += outcome.successes
            if outcome.success_index is not None:
                event_tracker.observe_success(outcome.success_index, next_source)

        state = outcome.next_state

    observed_slots = config.slots - config.burn
    denominator = observed_slots * config.n
    attempts_per_success = float("inf") if successes == 0 else attempts / successes
    events = event_tracker.snapshot()
    return SimulationResult(
        mean_pre_aoii=pre_age_sum / denominator,
        mean_post_aoii=post_age_sum / denominator,
        throughput=successes / observed_slots,
        attempts_per_slot=attempts / observed_slots,
        attempts_per_success=attempts_per_success,
        completed_critical_events=events.completed,
        missed_critical_events=events.missed,
        missed_detection_probability=events.missed_detection_probability,
        right_censored_critical_events=events.right_censored,
    )
