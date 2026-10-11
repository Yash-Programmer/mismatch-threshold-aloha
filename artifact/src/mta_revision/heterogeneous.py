"""Estimator-aware class chains and heterogeneous mean-field equations.

The local chain is exact for a fixed tagged-device success hazard.  It keeps
the source, estimator memory, and the categories ``0,...,tau-1,A``.  The
active category has an unbounded age reward whose first moment is recovered
from an affine stationary moment equation rather than an age truncation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .estimators import (
    BinaryMarkovSource,
    estimator_name,
    map_stabilization_horizon,
    open_loop_map_estimate,
)


FloatArray = NDArray[np.float64]
LocalState = tuple[int, int, int, int]


@dataclass(frozen=True)
class SourceClass:
    name: str
    count: int
    a01: float
    a10: float
    tau: int
    p: float
    estimator: str = "decode_hold"
    weight_zero: float = 1.0
    weight_one: float = 1.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("class name cannot be empty")
        if self.count < 1:
            raise ValueError("class count must be positive")
        BinaryMarkovSource(self.a01, self.a10)
        if self.tau < 1:
            raise ValueError("tau must be at least one")
        if not 0.0 < self.p <= 1.0:
            raise ValueError("p must lie in (0,1]")
        if self.weight_zero < 0.0 or self.weight_one < 0.0:
            raise ValueError("state weights cannot be negative")
        object.__setattr__(self, "estimator", estimator_name(self.estimator))

    @property
    def source(self) -> BinaryMarkovSource:
        return BinaryMarkovSource(self.a01, self.a10)


@dataclass(frozen=True)
class LocalClassMetrics:
    other_silence_probability: float
    active_success_probability: float
    active_probability: float
    attempt_probability: float
    tagged_success_rate: float
    mean_pre_aoii: float
    mean_weighted_pre_aoii: float
    estimate_error_probability: float
    false_alarm_probability: float
    missed_state_probability: float
    active_derivative_wrt_silence: float
    stationarity_residual_l1: float
    normalization_residual: float


@dataclass(frozen=True)
class HeterogeneousEquilibrium:
    classes: tuple[SourceClass, ...]
    q: FloatArray
    other_silence_probability: FloatArray
    local_metrics: tuple[LocalClassMetrics, ...]
    jacobian: FloatArray
    spectral_radius: float
    fixed_point_residual_inf: float
    iterations: int
    throughput: float
    mean_pre_aoii: float
    mean_weighted_pre_aoii: float
    mean_attempt_probability: float


@dataclass(frozen=True)
class _LocalOperators:
    states: tuple[LocalState, ...]
    transition_zero: FloatArray
    transition_derivative: FloatArray
    moment_zero: FloatArray
    moment_derivative: FloatArray
    constant_zero: FloatArray
    constant_derivative: FloatArray
    active_mask: NDArray[np.bool_]
    estimate: NDArray[np.int8]
    source_state: NDArray[np.int8]
    silent_age: FloatArray


def _effective_estimator(model: SourceClass) -> str:
    if model.estimator == "open_loop_map" and model.source.is_symmetric:
        return "decode_hold"
    return model.estimator


def _phase_cap(model: SourceClass, last: int) -> int:
    if _effective_estimator(model) == "decode_hold":
        return 0
    horizon = map_stabilization_horizon(model.source)
    assert horizon is not None
    majority = 1 if model.source.stationary_one > 0.5 else 0
    return 1 if last == majority else horizon


def _phase_values(model: SourceClass, last: int) -> tuple[int, ...]:
    cap = _phase_cap(model, last)
    return (0,) if cap == 0 else tuple(range(1, cap + 1))


def _estimate(model: SourceClass, last: int, phase: int) -> int:
    if _effective_estimator(model) == "decode_hold":
        return last
    return open_loop_map_estimate(model.source, last, phase)


def _next_phase(model: SourceClass, phase: int, success: bool) -> int:
    if _effective_estimator(model) == "decode_hold":
        return 0
    if success:
        # The caller changes the last delivered state; its phase starts at one.
        return 1
    raise RuntimeError("non-success phase update requires the retained last state")


def _retained_next_phase(model: SourceClass, last: int, phase: int) -> int:
    if _effective_estimator(model) == "decode_hold":
        return 0
    return min(phase + 1, _phase_cap(model, last))


def _source_transition_probability(model: SourceClass, current: int, nxt: int) -> float:
    if current == 0:
        return model.a01 if nxt == 1 else 1.0 - model.a01
    return model.a10 if nxt == 0 else 1.0 - model.a10


@lru_cache(maxsize=None)
def _local_operators(model: SourceClass) -> _LocalOperators:
    states: list[LocalState] = []
    for source_state in (0, 1):
        for last in (0, 1):
            for phase in _phase_values(model, last):
                estimate = _estimate(model, last, phase)
                if source_state == estimate:
                    states.append((source_state, last, phase, 0))
                else:
                    states.extend(
                        (source_state, last, phase, category)
                        for category in range(1, model.tau + 1)
                    )
    index = {state: position for position, state in enumerate(states)}
    size = len(states)
    q0 = np.zeros((size, size), dtype=np.float64)
    dq = np.zeros((size, size), dtype=np.float64)
    c0 = np.zeros((size, size), dtype=np.float64)
    dc = np.zeros((size, size), dtype=np.float64)
    k0 = np.zeros((size, size), dtype=np.float64)
    dk = np.zeros((size, size), dtype=np.float64)

    for row, (source_state, last, phase, category) in enumerate(states):
        active = category == model.tau
        branches = ((False, 1.0, 0.0),)
        if active:
            # Probability is 1-s for failure and s for success.
            branches = ((False, 1.0, -1.0), (True, 0.0, 1.0))
        for success, base_weight, derivative_weight in branches:
            next_last = source_state if success else last
            next_phase = (
                _next_phase(model, phase, True)
                if success
                else _retained_next_phase(model, last, phase)
            )
            for next_source in (0, 1):
                source_probability = _source_transition_probability(
                    model, source_state, next_source
                )
                next_estimate = _estimate(model, next_last, next_phase)
                if next_source == next_estimate:
                    next_category = 0
                elif success or category == 0:
                    next_category = min(1, model.tau)
                else:
                    next_category = min(category + 1, model.tau)
                target = index[(next_source, next_last, next_phase, next_category)]
                probability_zero = base_weight * source_probability
                probability_derivative = derivative_weight * source_probability
                q0[row, target] += probability_zero
                dq[row, target] += probability_derivative

                if next_category == model.tau:
                    persistent = (
                        not success and category == model.tau and category > 0
                    )
                    coefficient = 1.0 if persistent else 0.0
                    if persistent:
                        constant = 1.0
                    elif success or category == 0:
                        constant = 1.0
                    else:
                        constant = float(category + 1)
                    c0[target, row] += probability_zero * coefficient
                    dc[target, row] += probability_derivative * coefficient
                    k0[row, target] += probability_zero * constant
                    dk[row, target] += probability_derivative * constant

    if np.max(np.abs(q0.sum(axis=1) - 1.0)) > 3e-12:
        raise RuntimeError("zero-success local transition is not stochastic")
    if np.max(np.abs(dq.sum(axis=1))) > 3e-12:
        raise RuntimeError("local transition derivative rows do not sum to zero")
    state_array = np.asarray(states, dtype=np.int64)
    estimates = np.asarray(
        [_estimate(model, last, phase) for _, last, phase, _ in states],
        dtype=np.int8,
    )
    active_mask = state_array[:, 3] == model.tau
    return _LocalOperators(
        states=tuple(states),
        transition_zero=q0,
        transition_derivative=dq,
        moment_zero=c0,
        moment_derivative=dc,
        constant_zero=k0,
        constant_derivative=dk,
        active_mask=active_mask,
        estimate=estimates,
        source_state=state_array[:, 0].astype(np.int8),
        silent_age=np.where(active_mask, 0.0, state_array[:, 3].astype(np.float64)),
    )


def _stationary_distribution(transition: FloatArray) -> tuple[FloatArray, float, float]:
    size = transition.shape[0]
    matrix = transition.T - np.eye(size)
    rhs = np.zeros(size, dtype=np.float64)
    matrix[-1, :] = 1.0
    rhs[-1] = 1.0
    try:
        stationary = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        stationary = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    stationary[np.abs(stationary) < 2e-15] = 0.0
    if np.min(stationary) < -2e-10:
        raise RuntimeError("local stationary distribution contains negative mass")
    stationary = np.maximum(stationary, 0.0)
    stationary /= stationary.sum()
    residual = float(np.linalg.norm(stationary @ transition - stationary, ord=1))
    normalization = abs(float(stationary.sum()) - 1.0)
    return stationary, residual, normalization


def _stationary_sensitivity(
    transition: FloatArray,
    derivative: FloatArray,
    stationary: FloatArray,
) -> FloatArray:
    size = transition.shape[0]
    matrix = np.eye(size) - transition.T
    rhs = derivative.T @ stationary
    matrix[-1, :] = 1.0
    rhs[-1] = 0.0
    sensitivity = np.linalg.solve(matrix, rhs)
    if abs(float(sensitivity.sum())) > 2e-9:
        raise RuntimeError("stationary sensitivity violates normalization")
    return sensitivity


def local_transition_matrix(
    model: SourceClass,
    other_silence_probability: float,
) -> tuple[tuple[LocalState, ...], FloatArray]:
    """Return states and the row-stochastic local transition matrix."""

    if not 0.0 <= other_silence_probability <= 1.0:
        raise ValueError("other_silence_probability must lie in [0,1]")
    operators = _local_operators(model)
    success = model.p * other_silence_probability
    transition = operators.transition_zero + success * operators.transition_derivative
    transition.setflags(write=False)
    return operators.states, transition


def solve_local_class(
    model: SourceClass,
    other_silence_probability: float,
) -> LocalClassMetrics:
    """Solve a class chain for a fixed all-other-devices-silent probability."""

    if not 0.0 < other_silence_probability <= 1.0:
        raise ValueError("other_silence_probability must lie in (0,1]")
    operators = _local_operators(model)
    success = model.p * other_silence_probability
    transition = operators.transition_zero + success * operators.transition_derivative
    stationary, residual, normalization = _stationary_distribution(transition)
    sensitivity_s = _stationary_sensitivity(
        transition, operators.transition_derivative, stationary
    )
    active_probability = float(stationary[operators.active_mask].sum())
    active_derivative_s = float(sensitivity_s[operators.active_mask].sum())

    coefficient = operators.moment_zero + success * operators.moment_derivative
    constants = operators.constant_zero + success * operators.constant_derivative
    forcing = stationary @ constants
    active_moment = np.linalg.solve(np.eye(transition.shape[0]) - coefficient, forcing)
    active_moment[np.abs(active_moment) < 2e-14] = 0.0
    if np.min(active_moment) < -2e-9:
        raise RuntimeError("active age moment contains negative mass")

    silent_reward = float(np.dot(stationary, operators.silent_age))
    mean_pre_aoii = silent_reward + float(active_moment.sum())
    weights = np.where(
        operators.source_state == 0, model.weight_zero, model.weight_one
    )
    mean_weighted = float(
        np.dot(stationary, operators.silent_age * weights)
        + np.dot(active_moment, weights)
    )
    false_alarm = float(
        stationary[(operators.source_state == 0) & (operators.estimate == 1)].sum()
    )
    missed_state = float(
        stationary[(operators.source_state == 1) & (operators.estimate == 0)].sum()
    )
    return LocalClassMetrics(
        other_silence_probability=other_silence_probability,
        active_success_probability=success,
        active_probability=active_probability,
        attempt_probability=model.p * active_probability,
        tagged_success_rate=success * active_probability,
        mean_pre_aoii=mean_pre_aoii,
        mean_weighted_pre_aoii=mean_weighted,
        estimate_error_probability=false_alarm + missed_state,
        false_alarm_probability=false_alarm,
        missed_state_probability=missed_state,
        active_derivative_wrt_silence=model.p * active_derivative_s,
        stationarity_residual_l1=residual,
        normalization_residual=normalization,
    )


def _active_probability_only(
    model: SourceClass,
    other_silence_probability: float,
) -> float:
    operators = _local_operators(model)
    success = model.p * other_silence_probability
    transition = operators.transition_zero + success * operators.transition_derivative
    stationary, _, _ = _stationary_distribution(transition)
    return float(stationary[operators.active_mask].sum())


def _other_silence(classes: tuple[SourceClass, ...], q: FloatArray) -> FloatArray:
    if np.any(q < 0.0) or np.any(q >= 1.0):
        raise ValueError("attempt probabilities must lie in [0,1)")
    counts = np.asarray([model.count for model in classes], dtype=np.float64)
    log_idle = np.log1p(-q)
    total = float(np.dot(counts, log_idle))
    return np.exp(total - log_idle)


def heterogeneous_fixed_point_map(
    classes: tuple[SourceClass, ...] | list[SourceClass],
    q: FloatArray,
) -> FloatArray:
    """Evaluate the class-indexed first-order map at an arbitrary load vector."""

    models = tuple(classes)
    vector = np.asarray(q, dtype=np.float64)
    if vector.shape != (len(models),):
        raise ValueError("q shape does not match number of classes")
    silence = _other_silence(models, vector)
    mapped = np.asarray(
        [
            model.p * _active_probability_only(model, float(class_silence))
            for model, class_silence in zip(models, silence)
        ],
        dtype=np.float64,
    )
    return mapped


def solve_heterogeneous_mean_field(
    classes: tuple[SourceClass, ...] | list[SourceClass],
    *,
    initial_q: FloatArray | None = None,
    damping: float = 0.55,
    tolerance: float = 2e-11,
    max_iterations: int = 800,
) -> HeterogeneousEquilibrium:
    """Solve a locally attracting class-indexed first-order fixed point."""

    models = tuple(classes)
    if not models:
        raise ValueError("at least one source class is required")
    if len({model.name for model in models}) != len(models):
        raise ValueError("class names must be unique")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must lie in (0,1]")
    if initial_q is None:
        q = np.zeros(len(models), dtype=np.float64)
    else:
        q = np.asarray(initial_q, dtype=np.float64).copy()
        if q.shape != (len(models),):
            raise ValueError("initial_q shape does not match number of classes")

    for iteration in range(1, max_iterations + 1):
        updated = heterogeneous_fixed_point_map(models, q)
        if float(np.max(np.abs(updated - q))) <= tolerance:
            q = updated
            break
        q = (1.0 - damping) * q + damping * updated
    else:
        raise RuntimeError("heterogeneous mean-field iteration did not converge")

    silence = _other_silence(models, q)
    local = tuple(
        solve_local_class(model, float(class_silence))
        for model, class_silence in zip(models, silence)
    )
    mapped = np.asarray(
        [model.p * metrics.active_probability for model, metrics in zip(models, local)],
        dtype=np.float64,
    )
    residual = float(np.max(np.abs(mapped - q)))
    counts = np.asarray([model.count for model in models], dtype=np.float64)
    jacobian = np.empty((len(models), len(models)), dtype=np.float64)
    for class_index, (model, metrics) in enumerate(zip(models, local)):
        for other_index, other_model in enumerate(models):
            multiplicity = other_model.count - int(class_index == other_index)
            channel_derivative = (
                -multiplicity * silence[class_index] / (1.0 - q[other_index])
            )
            jacobian[class_index, other_index] = (
                model.p
                * metrics.active_derivative_wrt_silence
                * channel_derivative
            )
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(jacobian))))
    population = float(counts.sum())
    throughput = float(np.dot(counts * q, silence))
    mean_pre_aoii = float(
        np.dot(counts, [metrics.mean_pre_aoii for metrics in local]) / population
    )
    mean_weighted = float(
        np.dot(counts, [metrics.mean_weighted_pre_aoii for metrics in local])
        / population
    )
    q.setflags(write=False)
    silence.setflags(write=False)
    jacobian.setflags(write=False)
    return HeterogeneousEquilibrium(
        classes=models,
        q=q,
        other_silence_probability=silence,
        local_metrics=local,
        jacobian=jacobian,
        spectral_radius=spectral_radius,
        fixed_point_residual_inf=residual,
        iterations=iteration,
        throughput=throughput,
        mean_pre_aoii=mean_pre_aoii,
        mean_weighted_pre_aoii=mean_weighted,
        mean_attempt_probability=float(np.dot(counts, q) / population),
    )
