"""Second-order pair closure and exact finite-population occupancy reference.

The activity dynamics are lumpable into the categories
``{0,1,...,tau-1,A}``, where ``A`` contains every pre-access age at least
``tau``.  Although the exact age is lost inside ``A``, its stationary first
moment is recovered exactly from an affine moment equation: a persisting
active age becomes ``D+1`` and every new entrant has known age ``tau``.

The occupancy construction is exact for a finite homogeneous symmetric
network but grows as ``binom(n+tau, tau)``.  The pair construction retains two
labelled devices and closes only the other ``n-2`` devices as independent; it
therefore scales as ``(tau+1)^2`` and exposes the leading active-state
correlation ignored by first-order mean field.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb
from typing import Iterable, Iterator

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.stats import binom


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PairClosureResult:
    q: float
    active_probability: float
    joint_active_probability: float
    active_correlation: float
    tagged_success_rate: float
    throughput: float
    mean_pre_aoii: float
    fixed_point_residual: float
    stationarity_residual_l1: float
    outer_iterations: int
    stationary_iterations: int


@dataclass(frozen=True)
class OccupancyReferenceResult:
    state_count: int
    q: float
    active_probability: float
    throughput: float
    mean_pre_aoii: float
    stationarity_residual_l1: float
    normalization_residual: float
    stationary_iterations: int


@dataclass(frozen=True)
class ActiveCountClosureResult:
    entry_probability: float
    q: float
    active_probability: float
    throughput: float
    mean_pre_aoii: float
    active_count_variance: float
    fano_factor: float
    entry_residual: float
    stationarity_residual_l1: float
    outer_iterations: int


@dataclass(frozen=True)
class _EventOperators:
    transition: csr_matrix
    moment_one: csr_matrix
    moment_two: csr_matrix | None
    constant_one: csr_matrix
    constant_two: csr_matrix | None


def _validate(n: int, a: float, tau: int, p: float) -> None:
    if n < 1:
        raise ValueError("n must be positive")
    if not 0.0 < a < 1.0:
        raise ValueError("a must lie strictly between zero and one")
    if tau < 1:
        raise ValueError("tau must be at least one")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0,1]")


def _power_stationary(
    transition: csr_matrix,
    initial: FloatArray | None = None,
    *,
    tolerance: float = 2e-13,
    max_iterations: int = 200_000,
) -> tuple[FloatArray, int, float]:
    size = transition.shape[0]
    if transition.shape != (size, size):
        raise ValueError("transition matrix must be square")
    if initial is None:
        distribution = np.full(size, 1.0 / size, dtype=np.float64)
    else:
        distribution = np.asarray(initial, dtype=np.float64).copy()
        if distribution.shape != (size,) or np.any(distribution < 0.0):
            raise ValueError("invalid stationary initializer")
        distribution /= distribution.sum()
    for iteration in range(1, max_iterations + 1):
        updated = np.asarray(distribution @ transition).ravel()
        error = float(np.linalg.norm(updated - distribution, ord=1))
        distribution = updated
        if error <= tolerance:
            residual = float(np.linalg.norm(np.asarray(distribution @ transition).ravel() - distribution, ord=1))
            return distribution, iteration, residual
    raise RuntimeError("stationary power iteration did not converge")


def _direct_stationary(transition: csr_matrix) -> tuple[FloatArray, int, float]:
    """Solve the sparse balance equations with one normalization row."""

    size = transition.shape[0]
    system = (transition.T - eye(size, format="csr")).tolil()
    system[-1, :] = np.ones(size, dtype=np.float64)
    rhs = np.zeros(size, dtype=np.float64)
    rhs[-1] = 1.0
    stationary = np.asarray(spsolve(system.tocsr(), rhs), dtype=np.float64)
    stationary[np.abs(stationary) < 2e-14] = 0.0
    if np.min(stationary) < -2e-10:
        raise RuntimeError("stationary solve produced negative probability mass")
    stationary = np.maximum(stationary, 0.0)
    stationary /= stationary.sum()
    residual = float(
        np.linalg.norm(np.asarray(stationary @ transition).ravel() - stationary, ord=1)
    )
    return stationary, 1, residual


def _next_category_affine(
    category: int,
    tau: int,
    success: bool,
    flipped: bool,
) -> tuple[int, float, float]:
    """Return next category and ``D'=coefficient*D+constant`` in A."""

    active = tau
    if category == 0:
        if not flipped:
            return 0, 0.0, 0.0
        destination = 1 if tau > 1 else active
        return destination, 0.0, 1.0 if destination == active else 0.0
    if category < active:
        if flipped:
            return 0, 0.0, 0.0
        destination = category + 1
        return destination, 0.0, float(tau) if destination == active else 0.0
    if success:
        if not flipped:
            return 0, 0.0, 0.0
        destination = 1 if tau > 1 else active
        return destination, 0.0, 1.0 if destination == active else 0.0
    if flipped:
        return 0, 0.0, 0.0
    return active, 1.0, 1.0


def _binary_choices(enabled: bool, probability: float) -> tuple[tuple[bool, float], ...]:
    if not enabled:
        return ((False, 1.0),)
    if probability == 0.0:
        return ((False, 1.0),)
    if probability == 1.0:
        return ((True, 1.0),)
    return ((False, 1.0 - probability), (True, probability))


def _pair_operators(n: int, a: float, tau: int, p: float, q_external: float) -> _EventOperators:
    if n < 2:
        raise ValueError("pair closure requires n at least two")
    categories = tau + 1
    size = categories**2
    external_silence = (1.0 - q_external) ** (n - 2)
    sources: list[int] = []
    targets: list[int] = []
    probabilities: list[float] = []
    coefficient_one: list[float] = []
    coefficient_two: list[float] = []
    constant_one: list[float] = []
    constant_two: list[float] = []

    for first in range(categories):
        for second in range(categories):
            source_index = first * categories + second
            for attempt_one, probability_one in _binary_choices(first == tau, p):
                for attempt_two, probability_two in _binary_choices(second == tau, p):
                    for no_external, probability_external in (
                        ((True, external_silence), (False, 1.0 - external_silence))
                    ):
                        access_probability = probability_one * probability_two * probability_external
                        if access_probability == 0.0:
                            continue
                        success_one = attempt_one and not attempt_two and no_external
                        success_two = attempt_two and not attempt_one and no_external
                        for flip_one, flip_probability_one in _binary_choices(True, a):
                            for flip_two, flip_probability_two in _binary_choices(True, a):
                                probability = access_probability * flip_probability_one * flip_probability_two
                                if probability == 0.0:
                                    continue
                                next_one, coeff_one, const_one = _next_category_affine(
                                    first, tau, success_one, flip_one
                                )
                                next_two, coeff_two, const_two = _next_category_affine(
                                    second, tau, success_two, flip_two
                                )
                                sources.append(source_index)
                                targets.append(next_one * categories + next_two)
                                probabilities.append(probability)
                                coefficient_one.append(coeff_one)
                                coefficient_two.append(coeff_two)
                                constant_one.append(const_one)
                                constant_two.append(const_two)

    shape = (size, size)
    transition = coo_matrix((probabilities, (sources, targets)), shape=shape).tocsr()
    moment_one = coo_matrix(
        (np.asarray(probabilities) * np.asarray(coefficient_one), (targets, sources)), shape=shape
    ).tocsr()
    moment_two = coo_matrix(
        (np.asarray(probabilities) * np.asarray(coefficient_two), (targets, sources)), shape=shape
    ).tocsr()
    constants_one = coo_matrix(
        (np.asarray(probabilities) * np.asarray(constant_one), (sources, targets)), shape=shape
    ).tocsr()
    constants_two = coo_matrix(
        (np.asarray(probabilities) * np.asarray(constant_two), (sources, targets)), shape=shape
    ).tocsr()
    row_error = np.max(np.abs(np.asarray(transition.sum(axis=1)).ravel() - 1.0))
    if row_error > 2e-12:
        raise RuntimeError(f"pair transition rows are not stochastic: {row_error}")
    return _EventOperators(
        transition=transition,
        moment_one=moment_one,
        moment_two=moment_two,
        constant_one=constants_one,
        constant_two=constants_two,
    )


def _blend_pair_operators(
    externally_busy: _EventOperators,
    externally_silent: _EventOperators,
    silence_probability: float,
) -> _EventOperators:
    """Exploit the affine dependence on the external-silence event."""

    def blend(first: csr_matrix | None, second: csr_matrix | None) -> csr_matrix | None:
        if first is None or second is None:
            return None
        return (first + silence_probability * (second - first)).tocsr()

    transition = blend(externally_busy.transition, externally_silent.transition)
    moment_one = blend(externally_busy.moment_one, externally_silent.moment_one)
    constant_one = blend(externally_busy.constant_one, externally_silent.constant_one)
    assert transition is not None and moment_one is not None and constant_one is not None
    return _EventOperators(
        transition=transition,
        moment_one=moment_one,
        moment_two=blend(externally_busy.moment_two, externally_silent.moment_two),
        constant_one=constant_one,
        constant_two=blend(externally_busy.constant_two, externally_silent.constant_two),
    )


def _affine_stationary_moment(
    stationary: FloatArray,
    coefficient: csr_matrix,
    constants: csr_matrix,
) -> FloatArray:
    forcing = np.asarray(stationary @ constants).ravel()
    moment = spsolve(eye(coefficient.shape[0], format="csr") - coefficient, forcing)
    moment = np.asarray(moment, dtype=np.float64)
    moment[np.abs(moment) < 1e-14] = 0.0
    if np.min(moment) < -2e-10:
        raise RuntimeError("affine age moment contains negative mass")
    return moment


def _binomial_pmf(count: int, probability: float) -> FloatArray:
    if count == 0:
        return np.ones(1, dtype=np.float64)
    return np.asarray(binom.pmf(np.arange(count + 1), count, probability), dtype=np.float64)


def _active_count_operators(
    n: int,
    a: float,
    tau: int,
    p: float,
    entry_probability: float,
) -> _EventOperators:
    """Build the active-count closure for a fixed inactive entry hazard."""

    size = n + 1
    transition_dense = np.zeros((size, size), dtype=np.float64)
    moment_dense = np.zeros((size, size), dtype=np.float64)
    constant_dense = np.zeros((size, size), dtype=np.float64)
    x = 1.0 - a

    for active_count in range(size):
        success_probability = (
            active_count * p * (1.0 - p) ** (active_count - 1)
            if active_count > 0
            else 0.0
        )
        access_cases = [(False, 1.0 - success_probability)]
        if success_probability > 0.0:
            access_cases.append((True, success_probability))
        for success, access_probability in access_cases:
            failed_count = active_count - (1 if success else 0)
            survivor_pmf = _binomial_pmf(failed_count, x)
            entrant_pmf = _binomial_pmf(n - active_count, a if tau == 1 else entry_probability)
            survivor_weighted = np.arange(failed_count + 1, dtype=np.float64) * survivor_pmf
            entrant_weighted = np.arange(n - active_count + 1, dtype=np.float64) * entrant_pmf
            success_flip_cases = ((0, 1.0),)
            if tau == 1 and success:
                success_flip_cases = ((0, 1.0 - a), (1, a))
            for success_entry, success_entry_probability in success_flip_cases:
                branch_weight = access_probability * success_entry_probability
                probability_by_total = np.convolve(survivor_pmf, entrant_pmf)
                persisting_by_total = np.convolve(survivor_weighted, entrant_pmf)
                entrants_by_total = np.convolve(survivor_pmf, entrant_weighted)
                constants_by_total = (
                    persisting_by_total
                    + tau * entrants_by_total
                    + tau * success_entry * probability_by_total
                )
                start = success_entry
                stop = start + probability_by_total.size
                transition_dense[active_count, start:stop] += branch_weight * probability_by_total
                if active_count > 0:
                    moment_dense[start:stop, active_count] += (
                        branch_weight * persisting_by_total / active_count
                    )
                constant_dense[active_count, start:stop] += branch_weight * constants_by_total

    transition = csr_matrix(transition_dense)
    moment = csr_matrix(moment_dense)
    constants = csr_matrix(constant_dense)
    row_error = np.max(np.abs(np.asarray(transition.sum(axis=1)).ravel() - 1.0))
    if row_error > 3e-12:
        raise RuntimeError(f"active-count transition rows are not stochastic: {row_error}")
    return _EventOperators(
        transition=transition,
        moment_one=moment,
        moment_two=None,
        constant_one=constants,
        constant_two=None,
    )


def solve_active_count_closure(
    n: int,
    a: float,
    tau: int,
    p: float,
    *,
    initial_entry_probability: float | None = None,
    damping: float = 0.6,
    tolerance: float = 2e-11,
    max_outer_iterations: int = 500,
) -> ActiveCountClosureResult:
    """Solve a system-size active-count closure.

    The collision probability is evaluated exactly conditional on the random
    active count.  For ``tau>1``, silent phases are closed by a common inactive
    entry hazard whose fixed point enforces the exact state-one balance and
    the deterministic silent-age progression.  For ``tau=1`` the active-count
    chain is exact and the entry probability is simply ``a``.
    """

    _validate(n, a, tau, p)
    r = (1.0 - a) ** (tau - 1)
    if tau == 1:
        entry_probability = a
    elif initial_entry_probability is None:
        entry_probability = min(1.0, a * r / max(2.0 - r, 1e-15))
    else:
        entry_probability = float(initial_entry_probability)
    if not 0.0 <= entry_probability <= 1.0:
        raise ValueError("initial entry probability must lie in [0,1]")

    for outer in range(1, max_outer_iterations + 1):
        operators = _active_count_operators(n, a, tau, p, entry_probability)
        stationary, _, residual = _direct_stationary(operators.transition)
        counts = np.arange(n + 1, dtype=np.float64)
        mean_count = float(np.dot(stationary, counts))
        active_probability = mean_count / n
        success_by_count = np.where(
            counts > 0,
            counts * p * np.power(1.0 - p, np.maximum(counts - 1.0, 0.0)),
            0.0,
        )
        throughput = float(np.dot(stationary, success_by_count))
        success_per_device = throughput / n
        if tau == 1:
            target_entry = a
        else:
            inactive_probability = max(1.0 - active_probability, 1e-15)
            u1 = a * (1.0 - active_probability + success_per_device) / (2.0 - r)
            target_entry = min(1.0, max(0.0, u1 * r / inactive_probability))
        if abs(target_entry - entry_probability) <= tolerance:
            entry_probability = target_entry
            break
        entry_probability = (1.0 - damping) * entry_probability + damping * target_entry
    else:
        raise RuntimeError("active-count entry fixed point did not converge")

    operators = _active_count_operators(n, a, tau, p, entry_probability)
    stationary, _, stationarity_residual = _direct_stationary(operators.transition)
    counts = np.arange(n + 1, dtype=np.float64)
    mean_count = float(np.dot(stationary, counts))
    active_probability = mean_count / n
    q = p * active_probability
    success_by_count = np.where(
        counts > 0,
        counts * p * np.power(1.0 - p, np.maximum(counts - 1.0, 0.0)),
        0.0,
    )
    throughput = float(np.dot(stationary, success_by_count))
    success_per_device = throughput / n
    if tau == 1:
        target_entry = a
        silent_reward = 0.0
    else:
        inactive_probability = max(1.0 - active_probability, 1e-15)
        u1 = a * (1.0 - active_probability + success_per_device) / (2.0 - r)
        target_entry = u1 * r / inactive_probability
        silent_sum = sum(age * (1.0 - a) ** (age - 1) for age in range(1, tau))
        silent_reward = u1 * silent_sum
    active_moment = _affine_stationary_moment(
        stationary, operators.moment_one, operators.constant_one
    )
    variance = float(np.dot(stationary, (counts - mean_count) ** 2))
    return ActiveCountClosureResult(
        entry_probability=entry_probability,
        q=q,
        active_probability=active_probability,
        throughput=throughput,
        mean_pre_aoii=silent_reward + float(active_moment.sum()) / n,
        active_count_variance=variance,
        fano_factor=0.0 if mean_count == 0.0 else variance / mean_count,
        entry_residual=abs(target_entry - entry_probability),
        stationarity_residual_l1=stationarity_residual,
        outer_iterations=outer,
    )


def solve_pair_closure(
    n: int,
    a: float,
    tau: int,
    p: float,
    *,
    initial_q: float = 0.0,
    damping: float = 0.55,
    q_tolerance: float = 2e-11,
    stationary_tolerance: float = 2e-13,
    max_outer_iterations: int = 400,
) -> PairClosureResult:
    """Solve the low-initialized second-order closure.

    ``initial_q=0`` selects the continuation connected to the empty-load
    state.  Supplying a high initial value can be used to inspect a coexisting
    high-load branch; no uniqueness is presumed.
    """

    _validate(n, a, tau, p)
    if n < 2:
        raise ValueError("pair closure requires n at least two")
    if not 0.0 <= initial_q <= p:
        raise ValueError("initial_q must lie in [0,p]")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must lie in (0,1]")

    q = initial_q
    stationary: FloatArray | None = None
    total_stationary_iterations = 0
    externally_silent = _pair_operators(n, a, tau, p, 0.0)
    externally_busy = (
        externally_silent if n == 2 else _pair_operators(n, a, tau, p, 1.0)
    )
    for outer in range(1, max_outer_iterations + 1):
        silence_probability = (1.0 - q) ** (n - 2)
        operators = _blend_pair_operators(
            externally_busy, externally_silent, silence_probability
        )
        stationary, iterations, residual = _direct_stationary(operators.transition)
        total_stationary_iterations += iterations
        categories = tau + 1
        grid_first = np.repeat(np.arange(categories), categories)
        grid_second = np.tile(np.arange(categories), categories)
        rho_one = float(stationary[grid_first == tau].sum())
        rho_two = float(stationary[grid_second == tau].sum())
        active_probability = 0.5 * (rho_one + rho_two)
        updated_q = p * active_probability
        if abs(updated_q - q) <= q_tolerance:
            q = updated_q
            break
        q = (1.0 - damping) * q + damping * updated_q
    else:
        raise RuntimeError("pair-closure fixed point did not converge")

    # Recompute exactly at the reported q so the archived residual is certified.
    operators = _blend_pair_operators(
        externally_busy, externally_silent, (1.0 - q) ** (n - 2)
    )
    stationary, iterations, stationarity_residual = _direct_stationary(operators.transition)
    total_stationary_iterations += iterations
    categories = tau + 1
    grid_first = np.repeat(np.arange(categories), categories)
    grid_second = np.tile(np.arange(categories), categories)
    rho_one = float(stationary[grid_first == tau].sum())
    rho_two = float(stationary[grid_second == tau].sum())
    active_probability = 0.5 * (rho_one + rho_two)
    joint_active = float(stationary[(grid_first == tau) & (grid_second == tau)].sum())
    fixed_point_residual = abs(q - p * active_probability)

    first_moment = _affine_stationary_moment(
        stationary, operators.moment_one, operators.constant_one
    )
    assert operators.moment_two is not None and operators.constant_two is not None
    second_moment = _affine_stationary_moment(
        stationary, operators.moment_two, operators.constant_two
    )
    silent_age_one = float(
        np.dot(stationary[grid_first < tau], grid_first[grid_first < tau])
    )
    silent_age_two = float(
        np.dot(stationary[grid_second < tau], grid_second[grid_second < tau])
    )
    mean_pre_aoii = 0.5 * (
        silent_age_one + float(first_moment.sum()) + silent_age_two + float(second_moment.sum())
    )

    external_silence = (1.0 - q) ** (n - 2)
    tagged_success_rate = p * external_silence * (active_probability - p * joint_active)
    variance = active_probability * (1.0 - active_probability)
    active_correlation = 0.0 if variance == 0.0 else (joint_active - active_probability**2) / variance
    return PairClosureResult(
        q=q,
        active_probability=active_probability,
        joint_active_probability=joint_active,
        active_correlation=active_correlation,
        tagged_success_rate=tagged_success_rate,
        throughput=n * tagged_success_rate,
        mean_pre_aoii=mean_pre_aoii,
        fixed_point_residual=fixed_point_residual,
        stationarity_residual_l1=stationarity_residual,
        outer_iterations=outer,
        stationary_iterations=total_stationary_iterations,
    )


def _compositions(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first, *rest)


@lru_cache(maxsize=None)
def _binomial_splits(count: int, probability_second: float) -> tuple[tuple[int, float], ...]:
    return tuple(
        (
            second,
            comb(count, second)
            * probability_second**second
            * (1.0 - probability_second) ** (count - second),
        )
        for second in range(count + 1)
    )


def _distribute_groups(
    categories: int,
    groups: Iterable[tuple[int, int, int, float, bool, bool]],
) -> Iterator[tuple[tuple[int, ...], float, int, int]]:
    """Distribute binary groups and retain persistence/entry counts."""

    branches: list[tuple[list[int], float, int, int]] = [([0] * categories, 1.0, 0, 0)]
    for count, first_destination, second_destination, probability_second, persistent, entrant in groups:
        if count == 0:
            continue
        updated: list[tuple[list[int], float, int, int]] = []
        for second_count, split_probability in _binomial_splits(count, probability_second):
            first_count = count - second_count
            if split_probability == 0.0:
                continue
            for counts, probability, persistence, entries in branches:
                next_counts = counts.copy()
                next_counts[first_destination] += first_count
                next_counts[second_destination] += second_count
                updated.append(
                    (
                        next_counts,
                        probability * split_probability,
                        persistence + (second_count if persistent else 0),
                        entries + (second_count if entrant else 0),
                    )
                )
        branches = updated
    for counts, probability, persistence, entries in branches:
        yield tuple(counts), probability, persistence, entries


def _occupancy_operators(n: int, a: float, tau: int, p: float) -> tuple[_EventOperators, list[tuple[int, ...]]]:
    categories = tau + 1
    active = tau
    states = list(_compositions(n, categories))
    index = {state: position for position, state in enumerate(states)}
    sources: list[int] = []
    targets: list[int] = []
    probabilities: list[float] = []
    coefficients: list[float] = []
    constants: list[float] = []

    for source_index, state in enumerate(states):
        active_count = state[active]
        success_probability = (
            active_count * p * (1.0 - p) ** (active_count - 1) if active_count > 0 else 0.0
        )
        access_cases = [(False, 1.0 - success_probability)]
        if success_probability > 0.0:
            access_cases.append((True, success_probability))
        for success, access_probability in access_cases:
            if access_probability == 0.0:
                continue
            groups: list[tuple[int, int, int, float, bool, bool]] = []
            # Correct devices: no flip -> 0; flip -> 1 (or A when tau=1).
            destination = 1 if tau > 1 else active
            groups.append((state[0], 0, destination, a, False, destination == active))
            # Silent mismatches: flip -> 0; no flip -> next age.
            for category in range(1, active):
                destination = category + 1
                groups.append(
                    (state[category], 0, destination, 1.0 - a, False, destination == active)
                )
            failed_active = active_count - (1 if success else 0)
            # Failed active devices: flip -> 0; no flip -> persistent A.
            groups.append((failed_active, 0, active, 1.0 - a, True, False))
            if success:
                # Successful active device: no flip -> 0; flip -> age 1.
                destination = 1 if tau > 1 else active
                groups.append((1, 0, destination, a, False, destination == active))

            for target_state, source_probability, persisting, entries in _distribute_groups(
                categories, groups
            ):
                probability = access_probability * source_probability
                target_index = index[target_state]
                coefficient = 0.0 if active_count == 0 else persisting / active_count
                constant = float(persisting + tau * entries)
                sources.append(source_index)
                targets.append(target_index)
                probabilities.append(probability)
                coefficients.append(coefficient)
                constants.append(constant)

    size = len(states)
    shape = (size, size)
    probability_array = np.asarray(probabilities)
    transition = coo_matrix((probability_array, (sources, targets)), shape=shape).tocsr()
    moment = coo_matrix(
        (probability_array * np.asarray(coefficients), (targets, sources)), shape=shape
    ).tocsr()
    constant = coo_matrix(
        (probability_array * np.asarray(constants), (sources, targets)), shape=shape
    ).tocsr()
    row_error = np.max(np.abs(np.asarray(transition.sum(axis=1)).ravel() - 1.0))
    if row_error > 3e-12:
        raise RuntimeError(f"occupancy transition rows are not stochastic: {row_error}")
    return (
        _EventOperators(
            transition=transition,
            moment_one=moment,
            moment_two=None,
            constant_one=constant,
            constant_two=None,
        ),
        states,
    )


def exact_occupancy_reference(
    n: int,
    a: float,
    tau: int,
    p: float,
    *,
    max_states: int = 100_000,
    stationary_tolerance: float = 2e-13,
) -> OccupancyReferenceResult:
    """Solve the exact exchangeable finite-network chain and AoII first moment."""

    _validate(n, a, tau, p)
    state_count = comb(n + tau, tau)
    if state_count > max_states:
        raise ValueError(
            f"occupancy chain has {state_count} states, exceeding max_states={max_states}"
        )
    operators, states = _occupancy_operators(n, a, tau, p)
    stationary, iterations, residual = _direct_stationary(operators.transition)
    active_counts = np.asarray([state[tau] for state in states], dtype=np.float64)
    active_probability = float(np.dot(stationary, active_counts) / n)
    q = p * active_probability
    success_by_state = np.where(
        active_counts > 0,
        active_counts * p * np.power(1.0 - p, np.maximum(active_counts - 1.0, 0.0)),
        0.0,
    )
    throughput = float(np.dot(stationary, success_by_state))
    active_moment = _affine_stationary_moment(
        stationary, operators.moment_one, operators.constant_one
    )
    silent_rewards = np.asarray(
        [sum(category * state[category] for category in range(1, tau)) for state in states],
        dtype=np.float64,
    )
    mean_pre_aoii = float((np.dot(stationary, silent_rewards) + active_moment.sum()) / n)
    return OccupancyReferenceResult(
        state_count=state_count,
        q=q,
        active_probability=active_probability,
        throughput=throughput,
        mean_pre_aoii=mean_pre_aoii,
        stationarity_residual_l1=residual,
        normalization_residual=abs(float(stationary.sum()) - 1.0),
        stationary_iterations=iterations,
    )


def active_count_stationary_distribution(
    n: int,
    a: float,
    tau: int,
    p: float,
    entry_probability: float,
) -> FloatArray:
    """Return the normalized active-count law for an archived closure result."""

    _validate(n, a, tau, p)
    if not 0.0 <= entry_probability <= 1.0:
        raise ValueError("entry_probability must lie in [0,1]")
    operators = _active_count_operators(n, a, tau, p, entry_probability)
    stationary, _, _ = _direct_stationary(operators.transition)
    stationary.setflags(write=False)
    return stationary
