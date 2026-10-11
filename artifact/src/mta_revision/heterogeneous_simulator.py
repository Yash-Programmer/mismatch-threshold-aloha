"""Vectorized estimator-aware simulator for heterogeneous binary classes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from .estimators import map_stabilization_horizon
from .heterogeneous import SourceClass


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class HeterogeneousSimulationResult:
    class_names: tuple[str, ...]
    mean_pre_aoii: FloatArray
    mean_weighted_pre_aoii: FloatArray
    active_probability: FloatArray
    attempt_probability: FloatArray
    tagged_success_rate: FloatArray
    estimate_error_probability: FloatArray
    false_alarm_probability: FloatArray
    missed_state_probability: FloatArray
    network_throughput: FloatArray
    attempts_per_success: FloatArray
    successes_by_class: IntArray


@njit(cache=True, parallel=True)
def _simulate_kernel(
    a01: FloatArray,
    a10: FloatArray,
    stationary_one: FloatArray,
    thresholds: IntArray,
    access: FloatArray,
    map_horizon: IntArray,
    map_majority: IntArray,
    class_index: IntArray,
    weight_zero: FloatArray,
    weight_one: FloatArray,
    class_count: int,
    slots: int,
    burn: int,
    replicas: int,
    seed: int,
):
    population = a01.size
    pre_sum = np.zeros((replicas, class_count), dtype=np.float64)
    weighted_sum = np.zeros((replicas, class_count), dtype=np.float64)
    active_sum = np.zeros((replicas, class_count), dtype=np.int64)
    attempt_sum = np.zeros((replicas, class_count), dtype=np.int64)
    success_sum = np.zeros((replicas, class_count), dtype=np.int64)
    error_sum = np.zeros((replicas, class_count), dtype=np.int64)
    false_alarm_sum = np.zeros((replicas, class_count), dtype=np.int64)
    missed_state_sum = np.zeros((replicas, class_count), dtype=np.int64)

    for replica in prange(replicas):
        # A replica-specific seed makes trajectories reproducible independently
        # of the number of worker threads used by Numba.
        np.random.seed(seed + 104_729 * (replica + 1))
        source = np.empty(population, dtype=np.int8)
        last_delivered = np.empty(population, dtype=np.int8)
        elapsed = np.zeros(population, dtype=np.int32)
        post_age = np.zeros(population, dtype=np.int32)
        for node in range(population):
            source[node] = 1 if np.random.random() < stationary_one[node] else 0
            last_delivered[node] = source[node]

        for slot in range(slots):
            attempt_count = 0
            success_node = -1
            measured = slot >= burn
            for node in range(population):
                flip_probability = a01[node] if source[node] == 0 else a10[node]
                if np.random.random() < flip_probability:
                    source[node] = 1 - source[node]
                elapsed[node] += 1

                estimate = last_delivered[node]
                horizon = map_horizon[node]
                if (
                    horizon > 0
                    and last_delivered[node] != map_majority[node]
                    and elapsed[node] >= horizon
                ):
                    estimate = map_majority[node]

                mismatch = source[node] != estimate
                pre_age = post_age[node] + 1 if mismatch else 0
                active = pre_age >= thresholds[node]
                # Draw for every node, not only active nodes.  This keeps the
                # source and access random streams aligned across paired
                # estimator/policy runs that use the same seed.
                access_uniform = np.random.random()
                attempted = active and access_uniform < access[node]
                if attempted:
                    attempt_count += 1
                    success_node = node

                if measured:
                    group = class_index[node]
                    pre_sum[replica, group] += pre_age
                    weighted_sum[replica, group] += pre_age * (
                        weight_zero[node] if source[node] == 0 else weight_one[node]
                    )
                    if active:
                        active_sum[replica, group] += 1
                    if attempted:
                        attempt_sum[replica, group] += 1
                    if mismatch:
                        error_sum[replica, group] += 1
                    if source[node] == 0 and estimate == 1:
                        false_alarm_sum[replica, group] += 1
                    if source[node] == 1 and estimate == 0:
                        missed_state_sum[replica, group] += 1
                post_age[node] = pre_age

            if attempt_count == 1:
                last_delivered[success_node] = source[success_node]
                elapsed[success_node] = 0
                post_age[success_node] = 0
                if measured:
                    success_sum[replica, class_index[success_node]] += 1

    return (
        pre_sum,
        weighted_sum,
        active_sum,
        attempt_sum,
        success_sum,
        error_sum,
        false_alarm_sum,
        missed_state_sum,
    )


def simulate_heterogeneous_batch(
    classes: tuple[SourceClass, ...] | list[SourceClass],
    *,
    slots: int = 100_000,
    burn: int = 10_000,
    replicas: int = 8,
    seed: int = 0,
) -> HeterogeneousSimulationResult:
    """Simulate mixed classes under perfect instantaneous own-success ACKs.

    Each replica is an independent network.  Class metrics are returned per
    replica so experiment scripts can archive one row per trajectory.
    """

    models = tuple(classes)
    if not models:
        raise ValueError("at least one source class is required")
    if len({model.name for model in models}) != len(models):
        raise ValueError("class names must be unique")
    if slots < 1 or not 0 <= burn < slots:
        raise ValueError("require 0 <= burn < slots")
    if replicas < 1:
        raise ValueError("replicas must be positive")

    population = sum(model.count for model in models)
    class_count = len(models)
    thresholds = np.concatenate(
        [np.full(model.count, model.tau, dtype=np.int32) for model in models]
    ).astype(np.int64)
    access = np.concatenate(
        [np.full(model.count, model.p, dtype=np.float64) for model in models]
    )
    a01 = np.concatenate(
        [np.full(model.count, model.a01, dtype=np.float64) for model in models]
    )
    a10 = np.concatenate(
        [np.full(model.count, model.a10, dtype=np.float64) for model in models]
    )
    stationary_one = np.concatenate(
        [
            np.full(model.count, model.source.stationary_one, dtype=np.float64)
            for model in models
        ]
    )
    map_horizon = np.concatenate(
        [
            np.full(
                model.count,
                0
                if model.estimator == "decode_hold" or model.source.is_symmetric
                else int(map_stabilization_horizon(model.source)),
                dtype=np.int64,
            )
            for model in models
        ]
    )
    map_majority = np.concatenate(
        [
            np.full(
                model.count,
                1 if model.source.stationary_one > 0.5 else 0,
                dtype=np.int64,
            )
            for model in models
        ]
    )
    class_indices = np.concatenate(
        [np.full(model.count, index, dtype=np.int64) for index, model in enumerate(models)]
    )
    weight_zero = np.concatenate(
        [np.full(model.count, model.weight_zero, dtype=np.float64) for model in models]
    )
    weight_one = np.concatenate(
        [np.full(model.count, model.weight_one, dtype=np.float64) for model in models]
    )
    (
        pre_sum,
        weighted_sum,
        active_sum,
        attempt_sum,
        success_sum,
        error_sum,
        false_alarm_sum,
        missed_state_sum,
    ) = _simulate_kernel(
        a01,
        a10,
        stationary_one,
        thresholds,
        access,
        map_horizon,
        map_majority,
        class_indices,
        weight_zero,
        weight_one,
        class_count,
        slots,
        burn,
        replicas,
        seed,
    )

    observed = slots - burn
    class_sizes = np.asarray([model.count for model in models], dtype=np.float64)
    denominators = observed * class_sizes[None, :]
    network_success = success_sum.sum(axis=1)
    network_attempts = attempt_sum.sum(axis=1)
    attempts_per_success = np.divide(
        network_attempts,
        network_success,
        out=np.full(replicas, np.inf, dtype=np.float64),
        where=network_success > 0,
    )
    return HeterogeneousSimulationResult(
        class_names=tuple(model.name for model in models),
        mean_pre_aoii=pre_sum / denominators,
        mean_weighted_pre_aoii=weighted_sum / denominators,
        active_probability=active_sum / denominators,
        attempt_probability=attempt_sum / denominators,
        tagged_success_rate=success_sum / denominators,
        estimate_error_probability=error_sum / denominators,
        false_alarm_probability=false_alarm_sum / denominators,
        missed_state_probability=missed_state_sum / denominators,
        network_throughput=network_success / observed,
        attempts_per_success=attempts_per_success,
        successes_by_class=success_sum,
    )
