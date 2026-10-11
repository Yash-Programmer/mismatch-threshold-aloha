"""Vectorized symmetric-network simulator for replicated validation runs.

This production runner implements the same ``PRE_COST_POST_RESET_V1`` order as
the pure reference kernel, but evolves independent replicas in one array to
make Phase 2 validation practical.  It is intentionally limited to symmetric
binary sources; asymmetric and feedback experiments remain Phase 3/4 work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class BatchSimulationResult:
    mean_pre_aoii: FloatArray
    mean_post_aoii: FloatArray
    active_probability: FloatArray
    attempt_probability: FloatArray
    throughput: FloatArray
    attempts_per_success: FloatArray
    active_count_histogram: IntArray
    block_attempt_probability: FloatArray
    block_active_count: FloatArray


def simulate_symmetric_batch(
    n: int,
    a: float,
    tau: int,
    p: float,
    *,
    slots: int = 100_000,
    burn: int = 10_000,
    replicas: int = 8,
    seed: int = 0,
    initial_condition: str = "all_correct",
    block_size: int = 0,
) -> BatchSimulationResult:
    if n < 1 or replicas < 1:
        raise ValueError("n and replicas must be positive")
    if not 0.0 < a < 1.0:
        raise ValueError("a must lie strictly between zero and one")
    if tau < 1 or not 0.0 <= p <= 1.0:
        raise ValueError("invalid MTA policy")
    if slots < 1 or not 0 <= burn < slots:
        raise ValueError("require 0 <= burn < slots")
    if block_size < 0:
        raise ValueError("block_size cannot be negative")
    if initial_condition not in {"all_correct", "all_active"}:
        raise ValueError("initial_condition must be all_correct or all_active")

    rng = np.random.default_rng(seed)
    source = rng.integers(0, 2, size=(replicas, n), dtype=np.int8)
    if initial_condition == "all_correct":
        estimate = source.copy()
        post_age = np.zeros((replicas, n), dtype=np.int32)
    else:
        estimate = (1 - source).astype(np.int8)
        post_age = np.full((replicas, n), tau, dtype=np.int32)

    pre_sum = np.zeros(replicas, dtype=np.float64)
    post_sum = np.zeros(replicas, dtype=np.float64)
    active_sum = np.zeros(replicas, dtype=np.int64)
    attempt_sum = np.zeros(replicas, dtype=np.int64)
    success_sum = np.zeros(replicas, dtype=np.int64)
    histogram = np.zeros(n + 1, dtype=np.int64)

    observed_slots = slots - burn
    complete_blocks = observed_slots // block_size if block_size > 0 else 0
    block_attempts = np.zeros((replicas, complete_blocks), dtype=np.float64)
    block_active = np.zeros((replicas, complete_blocks), dtype=np.float64)
    current_block_attempts = np.zeros(replicas, dtype=np.float64)
    current_block_active = np.zeros(replicas, dtype=np.float64)

    for slot in range(slots):
        source ^= (rng.random((replicas, n)) < a).astype(np.int8)
        pre_age = np.where(source != estimate, post_age + 1, 0).astype(np.int32)
        active = pre_age >= tau
        attempts = active & (rng.random((replicas, n)) < p)
        attempt_counts = attempts.sum(axis=1)
        active_counts = active.sum(axis=1)
        successful_rows = np.flatnonzero(attempt_counts == 1)

        measured = slot >= burn
        if measured:
            pre_sum += pre_age.sum(axis=1)
            active_sum += active_counts
            attempt_sum += attempt_counts
            success_sum += attempt_counts == 1
            histogram += np.bincount(active_counts, minlength=n + 1)
            if complete_blocks:
                observed_index = slot - burn
                block_index = observed_index // block_size
                if block_index < complete_blocks:
                    current_block_attempts += attempt_counts
                    current_block_active += active_counts

        post_age = pre_age
        if successful_rows.size:
            successful_columns = np.argmax(attempts[successful_rows], axis=1)
            estimate[successful_rows, successful_columns] = source[
                successful_rows, successful_columns
            ]
            post_age[successful_rows, successful_columns] = 0

        if measured:
            post_sum += post_age.sum(axis=1)
            if complete_blocks:
                observed_index = slot - burn
                if (observed_index + 1) % block_size == 0:
                    block_index = observed_index // block_size
                    block_attempts[:, block_index] = current_block_attempts / (block_size * n)
                    block_active[:, block_index] = current_block_active / block_size
                    current_block_attempts.fill(0.0)
                    current_block_active.fill(0.0)

    denominator = observed_slots * n
    attempts_per_success = np.divide(
        attempt_sum,
        success_sum,
        out=np.full(replicas, np.inf, dtype=np.float64),
        where=success_sum > 0,
    )
    return BatchSimulationResult(
        mean_pre_aoii=pre_sum / denominator,
        mean_post_aoii=post_sum / denominator,
        active_probability=active_sum / denominator,
        attempt_probability=attempt_sum / denominator,
        throughput=success_sum / observed_slots,
        attempts_per_success=attempts_per_success,
        active_count_histogram=histogram,
        block_attempt_probability=block_attempts,
        block_active_count=block_active,
    )

