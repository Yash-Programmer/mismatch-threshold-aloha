"""Finite tail-aggregated representation of the single-device AoII chain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .analytics import single_device_stationary


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TailAggregatedValidation:
    max_age: int
    stationary: FloatArray
    analytical_aggregate: FloatArray
    balance_residual_l1: float
    normalization_residual: float
    mean_pre_aoii: float
    analytical_mean_pre_aoii: float
    raw_tail_mass: float


def tail_aggregated_transition_matrix(
    a: float,
    tau: int,
    success_probability: float,
    max_age: int,
) -> FloatArray:
    """Return a stochastic matrix on ``0,...,max_age-1,[max_age,infinity)``.

    The last state is an exact aggregate, not an absorbing truncation.  It is
    lumpable because every age at or above ``tau`` has the same reset and
    persistence probabilities.
    """

    single_device_stationary(a, tau, success_probability)  # central validation
    if max_age < tau:
        raise ValueError("max_age must be at least tau")
    size = max_age + 1
    matrix = np.zeros((size, size), dtype=np.float64)
    x = 1.0 - a
    s = success_probability

    matrix[0, 0] = x
    matrix[0, 1 if max_age >= 1 else max_age] = a
    for age in range(1, tau):
        matrix[age, 0] = a
        matrix[age, min(age + 1, max_age)] = x
    reset_zero = s * x + (1.0 - s) * a
    reset_one = s * a
    persist = (1.0 - s) * x
    for age in range(tau, max_age):
        matrix[age, 0] = reset_zero
        matrix[age, 1 if max_age >= 1 else max_age] = reset_one
        matrix[age, age + 1] = persist
    matrix[max_age, 0] = reset_zero
    matrix[max_age, 1 if max_age >= 1 else max_age] += reset_one
    matrix[max_age, max_age] += persist
    return matrix


def stationary_row_distribution(matrix: FloatArray) -> FloatArray:
    """Solve ``pi P=pi`` with a normalization row."""

    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    size = matrix.shape[0]
    system = matrix.T - np.eye(size)
    system[-1, :] = 1.0
    rhs = np.zeros(size)
    rhs[-1] = 1.0
    stationary = np.linalg.solve(system, rhs)
    stationary[np.abs(stationary) < 1e-15] = 0.0
    return stationary


def validate_tail_aggregation(
    a: float,
    tau: int,
    success_probability: float,
    max_age: int,
) -> TailAggregatedValidation:
    matrix = tail_aggregated_transition_matrix(a, tau, success_probability, max_age)
    stationary = stationary_row_distribution(matrix)
    metrics = single_device_stationary(a, tau, success_probability)
    x = 1.0 - a
    beta = metrics.beta

    analytical = np.zeros(max_age + 1, dtype=np.float64)
    analytical[0] = metrics.u0
    for age in range(1, max_age):
        if age <= tau:
            analytical[age] = metrics.u1 * x ** (age - 1)
        else:
            analytical[age] = metrics.u1 * x ** (tau - 1) * beta ** (age - tau)
    analytical[max_age] = (
        metrics.u1
        * x ** (tau - 1)
        * beta ** (max_age - tau)
        / (1.0 - beta)
    )

    # Conditional on the aggregate tail, age-max_age is geometric with ratio beta.
    tail_conditional_mean = max_age + beta / (1.0 - beta)
    mean = float(np.dot(stationary[:max_age], np.arange(max_age)) + stationary[max_age] * tail_conditional_mean)
    raw_tail_mass = float(analytical[max_age] * beta)
    return TailAggregatedValidation(
        max_age=max_age,
        stationary=stationary,
        analytical_aggregate=analytical,
        balance_residual_l1=float(np.linalg.norm(stationary @ matrix - stationary, ord=1)),
        normalization_residual=abs(float(stationary.sum()) - 1.0),
        mean_pre_aoii=mean,
        analytical_mean_pre_aoii=metrics.mean_pre_aoii,
        raw_tail_mass=raw_tail_mass,
    )

