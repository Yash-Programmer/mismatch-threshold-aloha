"""Timing-consistent single-device stationary quantities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StationaryMetrics:
    u0: float
    u1: float
    beta: float
    tail_factor: float
    active_probability: float
    mean_pre_aoii: float


def _validate(a: float, tau: int, success_probability: float) -> None:
    if not 0.0 < a < 1.0:
        raise ValueError("a must lie strictly between zero and one")
    if tau < 1:
        raise ValueError("tau must be at least one")
    if not 0.0 <= success_probability <= 1.0:
        raise ValueError("success_probability must lie in [0,1]")


def _finite_weighted_geometric_sum(x: float, count: int) -> float:
    """Return sum_{k=1}^{count} k*x^(k-1)."""

    if count <= 0:
        return 0.0
    return (1.0 - (count + 1) * x**count + count * x ** (count + 1)) / (1.0 - x) ** 2


def single_device_stationary(
    a: float,
    tau: int,
    success_probability: float,
) -> StationaryMetrics:
    """Stationary metrics for the symmetric pre-access AoII chain.

    ``success_probability`` is ``s``: the probability that an active device is
    successfully delivered in a slot.  For one collision-free device it equals
    the access probability ``p``.
    """

    _validate(a, tau, success_probability)
    s = success_probability
    x = 1.0 - a
    beta = (1.0 - s) * x
    r = x ** (tau - 1)
    tail_factor = r / (1.0 - beta)
    denominator = 2.0 - s * tail_factor
    u1 = a / denominator
    u0 = (1.0 - s * a * tail_factor) / denominator
    active_probability = u1 * tail_factor

    silent_reward = u1 * _finite_weighted_geometric_sum(x, tau - 1)
    active_reward = u1 * r * (
        tau / (1.0 - beta) + beta / (1.0 - beta) ** 2
    )
    return StationaryMetrics(
        u0=u0,
        u1=u1,
        beta=beta,
        tail_factor=tail_factor,
        active_probability=active_probability,
        mean_pre_aoii=silent_reward + active_reward,
    )


def simplified_active_probability(a: float, tau: int, success_probability: float) -> float:
    """Equivalent compact expression used by the bifurcation analysis."""

    _validate(a, tau, success_probability)
    r = (1.0 - a) ** (tau - 1)
    b = 2.0 * (1.0 - a) - r
    return a * r / (2.0 * a + b * success_probability)

