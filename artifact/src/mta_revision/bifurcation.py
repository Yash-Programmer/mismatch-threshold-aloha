"""Exact first-order mean-field equilibrium and saddle-node analysis.

For the timing convention ``PRE_COST_POST_RESET_V1``, let

``r=(1-a)^(tau-1)`` and ``B=2(1-a)-r``.

The per-device attempt probability obeys

``q = T(q) = p*a*r / (2*a + B*p*(1-q)^(n-1))``.

This module enumerates *all* roots without relying on a single fixed-point
iteration.  It uses the exact critical points of the scalar residual, so a
double root at a fold is retained even though it does not change sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

from .analytics import single_device_stationary


Stability = Literal["stable", "unstable", "neutral"]


@dataclass(frozen=True)
class MeanFieldParameters:
    n: int
    a: float
    tau: int
    p: float

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be positive")
        if not 0.0 < self.a < 1.0:
            raise ValueError("a must lie strictly between zero and one")
        if self.tau < 1:
            raise ValueError("tau must be at least one")
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must lie in [0,1]")

    @property
    def r(self) -> float:
        return (1.0 - self.a) ** (self.tau - 1)

    @property
    def b(self) -> float:
        return 2.0 * (1.0 - self.a) - self.r


@dataclass(frozen=True)
class MeanFieldEquilibrium:
    q: float
    offered_load: float
    success_probability_given_active: float
    active_probability: float
    throughput: float
    mean_pre_aoii: float
    map_slope: float
    stability: Stability
    residual: float


@dataclass(frozen=True)
class FoldPoint:
    q: float
    p: float | None
    offered_load: float
    map_slope: float
    admissible: bool
    residual: float | None


def fixed_point_map(q: float, parameters: MeanFieldParameters) -> float:
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0,1]")
    denominator = 2.0 * parameters.a + parameters.b * parameters.p * (1.0 - q) ** (parameters.n - 1)
    return parameters.p * parameters.a * parameters.r / denominator


def fixed_point_residual(q: float, parameters: MeanFieldParameters) -> float:
    return fixed_point_map(q, parameters) - q


def polynomial_residual(q: float, parameters: MeanFieldParameters) -> float:
    """A denominator-cleared residual with the same roots when ``B>=0``."""

    return (
        parameters.p * parameters.a * parameters.r
        - 2.0 * parameters.a * q
        - parameters.b * parameters.p * q * (1.0 - q) ** (parameters.n - 1)
    )


def fixed_point_slope(q: float, parameters: MeanFieldParameters) -> float:
    if parameters.n == 1 or parameters.p == 0.0:
        return 0.0
    denominator = 2.0 * parameters.a + parameters.b * parameters.p * (1.0 - q) ** (parameters.n - 1)
    numerator = (
        parameters.p**2
        * parameters.a
        * parameters.r
        * parameters.b
        * (parameters.n - 1)
        * (1.0 - q) ** (parameters.n - 2)
    )
    return numerator / denominator**2


def equilibrium_slope_parameterization(q: float, n: int, a: float, tau: int) -> float:
    """Slope at an equilibrium, expressed without ``p``."""

    if n == 1:
        return 0.0
    r = (1.0 - a) ** (tau - 1)
    b = 2.0 * (1.0 - a) - r
    return b * (n - 1) * q**2 * (1.0 - q) ** (n - 2) / (a * r)


def access_parameterization(q: float, n: int, a: float, tau: int) -> float:
    """Return the access probability ``p(q)`` on the equilibrium set."""

    if n < 1 or not 0.0 < a < 1.0 or tau < 1 or not 0.0 <= q <= 1.0:
        raise ValueError("invalid equilibrium parameterization arguments")
    r = (1.0 - a) ** (tau - 1)
    b = 2.0 * (1.0 - a) - r
    denominator = a * r - b * q * (1.0 - q) ** (n - 1)
    if denominator <= 0.0:
        raise ValueError("q is outside the positive-access part of the equilibrium set")
    return 2.0 * a * q / denominator


def _bisect(
    function: Callable[[float], float],
    left: float,
    right: float,
    *,
    absolute_tolerance: float = 2e-15,
    max_iterations: int = 200,
) -> float:
    f_left = function(left)
    f_right = function(right)
    if f_left == 0.0:
        return left
    if f_right == 0.0:
        return right
    if f_left * f_right > 0.0:
        raise ValueError("bisection interval does not bracket a root")
    for _ in range(max_iterations):
        middle = 0.5 * (left + right)
        f_middle = function(middle)
        if f_middle == 0.0 or right - left <= absolute_tolerance * max(1.0, abs(middle)):
            return middle
        if f_left * f_middle < 0.0:
            right = middle
            f_right = f_middle
        else:
            left = middle
            f_left = f_middle
    return 0.5 * (left + right)


def _fixed_p_critical_points(parameters: MeanFieldParameters) -> list[float]:
    """Interior critical points of the denominator-cleared residual."""

    n, a, p, b = parameters.n, parameters.a, parameters.p, parameters.b
    if n <= 2 or b <= 0.0 or p == 0.0:
        return []

    def bump(q: float) -> float:
        return b * p * (n * q - 1.0) * (1.0 - q) ** (n - 2) - 2.0 * a

    peak_q = 2.0 / n
    peak = bump(peak_q)
    scale = max(1.0, 2.0 * a, abs(b * p))
    tolerance = 5e-14 * scale
    if peak < -tolerance:
        return []
    if abs(peak) <= tolerance:
        return [peak_q]
    left = _bisect(bump, 1.0 / n, peak_q)
    right = _bisect(bump, peak_q, 1.0)
    return [left, right]


def _deduplicate(values: list[float], tolerance: float = 2e-11) -> list[float]:
    result: list[float] = []
    for value in sorted(values):
        if not result or abs(value - result[-1]) > tolerance:
            result.append(value)
        else:
            result[-1] = 0.5 * (result[-1] + value)
    return result


def enumerate_equilibria(parameters: MeanFieldParameters) -> list[MeanFieldEquilibrium]:
    """Enumerate every equilibrium in ``[0,1]``, including double roots."""

    if parameters.p == 0.0:
        candidates = [0.0]
    elif parameters.n == 1:
        candidates = [fixed_point_map(0.0, parameters)]
    elif parameters.b <= 0.0:
        candidates = [_bisect(lambda q: fixed_point_residual(q, parameters), 0.0, 1.0)]
    else:
        critical = _fixed_p_critical_points(parameters)
        boundaries = [0.0, *critical, 1.0]
        scale = max(1.0, parameters.a, parameters.p)
        zero_tolerance = 2e-12 * scale
        candidates = []
        for point in critical:
            if abs(polynomial_residual(point, parameters)) <= zero_tolerance:
                candidates.append(point)
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            f_left = polynomial_residual(left, parameters)
            f_right = polynomial_residual(right, parameters)
            if abs(f_left) <= zero_tolerance:
                candidates.append(left)
            if f_left * f_right < 0.0:
                candidates.append(_bisect(lambda q: polynomial_residual(q, parameters), left, right))
            if abs(f_right) <= zero_tolerance:
                candidates.append(right)
        candidates = _deduplicate(candidates)

    equilibria: list[MeanFieldEquilibrium] = []
    for q in candidates:
        slope = fixed_point_slope(q, parameters)
        if abs(abs(slope) - 1.0) <= 2e-9:
            stability: Stability = "neutral"
        elif abs(slope) < 1.0:
            stability = "stable"
        else:
            stability = "unstable"
        success_probability = parameters.p * (1.0 - q) ** (parameters.n - 1)
        metrics = single_device_stationary(parameters.a, parameters.tau, success_probability)
        equilibria.append(
            MeanFieldEquilibrium(
                q=q,
                offered_load=parameters.n * q,
                success_probability_given_active=success_probability,
                active_probability=metrics.active_probability,
                throughput=parameters.n * q * (1.0 - q) ** (parameters.n - 1),
                mean_pre_aoii=metrics.mean_pre_aoii,
                map_slope=slope,
                stability=stability,
                residual=abs(fixed_point_residual(q, parameters)),
            )
        )
    return equilibria


def fold_points(n: int, a: float, tau: int) -> list[FoldPoint]:
    """Return the algebraic folds and flag those with physical ``0<p<=1``."""

    probe = MeanFieldParameters(n=n, a=a, tau=tau, p=0.0)
    if n <= 2 or probe.b <= 0.0:
        return []
    target = a * probe.r / (probe.b * (n - 1))

    def shape(q: float) -> float:
        return q**2 * (1.0 - q) ** (n - 2)

    peak_q = 2.0 / n
    peak = shape(peak_q)
    tolerance = 2e-14 * max(1.0, peak, target)
    if target > peak + tolerance:
        return []
    if abs(target - peak) <= tolerance:
        roots = [peak_q]
    else:
        roots = [
            _bisect(lambda q: shape(q) - target, 0.0, peak_q),
            _bisect(lambda q: shape(q) - target, peak_q, 1.0),
        ]

    folds: list[FoldPoint] = []
    for q in roots:
        denominator = a * probe.r - probe.b * q * (1.0 - q) ** (n - 1)
        p_value = None if denominator <= 0.0 else 2.0 * a * q / denominator
        admissible = p_value is not None and 0.0 < p_value <= 1.0
        residual = None
        if p_value is not None:
            params = MeanFieldParameters(n=n, a=a, tau=tau, p=p_value) if p_value <= 1.0 else None
            residual = None if params is None else abs(fixed_point_residual(q, params))
        folds.append(
            FoldPoint(
                q=q,
                p=p_value,
                offered_load=n * q,
                map_slope=equilibrium_slope_parameterization(q, n, a, tau),
                admissible=admissible,
                residual=residual,
            )
        )
    return folds

