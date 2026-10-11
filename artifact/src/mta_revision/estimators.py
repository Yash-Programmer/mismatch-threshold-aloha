"""Binary Markov predictors with explicit information sets.

Phase 3 distinguishes decode-and-hold from open-loop MAP.  The latter uses
only the last delivered state and the elapsed number of source transitions;
it does not infer from idle or collision outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class BinaryMarkovSource:
    a01: float
    a10: float

    def __post_init__(self) -> None:
        if not 0.0 < self.a01 < 1.0 or not 0.0 < self.a10 < 1.0:
            raise ValueError("a01 and a10 must lie strictly between zero and one")
        if self.a01 + self.a10 >= 1.0:
            raise ValueError(
                "Phase 3 OL-MAP supports persistent sources with a01+a10<1"
            )

    @property
    def stationary_one(self) -> float:
        return self.a01 / (self.a01 + self.a10)

    @property
    def stationary_zero(self) -> float:
        return self.a10 / (self.a01 + self.a10)

    @property
    def eigenvalue(self) -> float:
        return 1.0 - self.a01 - self.a10

    @property
    def is_symmetric(self) -> bool:
        return isclose(self.a01, self.a10, rel_tol=0.0, abs_tol=1e-15)


def probability_one(
    source: BinaryMarkovSource,
    last_delivered: int,
    elapsed: int,
) -> float:
    """Return Pr[X_d=1 | X_0=last_delivered]."""

    if last_delivered not in (0, 1):
        raise ValueError("last_delivered must be zero or one")
    if elapsed < 0:
        raise ValueError("elapsed cannot be negative")
    decay = source.eigenvalue**elapsed
    if last_delivered == 0:
        return source.stationary_one * (1.0 - decay)
    return source.stationary_one + source.stationary_zero * decay


def open_loop_map_estimate(
    source: BinaryMarkovSource,
    last_delivered: int,
    elapsed: int,
    *,
    tie_tolerance: float = 1e-14,
) -> int:
    """Return the open-loop MAP estimate.

    Exact posterior ties retain the last delivered value.  This convention is
    relevant for the stationary limit of a symmetric source, although every
    finite elapsed time with a<1/2 is strictly on the held-state side.
    """

    posterior_one = probability_one(source, last_delivered, elapsed)
    if posterior_one > 0.5 + tie_tolerance:
        return 1
    if posterior_one < 0.5 - tie_tolerance:
        return 0
    return int(last_delivered)


def map_stabilization_horizon(
    source: BinaryMarkovSource,
    *,
    max_elapsed: int = 100_000,
) -> int | None:
    """Return an exact elapsed-state cap for persistent binary OL-MAP.

    ``None`` denotes the symmetric case, for which OL-MAP equals D&H at every
    finite elapsed time and should use the smaller D&H state representation.
    For an asymmetric persistent source, the minority initial state crosses
    once to the stationary-majority estimate.  The returned horizon is the
    first elapsed time at which that crossing has occurred.
    """

    if source.is_symmetric:
        return None
    majority = 1 if source.stationary_one > 0.5 else 0
    minority = 1 - majority
    for elapsed in range(1, max_elapsed + 1):
        if open_loop_map_estimate(source, minority, elapsed) == majority:
            return elapsed
    raise RuntimeError(
        "OL-MAP stabilization horizon exceeds max_elapsed; source is too close to a tie"
    )


def estimator_name(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_").replace("&", "and")
    aliases = {
        "dh": "decode_hold",
        "dandh": "decode_hold",
        "decode_hold": "decode_hold",
        "decode_and_hold": "decode_hold",
        "ol_map": "open_loop_map",
        "open_loop_map": "open_loop_map",
        "map": "open_loop_map",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"unknown estimator: {value}") from exc

