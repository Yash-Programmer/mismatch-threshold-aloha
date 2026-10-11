"""Pure slot-transition kernel for timing convention PRE_COST_POST_RESET_V1.

The kernel has no random-number generator.  It separates preparation (source
transition and pre-access age) from completion (attempt resolution and
post-access reset), which makes the within-slot order directly testable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def _frozen_int_array(value: NDArray[np.integer], name: str) -> IntArray:
    array = np.asarray(value, dtype=np.int64).copy()
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    array.setflags(write=False)
    return array


def _frozen_bool_array(value: NDArray[np.bool_], name: str) -> BoolArray:
    array = np.asarray(value, dtype=np.bool_).copy()
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class NetworkState:
    """State carried from the end of one slot to the start of the next."""

    source: IntArray
    gateway_estimate: IntArray
    post_age: IntArray

    def __post_init__(self) -> None:
        source = _frozen_int_array(self.source, "source")
        estimate = _frozen_int_array(self.gateway_estimate, "gateway_estimate")
        post_age = _frozen_int_array(self.post_age, "post_age")
        if not (source.shape == estimate.shape == post_age.shape):
            raise ValueError("state arrays must have identical shapes")
        if np.any((source < 0) | (source > 1)):
            raise ValueError("source must be binary")
        if np.any((estimate < 0) | (estimate > 1)):
            raise ValueError("gateway_estimate must be binary")
        if np.any(post_age < 0):
            raise ValueError("post_age cannot be negative")
        if np.any((source == estimate) & (post_age != 0)):
            raise ValueError("a correct estimate must carry post_age zero")
        if np.any((source != estimate) & (post_age == 0)):
            raise ValueError("a mismatched estimate must carry positive post_age")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "gateway_estimate", estimate)
        object.__setattr__(self, "post_age", post_age)

    @property
    def n(self) -> int:
        return int(self.source.size)


@dataclass(frozen=True)
class PreparedSlot:
    """Slot after source transition and before access decisions."""

    prior_state: NetworkState
    source: IntArray
    pre_age: IntArray
    active: BoolArray
    tau: int


@dataclass(frozen=True)
class SlotOutcome:
    """Observable transition products and state carried to the next slot."""

    next_state: NetworkState
    pre_age: IntArray
    active: BoolArray
    attempts: BoolArray
    success_index: int | None

    @property
    def successes(self) -> int:
        return int(self.success_index is not None)


def prepare_slot(
    state: NetworkState,
    next_source: NDArray[np.integer],
    tau: int,
) -> PreparedSlot:
    """Apply the source transition and calculate the pre-access mismatch age."""

    if tau < 1:
        raise ValueError("tau must be at least one")
    source = _frozen_int_array(next_source, "next_source")
    if source.shape != state.source.shape:
        raise ValueError("next_source shape does not match state")
    if np.any((source < 0) | (source > 1)):
        raise ValueError("next_source must be binary")

    mismatch = source != state.gateway_estimate
    pre_age = np.where(mismatch, state.post_age + 1, 0).astype(np.int64)
    active = pre_age >= tau
    pre_age.setflags(write=False)
    active.setflags(write=False)
    return PreparedSlot(
        prior_state=state,
        source=source,
        pre_age=pre_age,
        active=active,
        tau=tau,
    )


def complete_slot(
    prepared: PreparedSlot,
    attempts: NDArray[np.bool_],
) -> SlotOutcome:
    """Resolve the collision channel, update the estimate, and store post-age."""

    attempted = _frozen_bool_array(attempts, "attempts")
    if attempted.shape != prepared.source.shape:
        raise ValueError("attempts shape does not match state")
    if np.any(attempted & ~prepared.active):
        raise ValueError("an MTA device cannot attempt below the threshold")

    gateway_estimate = prepared.prior_state.gateway_estimate.copy()
    success_index: int | None = None
    attempt_indices = np.flatnonzero(attempted)
    if attempt_indices.size == 1:
        success_index = int(attempt_indices[0])
        gateway_estimate[success_index] = prepared.source[success_index]

    mismatch_after_access = prepared.source != gateway_estimate
    post_age = np.where(mismatch_after_access, prepared.pre_age, 0).astype(np.int64)
    next_state = NetworkState(
        source=prepared.source,
        gateway_estimate=gateway_estimate,
        post_age=post_age,
    )
    return SlotOutcome(
        next_state=next_state,
        pre_age=prepared.pre_age,
        active=prepared.active,
        attempts=attempted,
        success_index=success_index,
    )

