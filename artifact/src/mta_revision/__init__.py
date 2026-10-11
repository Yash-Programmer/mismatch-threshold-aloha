"""Canonical implementation for the PEVA MTA major revision."""

from .analytics import StationaryMetrics, single_device_stationary
from .bifurcation import (
    FoldPoint,
    MeanFieldEquilibrium,
    MeanFieldParameters,
    enumerate_equilibria,
    fold_points,
)
from .batch_simulator import BatchSimulationResult, simulate_symmetric_batch
from .event_accounting import CriticalEventTracker, EventAccountingSnapshot
from .estimators import (
    BinaryMarkovSource,
    map_stabilization_horizon,
    open_loop_map_estimate,
    probability_one,
)
from .finite_population import (
    ActiveCountClosureResult,
    OccupancyReferenceResult,
    PairClosureResult,
    active_count_stationary_distribution,
    exact_occupancy_reference,
    solve_active_count_closure,
    solve_pair_closure,
)
from .heterogeneous import (
    HeterogeneousEquilibrium,
    LocalClassMetrics,
    SourceClass,
    heterogeneous_fixed_point_map,
    local_transition_matrix,
    solve_heterogeneous_mean_field,
    solve_local_class,
)
from .heterogeneous_simulator import (
    HeterogeneousSimulationResult,
    simulate_heterogeneous_batch,
)
from .simulator import SimulationConfig, SimulationResult, simulate_mta
from .slot import NetworkState, PreparedSlot, SlotOutcome, complete_slot, prepare_slot
from .transition_matrix import TailAggregatedValidation, validate_tail_aggregation

__all__ = [
    "ActiveCountClosureResult",
    "BatchSimulationResult",
    "BinaryMarkovSource",
    "CriticalEventTracker",
    "EventAccountingSnapshot",
    "FoldPoint",
    "HeterogeneousEquilibrium",
    "HeterogeneousSimulationResult",
    "LocalClassMetrics",
    "MeanFieldEquilibrium",
    "MeanFieldParameters",
    "NetworkState",
    "OccupancyReferenceResult",
    "PairClosureResult",
    "PreparedSlot",
    "SimulationConfig",
    "SimulationResult",
    "SourceClass",
    "SlotOutcome",
    "StationaryMetrics",
    "TailAggregatedValidation",
    "complete_slot",
    "active_count_stationary_distribution",
    "enumerate_equilibria",
    "exact_occupancy_reference",
    "fold_points",
    "heterogeneous_fixed_point_map",
    "local_transition_matrix",
    "map_stabilization_horizon",
    "open_loop_map_estimate",
    "probability_one",
    "prepare_slot",
    "simulate_mta",
    "simulate_heterogeneous_batch",
    "simulate_symmetric_batch",
    "single_device_stationary",
    "solve_active_count_closure",
    "solve_heterogeneous_mean_field",
    "solve_local_class",
    "solve_pair_closure",
    "validate_tail_aggregation",
]
