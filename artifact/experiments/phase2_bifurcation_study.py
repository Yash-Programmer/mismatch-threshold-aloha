"""Archive all roots, folds, and finite-population metastability evidence."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mta_revision.batch_simulator import simulate_symmetric_batch
from mta_revision.bifurcation import MeanFieldParameters, enumerate_equilibria, fold_points
from mta_revision.finite_population import (
    active_count_stationary_distribution,
    solve_active_count_closure,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifact" / "results" / "summary" / "phase2_bifurcation.json"


def peaks(probabilities: np.ndarray, threshold: float = 1e-4) -> list[dict[str, float]]:
    found = []
    for index in range(1, probabilities.size - 1):
        if (
            probabilities[index] >= probabilities[index - 1]
            and probabilities[index] >= probabilities[index + 1]
            and probabilities[index] >= threshold
        ):
            found.append({"active_count": index, "probability": float(probabilities[index])})
    return found


def main() -> None:
    n, a, tau = 100, 0.02, 50
    folds = fold_points(n, a, tau)
    p_values = np.linspace(0.20, 0.32, 25)
    branches = []
    for p in p_values:
        roots = enumerate_equilibria(MeanFieldParameters(n, a, tau, float(p)))
        branches.append(
            {
                "p": float(p),
                "roots": [asdict(root) for root in roots],
            }
        )

    regression_p = 0.24
    regression_roots = enumerate_equilibria(MeanFieldParameters(n, a, tau, regression_p))
    count = solve_active_count_closure(n, a, tau, regression_p)
    count_distribution = active_count_stationary_distribution(
        n, a, tau, regression_p, count.entry_probability
    )
    simulation_correct = simulate_symmetric_batch(
        n,
        a,
        tau,
        regression_p,
        slots=180_000,
        burn=20_000,
        replicas=8,
        seed=2026081891,
        initial_condition="all_correct",
        block_size=1_000,
    )
    simulation_active = simulate_symmetric_batch(
        n,
        a,
        tau,
        regression_p,
        slots=180_000,
        burn=20_000,
        replicas=8,
        seed=2026081892,
        initial_condition="all_active",
        block_size=1_000,
    )
    simulated_histogram = (
        simulation_correct.active_count_histogram + simulation_active.active_count_histogram
    ).astype(np.float64)
    simulated_histogram /= simulated_histogram.sum()
    document = {
        "phase": 2,
        "timing_convention": "PRE_COST_POST_RESET_V1",
        "configuration": {"n": n, "a": a, "tau": tau},
        "folds": [asdict(fold) for fold in folds],
        "branches": branches,
        "regression": {
            "p": regression_p,
            "roots": [asdict(root) for root in regression_roots],
            "root_pattern": [root.stability for root in regression_roots],
            "maximum_root_residual": max(root.residual for root in regression_roots),
            "active_count_closure": asdict(count),
            "active_count_probabilities": count_distribution.tolist(),
            "active_count_modes": peaks(count_distribution),
            "simulation": {
                "replicas_per_initialization": 8,
                "slots": 180_000,
                "burn": 20_000,
                "all_correct_mean_aoii": float(simulation_correct.mean_pre_aoii.mean()),
                "all_active_mean_aoii": float(simulation_active.mean_pre_aoii.mean()),
                "all_correct_mean_q": float(simulation_correct.attempt_probability.mean()),
                "all_active_mean_q": float(simulation_active.attempt_probability.mean()),
                "combined_active_count_probabilities": simulated_histogram.tolist(),
                "combined_active_count_modes": peaks(simulated_histogram),
                "all_correct_block_q": simulation_correct.block_attempt_probability.tolist(),
                "all_active_block_q": simulation_active.block_attempt_probability.tolist(),
            },
        },
        "pass": (
            len(regression_roots) == 3
            and [root.stability for root in regression_roots] == ["stable", "unstable", "stable"]
            and max(root.residual for root in regression_roots) < 1e-11
            and len(peaks(count_distribution)) >= 2
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in document.items() if key != "branches"}, indent=2))
    if not document["pass"]:
        raise SystemExit("Phase 2 bifurcation regression failed")


if __name__ == "__main__":
    main()

