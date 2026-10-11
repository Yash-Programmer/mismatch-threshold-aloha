"""Archive deterministic tail-aggregate balance diagnostics for Phase 1."""

from __future__ import annotations

import json
from pathlib import Path

from mta_revision.transition_matrix import validate_tail_aggregation


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifact" / "results" / "summary" / "phase1_transition_balance.json"


def main() -> None:
    configurations = [
        {"a": 0.02, "tau": 50, "success_probability": 0.071, "max_age": 100},
        {"a": 0.10, "tau": 4, "success_probability": 0.30, "max_age": 30},
        {"a": 0.20, "tau": 1, "success_probability": 1.00, "max_age": 12},
    ]
    rows = []
    for configuration in configurations:
        result = validate_tail_aggregation(**configuration)
        rows.append(
            {
                **configuration,
                "balance_residual_l1": result.balance_residual_l1,
                "normalization_residual": result.normalization_residual,
                "mean_pre_aoii": result.mean_pre_aoii,
                "analytical_mean_pre_aoii": result.analytical_mean_pre_aoii,
                "mean_absolute_error": abs(
                    result.mean_pre_aoii - result.analytical_mean_pre_aoii
                ),
                "raw_probability_beyond_aggregate_boundary": result.raw_tail_mass,
            }
        )
    passed = all(
        row["balance_residual_l1"] < 2e-11
        and row["normalization_residual"] < 2e-12
        and row["mean_absolute_error"] < 2e-10
        for row in rows
    )
    document = {
        "phase": 1,
        "representation": "last state aggregates [max_age,infinity) exactly",
        "rows": rows,
        "pass": passed,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=2))
    if not passed:
        raise SystemExit("tail-aggregate balance validation failed")


if __name__ == "__main__":
    main()

