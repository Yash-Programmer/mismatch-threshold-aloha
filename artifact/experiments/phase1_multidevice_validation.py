"""Phase 1 multi-device pilot under PRE_COST_POST_RESET_V1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from mta_revision.batch_simulator import simulate_symmetric_batch
from mta_revision.bifurcation import MeanFieldParameters, enumerate_equilibria


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifact" / "results" / "summary" / "phase1_multidevice_validation.json"


def interval(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    standard_deviation = float(values.std(ddof=1))
    half_width = float(student_t.ppf(0.975, values.size - 1) * standard_deviation / np.sqrt(values.size))
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def main() -> None:
    configurations = [
        {"n": 20, "a": 0.10, "tau": 4, "p": 0.10},
        {"n": 50, "a": 0.02, "tau": 40, "p": 0.10},
        {"n": 100, "a": 0.10, "tau": 16, "p": 0.20},
    ]
    rows = []
    for index, configuration in enumerate(configurations):
        roots = enumerate_equilibria(MeanFieldParameters(**configuration))
        stable = [root for root in roots if root.stability == "stable"]
        prediction = min(stable, key=lambda root: root.q)
        simulation = simulate_symmetric_batch(
            **configuration,
            slots=70_000,
            burn=10_000,
            replicas=8,
            seed=2026081801 + index,
        )
        aoii = interval(simulation.mean_pre_aoii)
        throughput = interval(simulation.throughput)
        rows.append(
            {
                **configuration,
                "replicas": 8,
                "slots": 70_000,
                "burn": 10_000,
                "mean_field_root_count": len(roots),
                "mean_field_q": prediction.q,
                "mean_field_aoii": prediction.mean_pre_aoii,
                "mean_field_throughput": prediction.throughput,
                "simulation_aoii": aoii,
                "simulation_throughput": throughput,
                "aoii_relative_error": abs(prediction.mean_pre_aoii / aoii["mean"] - 1.0),
                "throughput_absolute_error": abs(prediction.throughput - throughput["mean"]),
            }
        )
    passed = all(
        row["aoii_relative_error"] < 0.05 and row["throughput_absolute_error"] < 0.03
        for row in rows
    )
    document = {
        "phase": 1,
        "timing_convention": "PRE_COST_POST_RESET_V1",
        "purpose": "corrected-kernel multi-device analytical pilot",
        "acceptance": {
            "maximum_aoii_relative_error": 0.05,
            "maximum_throughput_absolute_error": 0.03,
        },
        "rows": rows,
        "pass": passed,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=2))
    if not passed:
        raise SystemExit("Phase 1 multi-device pilot failed its declared tolerance")


if __name__ == "__main__":
    main()

