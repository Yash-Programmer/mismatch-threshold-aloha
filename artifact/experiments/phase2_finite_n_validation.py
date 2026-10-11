"""Reviewer-facing finite-population validation at the submitted operating points."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from mta_revision.batch_simulator import simulate_symmetric_batch
from mta_revision.bifurcation import MeanFieldParameters, enumerate_equilibria
from mta_revision.finite_population import solve_active_count_closure, solve_pair_closure


ROOT = Path(__file__).resolve().parents[2]
JSON_OUTPUT = ROOT / "artifact" / "results" / "summary" / "phase2_finite_n_validation.json"
CSV_OUTPUT = ROOT / "artifact" / "results" / "summary" / "phase2_finite_n_validation.csv"


CONFIGURATIONS = [
    {"label": "submitted_n25_a002", "n": 25, "a": 0.02, "tau": 2, "p": 0.30},
    {"label": "headline_n50_a002", "n": 50, "a": 0.02, "tau": 20, "p": 0.20},
    {"label": "headline_n100_a002", "n": 100, "a": 0.02, "tau": 50, "p": 0.20},
    {"label": "headline_n200_a002", "n": 200, "a": 0.02, "tau": 80, "p": 0.20},
    {"label": "crossover_n100_a010", "n": 100, "a": 0.10, "tau": 20, "p": 0.30},
]


def summarize(values: np.ndarray) -> dict[str, float]:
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
    rows: list[dict[str, object]] = []
    flat_rows: list[dict[str, object]] = []
    for index, item in enumerate(CONFIGURATIONS):
        parameters = {key: item[key] for key in ("n", "a", "tau", "p")}
        roots = enumerate_equilibria(MeanFieldParameters(**parameters))
        stable = [root for root in roots if root.stability == "stable"]
        first_order = min(stable, key=lambda root: root.q)
        count = solve_active_count_closure(**parameters)
        pair = solve_pair_closure(**parameters) if item["n"] <= 100 else None
        simulation = simulate_symmetric_batch(
            **parameters,
            slots=140_000,
            burn=20_000,
            replicas=12,
            seed=2026081820 + index,
        )
        simulated_aoii = summarize(simulation.mean_pre_aoii)
        simulated_throughput = summarize(simulation.throughput)
        histogram = simulation.active_count_histogram.astype(np.float64)
        histogram_mass = float(histogram.sum())
        active_counts = np.arange(item["n"] + 1, dtype=np.float64)
        observed_mean_active = float(np.dot(histogram, active_counts) / histogram_mass)
        observed_variance_active = float(
            np.dot(histogram, (active_counts - observed_mean_active) ** 2) / histogram_mass
        )
        observed_rho = observed_mean_active / item["n"]
        observed_fano = observed_variance_active / observed_mean_active
        observed_pair_correlation = (
            (observed_fano / (1.0 - observed_rho) - 1.0) / (item["n"] - 1)
            if item["n"] > 1 and observed_rho < 1.0
            else 0.0
        )
        observed_pair_covariance = observed_pair_correlation * observed_rho * (1.0 - observed_rho)
        observed_dispersion_identity_residual = abs(
            observed_fano - (1.0 - observed_rho) * (1.0 + (item["n"] - 1) * observed_pair_correlation)
        )
        truth = simulated_aoii["mean"]
        first_error = abs(first_order.mean_pre_aoii / truth - 1.0)
        count_error = abs(count.mean_pre_aoii / truth - 1.0)
        pair_error = None if pair is None else abs(pair.mean_pre_aoii / truth - 1.0)
        reduction = 0.0 if first_error == 0.0 else 1.0 - count_error / first_error
        row = {
            **item,
            "simulation": {
                "replicas": 12,
                "slots": 140_000,
                "burn": 20_000,
                "aoii": simulated_aoii,
                "throughput": simulated_throughput,
                "attempt_probability_mean": float(simulation.attempt_probability.mean()),
                "active_fraction": observed_rho,
                "active_count_fano": observed_fano,
                "active_pair_correlation": observed_pair_correlation,
                "active_pair_covariance": observed_pair_covariance,
                "active_dispersion_identity_residual": observed_dispersion_identity_residual,
            },
            "first_order": {
                "root_count": len(roots),
                "q": first_order.q,
                "aoii": first_order.mean_pre_aoii,
                "throughput": first_order.throughput,
                "relative_aoii_error": first_error,
            },
            "pair": None
            if pair is None
            else {
                "q": pair.q,
                "aoii": pair.mean_pre_aoii,
                "throughput": pair.throughput,
                "active_fraction": pair.active_probability,
                "active_correlation": pair.active_correlation,
                "active_covariance": pair.active_correlation
                * pair.active_probability
                * (1.0 - pair.active_probability),
                "relative_aoii_error": pair_error,
                "fixed_point_residual": pair.fixed_point_residual,
            },
            "active_count": {
                "q": count.q,
                "aoii": count.mean_pre_aoii,
                "throughput": count.throughput,
                "fano_factor": count.fano_factor,
                "relative_aoii_error": count_error,
                "error_reduction_vs_first_order": reduction,
                "entry_residual": count.entry_residual,
            },
        }
        rows.append(row)
        flat_rows.append(
            {
                "label": item["label"],
                **parameters,
                "simulation_aoii": truth,
                "simulation_ci95_low": simulated_aoii["ci95_low"],
                "simulation_ci95_high": simulated_aoii["ci95_high"],
                "observed_active_fraction": observed_rho,
                "observed_active_count_fano": observed_fano,
                "observed_active_pair_correlation": observed_pair_correlation,
                "observed_active_pair_covariance": observed_pair_covariance,
                "observed_dispersion_identity_residual": observed_dispersion_identity_residual,
                "first_order_aoii": first_order.mean_pre_aoii,
                "first_order_error_pct": 100.0 * first_error,
                "pair_aoii": "" if pair is None else pair.mean_pre_aoii,
                "pair_error_pct": "" if pair_error is None else 100.0 * pair_error,
                "active_count_aoii": count.mean_pre_aoii,
                "active_count_error_pct": 100.0 * count_error,
                "error_reduction_pct": 100.0 * reduction,
                "active_count_fano": count.fano_factor,
            }
        )

    headline = [row for row in rows if str(row["label"]).startswith("headline_")]
    reductions = np.asarray(
        [row["active_count"]["error_reduction_vs_first_order"] for row in headline], dtype=float
    )
    errors = np.asarray([row["active_count"]["relative_aoii_error"] for row in headline], dtype=float)
    acceptance = {
        "headline_population_range": [50, 200],
        "required_median_error_reduction": 0.50,
        "required_maximum_relative_error": 0.05,
        "observed_median_error_reduction": float(np.median(reductions)),
        "observed_maximum_relative_error": float(np.max(errors)),
    }
    passed = (
        acceptance["observed_median_error_reduction"] >= acceptance["required_median_error_reduction"]
        and acceptance["observed_maximum_relative_error"] <= acceptance["required_maximum_relative_error"]
    )
    document = {
        "phase": 2,
        "timing_convention": "PRE_COST_POST_RESET_V1",
        "method_scope": "homogeneous symmetric binary source; fixed policy parameters",
        "acceptance": acceptance,
        "rows": rows,
        "pass": bool(passed),
    }
    JSON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    print(json.dumps(document, indent=2))
    if not passed:
        raise SystemExit("Finite-population correction missed its predeclared acceptance target")


if __name__ == "__main__":
    main()
