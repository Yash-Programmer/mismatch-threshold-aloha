"""Phase 3 estimator and heterogeneous-class validation.

The primary grid uses load-controlled access p=2/n and common random numbers
between D&H and OL-MAP.  One separately labelled n=100 stress point uses
p=10/n to show that estimator extension does not erase the finite-population
limitation established in Phase 2.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "artifact" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mta_revision import (  # noqa: E402
    SourceClass,
    simulate_heterogeneous_batch,
    solve_heterogeneous_mean_field,
    solve_local_class,
)


REPLICAS = 12
SLOTS = 140_000
BURN = 20_000
SINGLE_REPLICAS = 16
SINGLE_SLOTS = 200_000
SINGLE_BURN = 20_000
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
POPULATIONS = (100, 200, 500)
ESTIMATORS = ("decode_hold", "open_loop_map")


def _ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    if values.size == 1:
        return mean, mean, mean
    half = float(t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size))
    return mean, mean - half, mean + half


def _relative_error(prediction: float, observation: float) -> float:
    return abs(prediction - observation) / abs(observation)


def _models(
    n: int,
    asymmetric_fraction: float,
    estimator: str,
    access_probability: float,
) -> tuple[SourceClass, ...]:
    asymmetric_count = int(round(n * asymmetric_fraction))
    symmetric_count = n - asymmetric_count
    models: list[SourceClass] = []
    if symmetric_count:
        models.append(
            SourceClass(
                "symmetric",
                symmetric_count,
                0.02,
                0.02,
                8,
                access_probability,
                estimator,
            )
        )
    if asymmetric_count:
        models.append(
            SourceClass(
                "asymmetric",
                asymmetric_count,
                0.02,
                0.10,
                8,
                access_probability,
                estimator,
            )
        )
    return tuple(models)


def _configuration_seed(n: int, fraction: float, stress: bool = False) -> int:
    return 31_000 + 10 * n + int(round(100 * fraction)) + (9_000 if stress else 0)


def _refresh_gate(summary_path: Path, raw_path: Path) -> None:
    """Refresh gate logic from a complete deterministic result archive.

    This avoids rerunning the expensive trajectories when only a gate
    definition changes.  It never recomputes or alters a scientific metric.
    """

    result = json.loads(summary_path.read_text(encoding="utf-8"))
    with raw_path.open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    pure_symmetric: dict[tuple[int, int, str], float] = {}
    for row in raw:
        if float(row["asymmetric_fraction"]) != 0.0 or row["class"] != "symmetric":
            continue
        key = (int(row["n"]), int(row["replica"]), row["estimator"])
        pure_symmetric[key] = float(row["mean_pre_aoii"])
    equivalence = 0.0
    for n in POPULATIONS:
        for replica in range(REPLICAS):
            equivalence = max(
                equivalence,
                abs(
                    pure_symmetric[(n, replica, "open_loop_map")]
                    - pure_symmetric[(n, replica, "decode_hold")]
                ),
            )
    gate = result["gate"]
    gate["symmetric_estimator_equivalence_max_absolute_difference"] = equivalence
    gate["passed"] = bool(
        gate["single_device_max_relative_error"] < 0.03
        and gate["classwise_median_relative_error"] < 0.075
        and gate["n500_max_relative_error"] < 0.05
        and equivalence == 0.0
        and gate["max_fixed_point_residual_inf"] < 1e-9
        and gate["max_local_stationarity_residual_l1"] < 1e-9
    )
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(gate, indent=2))
    if not gate["passed"]:
        raise SystemExit("Phase 3 predeclared gate failed; inspect the archived JSON")


def main() -> None:
    output = ROOT / "artifact" / "results" / "summary"
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "phase3_estimator_heterogeneity_raw.csv"
    summary_path = output / "phase3_estimator_heterogeneity.json"
    summary_csv_path = output / "phase3_estimator_heterogeneity_summary.csv"
    if "--refresh-gate" in sys.argv:
        _refresh_gate(summary_path, raw_path)
        return

    single_records: list[dict[str, object]] = []
    for estimator in ESTIMATORS:
        model = SourceClass(
            estimator,
            1,
            0.02,
            0.10,
            8,
            0.30,
            estimator,
        )
        analytical = solve_local_class(model, 1.0)
        simulation = simulate_heterogeneous_batch(
            (model,),
            slots=SINGLE_SLOTS,
            burn=SINGLE_BURN,
            replicas=SINGLE_REPLICAS,
            seed=30_101,
        )
        mean, low, high = _ci(simulation.mean_pre_aoii[:, 0])
        single_records.append(
            {
                "estimator": estimator,
                "analytical_mean_pre_aoii": analytical.mean_pre_aoii,
                "simulation_mean_pre_aoii": mean,
                "simulation_ci_low": low,
                "simulation_ci_high": high,
                "relative_error": _relative_error(analytical.mean_pre_aoii, mean),
                "analytical_active_probability": analytical.active_probability,
                "simulation_active_probability": float(
                    simulation.active_probability[:, 0].mean()
                ),
                "analytical_estimate_error_probability": analytical.estimate_error_probability,
                "simulation_estimate_error_probability": float(
                    simulation.estimate_error_probability[:, 0].mean()
                ),
            }
        )

    class_records: list[dict[str, object]] = []
    network_records: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    simulations: dict[tuple[int, float, str], object] = {}
    equilibria: dict[tuple[int, float, str], object] = {}

    for n in POPULATIONS:
        for fraction in FRACTIONS:
            seed = _configuration_seed(n, fraction)
            for estimator in ESTIMATORS:
                p = 2.0 / n
                models = _models(n, fraction, estimator, p)
                equilibrium = solve_heterogeneous_mean_field(models)
                simulation = simulate_heterogeneous_batch(
                    models,
                    slots=SLOTS,
                    burn=BURN,
                    replicas=REPLICAS,
                    seed=seed,
                )
                key = (n, fraction, estimator)
                simulations[key] = simulation
                equilibria[key] = equilibrium
                counts = np.asarray([model.count for model in models], dtype=np.float64)
                simulation_network_aoii = (
                    simulation.mean_pre_aoii @ counts / float(n)
                )
                network_mean, network_low, network_high = _ci(simulation_network_aoii)
                throughput_mean, throughput_low, throughput_high = _ci(
                    simulation.network_throughput
                )
                network_records.append(
                    {
                        "n": n,
                        "asymmetric_fraction": fraction,
                        "estimator": estimator,
                        "tau": 8,
                        "p": p,
                        "analytical_mean_pre_aoii": equilibrium.mean_pre_aoii,
                        "simulation_mean_pre_aoii": network_mean,
                        "simulation_ci_low": network_low,
                        "simulation_ci_high": network_high,
                        "relative_error": _relative_error(
                            equilibrium.mean_pre_aoii, network_mean
                        ),
                        "analytical_throughput": equilibrium.throughput,
                        "simulation_throughput": throughput_mean,
                        "throughput_ci_low": throughput_low,
                        "throughput_ci_high": throughput_high,
                        "spectral_radius": equilibrium.spectral_radius,
                        "fixed_point_residual_inf": equilibrium.fixed_point_residual_inf,
                    }
                )
                for class_index, (model, analytical) in enumerate(
                    zip(models, equilibrium.local_metrics)
                ):
                    aoii_mean, aoii_low, aoii_high = _ci(
                        simulation.mean_pre_aoii[:, class_index]
                    )
                    active_mean, active_low, active_high = _ci(
                        simulation.active_probability[:, class_index]
                    )
                    error_mean, error_low, error_high = _ci(
                        simulation.estimate_error_probability[:, class_index]
                    )
                    class_records.append(
                        {
                            "n": n,
                            "asymmetric_fraction": fraction,
                            "estimator": estimator,
                            "class": model.name,
                            "class_count": model.count,
                            "tau": model.tau,
                            "p": model.p,
                            "analytical_mean_pre_aoii": analytical.mean_pre_aoii,
                            "simulation_mean_pre_aoii": aoii_mean,
                            "simulation_ci_low": aoii_low,
                            "simulation_ci_high": aoii_high,
                            "relative_error": _relative_error(
                                analytical.mean_pre_aoii, aoii_mean
                            ),
                            "analytical_active_probability": analytical.active_probability,
                            "simulation_active_probability": active_mean,
                            "active_ci_low": active_low,
                            "active_ci_high": active_high,
                            "active_relative_error": _relative_error(
                                analytical.active_probability, active_mean
                            ),
                            "analytical_estimate_error_probability": analytical.estimate_error_probability,
                            "simulation_estimate_error_probability": error_mean,
                            "error_ci_low": error_low,
                            "error_ci_high": error_high,
                            "estimate_error_relative_error": _relative_error(
                                analytical.estimate_error_probability, error_mean
                            ),
                            "stationarity_residual_l1": analytical.stationarity_residual_l1,
                        }
                    )
                    for replica in range(REPLICAS):
                        raw_rows.append(
                            {
                                "configuration": f"n{n}_f{fraction:.2f}_{estimator}",
                                "n": n,
                                "asymmetric_fraction": fraction,
                                "estimator": estimator,
                                "class": model.name,
                                "class_count": model.count,
                                "replica": replica,
                                "trajectory_seed": seed + 104_729 * (replica + 1),
                                "slots": SLOTS,
                                "burn": BURN,
                                "tau": model.tau,
                                "p": model.p,
                                "mean_pre_aoii": simulation.mean_pre_aoii[replica, class_index],
                                "active_probability": simulation.active_probability[
                                    replica, class_index
                                ],
                                "attempt_probability": simulation.attempt_probability[
                                    replica, class_index
                                ],
                                "tagged_success_rate": simulation.tagged_success_rate[
                                    replica, class_index
                                ],
                                "estimate_error_probability": simulation.estimate_error_probability[
                                    replica, class_index
                                ],
                                "false_alarm_probability": simulation.false_alarm_probability[
                                    replica, class_index
                                ],
                                "missed_state_probability": simulation.missed_state_probability[
                                    replica, class_index
                                ],
                                "network_throughput": simulation.network_throughput[replica],
                                "attempts_per_success": simulation.attempts_per_success[replica],
                            }
                        )

    paired_effects: list[dict[str, object]] = []
    symmetric_equivalence_max = 0.0
    for n in POPULATIONS:
        for fraction in FRACTIONS:
            hold = simulations[(n, fraction, "decode_hold")]
            olmap = simulations[(n, fraction, "open_loop_map")]
            hold_eq = equilibria[(n, fraction, "decode_hold")]
            class_names = hold.class_names
            for class_index, class_name in enumerate(class_names):
                differences = (
                    olmap.mean_pre_aoii[:, class_index]
                    - hold.mean_pre_aoii[:, class_index]
                )
                difference_mean, difference_low, difference_high = _ci(differences)
                if class_name == "symmetric" and fraction == 0.0:
                    symmetric_equivalence_max = max(
                        symmetric_equivalence_max,
                        float(np.max(np.abs(differences))),
                    )
                paired_effects.append(
                    {
                        "n": n,
                        "asymmetric_fraction": fraction,
                        "class": class_name,
                        "paired_olmap_minus_hold_aoii": difference_mean,
                        "paired_ci_low": difference_low,
                        "paired_ci_high": difference_high,
                        "paired_relative_change": difference_mean
                        / float(hold.mean_pre_aoii[:, class_index].mean()),
                        "spectral_radius_hold": hold_eq.spectral_radius,
                    }
                )

    stress_records: list[dict[str, object]] = []
    for estimator in ESTIMATORS:
        n = 100
        fraction = 0.5
        models = _models(n, fraction, estimator, 10.0 / n)
        equilibrium = solve_heterogeneous_mean_field(models)
        simulation = simulate_heterogeneous_batch(
            models,
            slots=SLOTS,
            burn=BURN,
            replicas=REPLICAS,
            seed=_configuration_seed(n, fraction, stress=True),
        )
        for class_index, (model, analytical) in enumerate(
            zip(models, equilibrium.local_metrics)
        ):
            mean, low, high = _ci(simulation.mean_pre_aoii[:, class_index])
            stress_records.append(
                {
                    "n": n,
                    "asymmetric_fraction": fraction,
                    "estimator": estimator,
                    "class": model.name,
                    "p": model.p,
                    "analytical_mean_pre_aoii": analytical.mean_pre_aoii,
                    "simulation_mean_pre_aoii": mean,
                    "simulation_ci_low": low,
                    "simulation_ci_high": high,
                    "relative_error": _relative_error(analytical.mean_pre_aoii, mean),
                    "spectral_radius": equilibrium.spectral_radius,
                }
            )

    class_errors = np.asarray([row["relative_error"] for row in class_records], dtype=float)
    n500_errors = np.asarray(
        [row["relative_error"] for row in class_records if row["n"] == 500],
        dtype=float,
    )
    residuals = np.asarray(
        [row["fixed_point_residual_inf"] for row in network_records], dtype=float
    )
    local_residuals = np.asarray(
        [row["stationarity_residual_l1"] for row in class_records], dtype=float
    )
    above_ten = [
        {
            "n": row["n"],
            "asymmetric_fraction": row["asymmetric_fraction"],
            "estimator": row["estimator"],
            "class": row["class"],
            "relative_error": row["relative_error"],
        }
        for row in class_records
        if float(row["relative_error"]) > 0.10
    ]
    single_max = max(float(row["relative_error"]) for row in single_records)
    gate = {
        "single_device_max_relative_error": single_max,
        "classwise_median_relative_error": float(np.median(class_errors)),
        "classwise_max_relative_error": float(np.max(class_errors)),
        "n500_max_relative_error": float(np.max(n500_errors)),
        "points_above_ten_percent": above_ten,
        "symmetric_estimator_equivalence_max_absolute_difference": symmetric_equivalence_max,
        "max_fixed_point_residual_inf": float(np.max(residuals)),
        "max_local_stationarity_residual_l1": float(np.max(local_residuals)),
        "max_spectral_radius": max(float(row["spectral_radius"]) for row in network_records),
    }
    gate["passed"] = bool(
        single_max < 0.03
        and gate["classwise_median_relative_error"] < 0.075
        and gate["n500_max_relative_error"] < 0.05
        and symmetric_equivalence_max == 0.0
        and gate["max_fixed_point_residual_inf"] < 1e-9
        and gate["max_local_stationarity_residual_l1"] < 1e-9
    )

    result = {
        "timing_convention": "PRE_COST_POST_RESET_V1",
        "scope": {
            "primary_access_probability": "p=2/n",
            "stress_access_probability": "p=10/n at n=100,f_asym=0.5",
            "populations": POPULATIONS,
            "asymmetric_fractions": FRACTIONS,
            "tau": 8,
            "replicas": REPLICAS,
            "slots": SLOTS,
            "burn": BURN,
            "single_replicas": SINGLE_REPLICAS,
            "single_slots": SINGLE_SLOTS,
            "single_burn": SINGLE_BURN,
            "information_set": "last delivered state and elapsed time; no channel-outcome inference",
        },
        "gate": gate,
        "single_device": single_records,
        "classwise": class_records,
        "network": network_records,
        "paired_estimator_effects": paired_effects,
        "stress_diagnostic": stress_records,
    }
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)
    with summary_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(class_records[0]))
        writer.writeheader()
        writer.writerows(class_records)

    print(json.dumps(gate, indent=2))
    if not gate["passed"]:
        raise SystemExit("Phase 3 predeclared gate failed; inspect the archived JSON")


if __name__ == "__main__":
    main()
