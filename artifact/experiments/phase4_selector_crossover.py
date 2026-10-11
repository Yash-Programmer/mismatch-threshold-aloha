"""Source-rate crossover for first-order and active-count analytical selectors."""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mta_revision.bifurcation import MeanFieldParameters, enumerate_equilibria
from mta_revision.finite_population import solve_active_count_closure
from mta_revision.policy_simulator import PolicyExperiment, flat_mta, simulate_policy_batch

from phase4_common import (
    RAW_DIR,
    SUMMARY_DIR,
    canonical_hash,
    confidence_interval,
    implementation_hash,
    load_protocol,
    policy_dict,
    policy_from_dict,
    result_rows,
    simulation_config,
    summarize_rows,
    write_csv,
    write_json,
)


def _analytical_candidate(arguments: tuple[int, float, int, float]) -> dict[str, Any]:
    n, a, tau, p = arguments
    equilibria = enumerate_equilibria(MeanFieldParameters(n, a, tau, p))
    stable = [item for item in equilibria if item.stability != "unstable"]
    if not stable:
        stable = equilibria
    optimistic = min(stable, key=lambda item: item.mean_pre_aoii)
    pessimistic = max(stable, key=lambda item: item.mean_pre_aoii)
    closure = solve_active_count_closure(n, a, tau, p)
    return {
        "n": n,
        "a": a,
        "tau": tau,
        "p": p,
        "root_count": len(equilibria),
        "stable_root_count": len(stable),
        "first_order_optimistic_aoii": optimistic.mean_pre_aoii,
        "first_order_pessimistic_aoii": pessimistic.mean_pre_aoii,
        "first_order_optimistic_q": optimistic.q,
        "active_count_aoii": closure.mean_pre_aoii,
        "active_count_q": closure.q,
        "active_count_entry_residual": closure.entry_residual,
        "active_count_stationarity_residual": closure.stationarity_residual_l1,
    }


def _evaluate_grid(
    n: int, a: float, tau_grid: list[int], p_grid: list[float]
) -> list[dict[str, Any]]:
    arguments = [(n, a, tau, p) for tau in tau_grid for p in p_grid]
    workers = min(12, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_analytical_candidate, arguments, chunksize=2))


def _boundary(record: dict[str, Any], maximum_tau: int) -> str:
    if float(record["p"]) in (0.0, 1.0):
        return "physical_probability_boundary"
    if int(record["tau"]) == 1:
        return "structural_tau_one"
    if int(record["tau"]) == maximum_tau:
        return "unresolved"
    return "interior"


def main() -> None:
    protocol = load_protocol()
    protocol_sha256 = canonical_hash(protocol)
    implementation_sha256 = implementation_hash()
    selected = json.loads(
        (SUMMARY_DIR / "phase4_selected_policies.json").read_text(encoding="utf-8")
    )
    if selected["protocol_sha256"] != protocol_sha256:
        raise SystemExit("selected-policy archive and protocol hash differ")
    if selected["implementation_sha256"] != implementation_sha256:
        raise SystemExit("selected-policy archive and implementation hash differ")

    case_ids = ["n100_a001", "n100_a002", "n100_a005", "n100_a010", "n100_a020"]
    tau_grid = [int(value) for value in protocol["tau_grid"]]
    p_grid = [float(value) for value in protocol["p_grid"]]
    prediction_rows: list[dict[str, Any]] = []
    evaluation_raw: list[dict[str, Any]] = []
    evaluation_summary: list[dict[str, Any]] = []
    selector_effects: list[dict[str, Any]] = []
    selector_records: list[dict[str, Any]] = []
    source_pairing_max = 0.0
    active_residual_max = 0.0
    unresolved: list[str] = []

    for case_id in case_ids:
        case_index = next(
            index for index, item in enumerate(protocol["main_cases"]) if item["id"] == case_id
        )
        case = protocol["main_cases"][case_index]
        a = float(case["a01"])
        print(f"[Phase 4 selector] analytical grid {case_id}", flush=True)
        rows = _evaluate_grid(int(case["n"]), a, tau_grid, p_grid)
        maximum_tau = max(tau_grid)
        first_selected = min(rows, key=lambda row: row["first_order_optimistic_aoii"])
        active_selected = min(rows, key=lambda row: row["active_count_aoii"])
        if any(
            int(record["tau"]) == maximum_tau and float(record["p"]) != 0.0
            for record in (first_selected, active_selected)
        ):
            extension = [768, 1024, 1536, 2048]
            extra = _evaluate_grid(int(case["n"]), a, extension, p_grid)
            rows.extend(extra)
            maximum_tau = max(extension)
            first_selected = min(rows, key=lambda row: row["first_order_optimistic_aoii"])
            active_selected = min(rows, key=lambda row: row["active_count_aoii"])

        for row in rows:
            row["case_id"] = case_id
            row["protocol_sha256"] = protocol_sha256
            row["implementation_sha256"] = implementation_sha256
        prediction_rows.extend(rows)
        active_residual_max = max(
            active_residual_max,
            max(
                max(row["active_count_entry_residual"], row["active_count_stationarity_residual"])
                for row in rows
            ),
        )

        simulation_policy = policy_from_dict(
            selected["cases"][case_id]["policies"]["flat_mta"],
            name="simulation_selected",
        )
        first_policy = flat_mta(
            "first_order_selected",
            int(first_selected["tau"]),
            float(first_selected["p"]),
        )
        active_policy = flat_mta(
            "active_count_selected",
            int(active_selected["tau"]),
            float(active_selected["p"]),
        )
        boundaries = {
            "first_order_selected": _boundary(first_selected, maximum_tau),
            "active_count_selected": _boundary(active_selected, maximum_tau),
            "simulation_selected": selected["cases"][case_id]["boundary_status"]["flat_mta"],
        }
        unresolved.extend(
            f"{case_id}:{name}" for name, status in boundaries.items() if status == "unresolved"
        )
        evaluation = simulation_config(
            case,
            protocol["main_evaluation"],
            seed_offset=10_000 * case_index,
        )
        result = simulate_policy_batch(
            (
                PolicyExperiment("simulation_selected", simulation_policy),
                PolicyExperiment("first_order_selected", first_policy),
                PolicyExperiment("active_count_selected", active_policy),
            ),
            evaluation,
        )
        raw = result_rows(
            result,
            evaluation,
            case_id=case_id,
            stage="selector_crossover_evaluation",
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
            objective="selector_regret",
        )
        for row in raw:
            row["boundary_status"] = boundaries[row["experiment_name"]]
        evaluation_raw.extend(raw)
        evaluation_summary.extend(
            summarize_rows(raw, ("case_id", "experiment_name", "boundary_status"))
        )
        source_pairing_max = max(
            source_pairing_max,
            float(
                np.max(
                    np.abs(
                        result.source_one_probability
                        - result.source_one_probability[[0], :]
                    )
                )
            ),
        )
        reference = result.mean_pre_aoii[0]
        for index, name in enumerate(result.names[1:], start=1):
            relative_regret = result.mean_pre_aoii[index] / reference - 1.0
            absolute_regret = result.mean_pre_aoii[index] - reference
            relative = confidence_interval(relative_regret)
            absolute = confidence_interval(absolute_regret)
            selector_effects.append(
                {
                    "case_id": case_id,
                    "a": a,
                    "selector": name,
                    "relative_regret_mean": relative[0],
                    "relative_regret_ci_low": relative[1],
                    "relative_regret_ci_high": relative[2],
                    "absolute_regret_mean": absolute[0],
                    "absolute_regret_ci_low": absolute[1],
                    "absolute_regret_ci_high": absolute[2],
                }
            )

        selector_records.append(
            {
                "case_id": case_id,
                "a": a,
                "simulation_selected": policy_dict(simulation_policy),
                "first_order_selected": {
                    "policy": policy_dict(first_policy),
                    "prediction": first_selected,
                },
                "active_count_selected": {
                    "policy": policy_dict(active_policy),
                    "prediction": active_selected,
                },
                "boundary_status": boundaries,
            }
        )

    gate = {
        "case_count": len(case_ids),
        "source_pairing_max_absolute_difference": source_pairing_max,
        "max_active_count_residual": active_residual_max,
        "unresolved_boundary_selections": unresolved,
        "all_evaluations_have_20_rows": all(
            row["replicas"] == int(protocol["main_evaluation"]["replicas"])
            for row in evaluation_summary
        ),
    }
    gate["passed"] = bool(
        source_pairing_max == 0.0
        and active_residual_max < 1e-8
        and not unresolved
        and gate["all_evaluations_have_20_rows"]
    )

    write_csv(SUMMARY_DIR / "phase4_selector_predictions.csv", prediction_rows)
    write_csv(RAW_DIR / "phase4_selector_evaluation_raw.csv", evaluation_raw)
    write_csv(SUMMARY_DIR / "phase4_selector_evaluation_summary.csv", evaluation_summary)
    write_csv(SUMMARY_DIR / "phase4_selector_effects.csv", selector_effects)
    write_json(
        SUMMARY_DIR / "phase4_selector_crossover.json",
        {
            "timing_convention": protocol["timing_convention"],
            "protocol_sha256": protocol_sha256,
            "implementation_sha256": implementation_sha256,
            "first_order_selector_note": (
                "When multiple stable roots exist, the first-order selector uses the stable root "
                "with the smallest predicted AoII; this is an explicitly optimistic comparator."
            ),
            "gate": gate,
            "selectors": selector_records,
            "evaluation_summary": evaluation_summary,
            "paired_selector_effects": selector_effects,
        },
    )
    print(json.dumps(gate, indent=2), flush=True)
    if not gate["passed"]:
        raise SystemExit("Phase 4 selector-crossover gate failed")


if __name__ == "__main__":
    main()
