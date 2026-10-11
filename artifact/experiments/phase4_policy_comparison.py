"""Independent tuning/evaluation for Phase 4 policies and energy accounting."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mta_revision.policy_simulator import (
    PolicyExperiment,
    PolicySpec,
    aoi_threshold,
    aoii_schedule,
    flat_mta,
    random_aloha,
    random_reactive_hybrid,
    simulate_policy_batch,
    transition_reactive,
)

from phase4_common import (
    CONFIG_PATH,
    RAW_DIR,
    SUMMARY_DIR,
    canonical_hash,
    confidence_interval,
    implementation_hash,
    load_protocol,
    metric_summary,
    policy_dict,
    policy_from_dict,
    result_rows,
    simulation_config,
    summarize_rows,
    write_csv,
    write_json,
)


def _unique(values: Iterable[float], digits: int = 8) -> list[float]:
    return sorted({round(float(value), digits) for value in values if 0.0 <= value <= 1.0})


def _policy_signature(policy: PolicySpec) -> str:
    payload = policy_dict(policy)
    payload.pop("name", None)
    payload.pop("parameter_count", None)
    payload.pop("feedback_required", None)
    return canonical_hash(payload)


def _deduplicate(policies: Iterable[PolicySpec]) -> list[PolicySpec]:
    output: list[PolicySpec] = []
    seen: set[str] = set()
    for policy in policies:
        signature = _policy_signature(policy)
        if signature not in seen:
            seen.add(signature)
            output.append(policy)
    return output


def _renamed(policy: PolicySpec, name: str) -> PolicySpec:
    return policy_from_dict(policy_dict(policy), name=name)


def _evaluate_candidates(
    case_id: str,
    stage: str,
    policies: list[PolicySpec],
    simulation,
    objective_attribute: str,
    implementation_sha256: str,
    protocol_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    experiments = tuple(
        PolicyExperiment(f"{stage}_{index:04d}", policy)
        for index, policy in enumerate(policies)
    )
    result = simulate_policy_batch(experiments, simulation)
    raw = result_rows(
        result,
        simulation,
        case_id=case_id,
        stage=stage,
        implementation_sha256=implementation_sha256,
        protocol_sha256=protocol_sha256,
        objective=objective_attribute,
    )
    objective = np.asarray(getattr(result, objective_attribute), dtype=np.float64)
    records: list[dict[str, Any]] = []
    for index, policy in enumerate(policies):
        records.append(
            {
                "policy": policy,
                "stage": stage,
                "objective_mean": float(np.nanmean(objective[index])),
                "objective_values": objective[index].copy(),
            }
        )
    return records, raw


def _select(records: list[dict[str, Any]], predicate=None) -> dict[str, Any]:
    candidates = records if predicate is None else [row for row in records if predicate(row)]
    if not candidates:
        raise RuntimeError("selection predicate removed every candidate")
    return min(candidates, key=lambda row: (row["objective_mean"], _policy_signature(row["policy"])))


def _local_threshold_grid(tau: int) -> list[int]:
    if tau <= 16:
        return list(range(max(1, tau - 5), tau + 6))
    step = max(1, tau // 12)
    return sorted({max(1, tau + offset * step) for offset in range(-4, 5)})


def _local_probability_grid(p: float, broad: Iterable[float]) -> list[float]:
    values = list(broad)
    values.extend(p * multiplier for multiplier in (0.5, 0.7, 0.85, 1.0, 1.15, 1.35, 1.7))
    values.extend((p - 0.02, p - 0.01, p + 0.01, p + 0.02))
    return _unique(values)


def _tune_threshold_policy(
    *,
    case: dict[str, Any],
    kind: str,
    tau_grid: list[int],
    p_grid: list[float],
    simulation,
    implementation_sha256: str,
    protocol_sha256: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], int]:
    constructor = flat_mta if kind == "mta" else aoi_threshold
    records: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    policies = _deduplicate(
        constructor(f"{kind}_t{tau}_p{p:g}", tau, p)
        for tau in tau_grid
        for p in p_grid
    )
    batch, rows = _evaluate_candidates(
        case["id"],
        f"{kind}_coarse",
        policies,
        simulation,
        "mean_pre_aoii",
        implementation_sha256,
        protocol_sha256,
    )
    records.extend(batch)
    raw.extend(rows)
    best = _select(records)
    maximum_tau = max(tau_grid)

    extension_round = 0
    while (
        best["policy"].tau == maximum_tau
        and best["policy"].p != 0.0
        and maximum_tau < 2048
    ):
        extension_round += 1
        extended = sorted({int(math.ceil(maximum_tau * 1.5)), maximum_tau * 2})
        policies = [
            constructor(f"{kind}_t{tau}_p{p:g}", tau, p)
            for tau in extended
            for p in p_grid
        ]
        batch, rows = _evaluate_candidates(
            case["id"],
            f"{kind}_extension_{extension_round}",
            policies,
            simulation,
            "mean_pre_aoii",
            implementation_sha256,
            protocol_sha256,
        )
        records.extend(batch)
        raw.extend(rows)
        maximum_tau = max(extended)
        best = _select(records)

    local_taus = _local_threshold_grid(best["policy"].tau)
    local_ps = _local_probability_grid(best["policy"].p, p_grid)
    policies = _deduplicate(
        constructor(f"{kind}_local_t{tau}_p{p:g}", tau, p)
        for tau in local_taus
        for p in local_ps
    )
    batch, rows = _evaluate_candidates(
        case["id"],
        f"{kind}_refine",
        policies,
        simulation,
        "mean_pre_aoii",
        implementation_sha256,
        protocol_sha256,
    )
    records.extend(batch)
    raw.extend(rows)
    best = _select(records)
    return best, records, raw, maximum_tau


def _boundary_status(policy: PolicySpec, maximum_tau: int | None = None) -> str:
    probabilities: list[float]
    if policy.kind in {"mta", "aoi_threshold", "random"}:
        probabilities = [policy.p]
    elif policy.kind == "transition_reactive":
        probabilities = [policy.p_change]
    elif policy.kind == "hybrid":
        probabilities = [policy.p_change, policy.p_idle]
    else:
        probabilities = list(policy.schedule_probabilities)
    if policy.kind in {"mta", "aoi_threshold"} and policy.p == 0.0:
        return "physical_probability_boundary"
    if policy.kind == "mta" and policy.tau == 1:
        return "structural_tau_one"
    if maximum_tau is not None and policy.tau == maximum_tau:
        return "unresolved"
    if any(value in (0.0, 1.0) for value in probabilities):
        return "physical_probability_boundary"
    return "interior"


def _simple_tune(
    *,
    case: dict[str, Any],
    label: str,
    policies: list[PolicySpec],
    simulation,
    implementation_sha256: str,
    protocol_sha256: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    records, raw = _evaluate_candidates(
        case["id"],
        f"{label}_coarse",
        _deduplicate(policies),
        simulation,
        "mean_pre_aoii",
        implementation_sha256,
        protocol_sha256,
    )
    return _select(records), records, raw


def _paired_effects(result, case_id: str, reference_index: int = 0) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    reference = result.mean_pre_aoii[reference_index]
    for index, name in enumerate(result.names):
        if index == reference_index:
            continue
        difference = result.mean_pre_aoii[index] - reference
        relative = np.divide(
            result.mean_pre_aoii[index] - reference,
            result.mean_pre_aoii[index],
            out=np.full_like(reference, np.nan),
            where=result.mean_pre_aoii[index] != 0.0,
        )
        diff_mean, diff_low, diff_high = confidence_interval(difference)
        rel_mean, rel_low, rel_high = confidence_interval(relative)
        output.append(
            {
                "case_id": case_id,
                "reference": result.names[reference_index],
                "comparator": name,
                "comparator_minus_reference_aoii_mean": diff_mean,
                "comparator_minus_reference_aoii_ci_low": diff_low,
                "comparator_minus_reference_aoii_ci_high": diff_high,
                "reference_relative_reduction_mean": rel_mean,
                "reference_relative_reduction_ci_low": rel_low,
                "reference_relative_reduction_ci_high": rel_high,
            }
        )
    return output


def _two_segment_candidates(flat: PolicySpec, probability_grid: list[float]) -> list[PolicySpec]:
    tau = flat.tau
    tau_values = sorted(
        {
            1,
            max(1, tau // 2),
            max(1, int(round(0.75 * tau))),
            tau,
            max(1, int(round(1.25 * tau))),
            max(1, int(round(1.5 * tau))),
            max(1, 2 * tau),
        }
    )
    probabilities = _unique(list(probability_grid) + [flat.p])
    candidates = [
        aoii_schedule(
            f"two_segment_t{threshold}_p{first:g}_{second:g}",
            (threshold, 2 * threshold),
            (first, second),
        )
        for threshold in tau_values
        for first in probabilities
        for second in probabilities
    ]
    candidates.append(
        aoii_schedule("two_segment_embedded_flat", (tau, 2 * tau), (flat.p, flat.p))
    )
    return _deduplicate(candidates)


def _multi_bin_edges(tau: int) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                1,
                max(2, tau // 2),
                max(1, tau),
                max(2, 2 * tau),
                max(4, 4 * tau),
            }
        )
    )


def _initial_multibin(flat: PolicySpec) -> PolicySpec:
    edges = _multi_bin_edges(flat.tau)
    probabilities = tuple(0.0 if edge < flat.tau else flat.p for edge in edges)
    return aoii_schedule("multibin_initial_flat", edges, probabilities)


def _coordinate_descent_multibin(
    case: dict[str, Any],
    flat: PolicySpec,
    probability_grid: list[float],
    simulation,
    implementation_sha256: str,
    protocol_sha256: str,
) -> tuple[PolicySpec, dict[str, Any], list[dict[str, Any]]]:
    current = _initial_multibin(flat)
    candidates_grid = _unique(list(probability_grid) + [flat.p])
    raw: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    converged = False
    for sweep in range(1, 4):
        changed = False
        for coordinate in range(len(current.schedule_edges)):
            candidates: list[PolicySpec] = []
            for probability in candidates_grid:
                values = list(current.schedule_probabilities)
                values[coordinate] = probability
                candidates.append(
                    aoii_schedule(
                        f"multibin_s{sweep}_c{coordinate}_p{probability:g}",
                        current.schedule_edges,
                        values,
                    )
                )
            records, rows = _evaluate_candidates(
                case["id"],
                f"multibin_sweep_{sweep}_coordinate_{coordinate}",
                _deduplicate(candidates),
                simulation,
                "mean_pre_aoii",
                implementation_sha256,
                protocol_sha256,
            )
            raw.extend(rows)
            selected = _select(records)
            selected_policy = selected["policy"]
            before = _policy_signature(current)
            current = _renamed(selected_policy, f"multibin_after_s{sweep}_c{coordinate}")
            changed = changed or _policy_signature(current) != before
            history.append(
                {
                    "sweep": sweep,
                    "coordinate": coordinate,
                    "selected_probability": current.schedule_probabilities[coordinate],
                    "objective_mean": selected["objective_mean"],
                }
            )
        if not changed:
            converged = True
            break
    return (
        _renamed(current, "multi_bin_aoii"),
        {
            "converged": converged,
            "completed_sweeps": sweep,
            "history": history,
            "edges": list(current.schedule_edges),
        },
        raw,
    )


def main() -> None:
    protocol = load_protocol()
    protocol_sha256 = canonical_hash(protocol)
    implementation_sha256 = implementation_hash()
    tuning_raw: list[dict[str, Any]] = []
    evaluation_raw: list[dict[str, Any]] = []
    rich_tuning_raw: list[dict[str, Any]] = []
    rich_evaluation_raw: list[dict[str, Any]] = []
    policy_summaries: list[dict[str, Any]] = []
    rich_summaries: list[dict[str, Any]] = []
    paired_effects: list[dict[str, Any]] = []
    rich_paired_effects: list[dict[str, Any]] = []
    energy_sensitivity: list[dict[str, Any]] = []
    selected: dict[str, Any] = {}
    main_results: dict[str, Any] = {}
    tune_seed_set: set[int] = set()
    evaluation_seed_set: set[int] = set()
    source_pairing_max = 0.0
    flat_embedding_max = 0.0
    unresolved_boundaries: list[str] = []

    tau_grid = [int(value) for value in protocol["tau_grid"]]
    p_grid = [float(value) for value in protocol["p_grid"]]
    change_grid = [float(value) for value in protocol["change_probability_grid"]]

    for case_index, case in enumerate(protocol["main_cases"]):
        case_id = case["id"]
        print(f"[Phase 4 policy] tuning {case_id}", flush=True)
        tuning = simulation_config(
            case,
            protocol["tuning"],
            seed_offset=10_000 * case_index,
        )
        tune_seed_set.update(
            tuning.seed_base + 104_729 * (index + 1) for index in range(tuning.replicas)
        )

        mta_best, mta_records, rows, mta_max_tau = _tune_threshold_policy(
            case=case,
            kind="mta",
            tau_grid=tau_grid,
            p_grid=p_grid,
            simulation=tuning,
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
        )
        tuning_raw.extend(rows)
        reactive_best = _select(
            mta_records, lambda record: record["policy"].tau == 1
        )

        aoi_best, _, rows, aoi_max_tau = _tune_threshold_policy(
            case=case,
            kind="aoi_threshold",
            tau_grid=tau_grid,
            p_grid=p_grid,
            simulation=tuning,
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
        )
        tuning_raw.extend(rows)

        random_probabilities = _unique(
            multiplier / int(case["n"])
            for multiplier in protocol["random_load_multipliers"]
        )
        random_best, _, rows = _simple_tune(
            case=case,
            label="random",
            policies=[random_aloha(f"random_p{p:g}", p) for p in random_probabilities],
            simulation=tuning,
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
        )
        tuning_raw.extend(rows)

        transition_best, _, rows = _simple_tune(
            case=case,
            label="transition_reactive",
            policies=[
                transition_reactive(f"transition_p{p:g}", p) for p in change_grid
            ],
            simulation=tuning,
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
        )
        tuning_raw.extend(rows)

        idle_grid = _unique(
            multiplier / int(case["n"])
            for multiplier in protocol["idle_load_multipliers"]
        )
        hybrid_best, _, rows = _simple_tune(
            case=case,
            label="hybrid",
            policies=[
                random_reactive_hybrid(
                    f"hybrid_pc{change:g}_pi{idle:g}", change, idle
                )
                for change in change_grid
                for idle in idle_grid
            ],
            simulation=tuning,
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
        )
        tuning_raw.extend(rows)

        policies = {
            "flat_mta": _renamed(mta_best["policy"], "flat_mta"),
            "persistent_reactive": _renamed(
                reactive_best["policy"], "persistent_reactive"
            ),
            "aoi_threshold": _renamed(aoi_best["policy"], "aoi_threshold"),
            "random_aloha": _renamed(random_best["policy"], "random_aloha"),
            "transition_reactive": _renamed(
                transition_best["policy"], "transition_reactive"
            ),
            "random_reactive_hybrid": _renamed(
                hybrid_best["policy"], "random_reactive_hybrid"
            ),
        }
        boundaries = {
            "flat_mta": _boundary_status(policies["flat_mta"], mta_max_tau),
            "persistent_reactive": _boundary_status(policies["persistent_reactive"]),
            "aoi_threshold": _boundary_status(policies["aoi_threshold"], aoi_max_tau),
            "random_aloha": _boundary_status(policies["random_aloha"]),
            "transition_reactive": _boundary_status(policies["transition_reactive"]),
            "random_reactive_hybrid": _boundary_status(
                policies["random_reactive_hybrid"]
            ),
        }
        unresolved_boundaries.extend(
            f"{case_id}:{name}" for name, status in boundaries.items() if status == "unresolved"
        )

        evaluation = simulation_config(
            case,
            protocol["main_evaluation"],
            seed_offset=10_000 * case_index,
        )
        evaluation_seed_set.update(
            evaluation.seed_base + 104_729 * (index + 1)
            for index in range(evaluation.replicas)
        )
        experiments = tuple(
            PolicyExperiment(name, policy) for name, policy in policies.items()
        )
        result = simulate_policy_batch(experiments, evaluation)
        main_results[case_id] = (result, evaluation)
        rows = result_rows(
            result,
            evaluation,
            case_id=case_id,
            stage="main_evaluation",
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
            objective="independent_evaluation",
        )
        evaluation_raw.extend(rows)
        case_summary = summarize_rows(rows, ("case_id", "experiment_name"))
        for row in case_summary:
            row["boundary_status"] = boundaries[row["experiment_name"]]
        policy_summaries.extend(case_summary)
        paired_effects.extend(_paired_effects(result, case_id))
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

        selected[case_id] = {
            "case": case,
            "policies": {name: policy_dict(policy) for name, policy in policies.items()},
            "boundary_status": boundaries,
            "tuning_objective_mean": {
                "flat_mta": mta_best["objective_mean"],
                "persistent_reactive": reactive_best["objective_mean"],
                "aoi_threshold": aoi_best["objective_mean"],
                "random_aloha": random_best["objective_mean"],
                "transition_reactive": transition_best["objective_mean"],
                "random_reactive_hybrid": hybrid_best["objective_mean"],
            },
        }

        device_slots = (evaluation.slots - evaluation.burn) * evaluation.n
        for rx_ratio in protocol["energy"]["rx_tx_ratios"]:
            for idle_ratio in protocol["energy"]["idle_tx_ratios"]:
                normalized = result.normalized_energy(
                    rx_tx_ratio=float(rx_ratio),
                    idle_tx_ratio=float(idle_ratio),
                    observed_device_slots=device_slots,
                )
                total = normalized * device_slots
                per_correction = np.divide(
                    total,
                    result.semantic_corrections,
                    out=np.full_like(total, np.inf),
                    where=result.semantic_corrections > 0,
                )
                for policy_index, name in enumerate(result.names):
                    energy_record = {
                        "case_id": case_id,
                        "policy": name,
                        "rx_tx_ratio": rx_ratio,
                        "idle_tx_ratio": idle_ratio,
                    }
                    energy_record.update(
                        metric_summary(
                            normalized[policy_index], "energy_per_device_slot"
                        )
                    )
                    energy_record.update(
                        metric_summary(
                            per_correction[policy_index], "energy_per_correction"
                        )
                    )
                    energy_sensitivity.append(energy_record)

        print(
            f"  selected MTA tau={policies['flat_mta'].tau}, p={policies['flat_mta'].p:g}; "
            f"AoII={float(result.mean_pre_aoii[0].mean()):.4f}",
            flush=True,
        )

    for case_index, case_id in enumerate(protocol["rich_policy_case_ids"]):
        case = next(item for item in protocol["main_cases"] if item["id"] == case_id)
        flat = policy_from_dict(selected[case_id]["policies"]["flat_mta"], name="flat_mta")
        tuning = simulation_config(
            case,
            protocol["tuning"],
            seed_offset=10_000 * protocol["main_cases"].index(case),
        )
        probability_grid = [float(value) for value in protocol["schedule_probability_grid"]]
        print(f"[Phase 4 rich policy] tuning {case_id}", flush=True)
        candidates = _two_segment_candidates(flat, probability_grid)
        records, rows = _evaluate_candidates(
            case_id,
            "two_segment_tuning",
            candidates,
            tuning,
            "mean_pre_aoii",
            implementation_sha256,
            protocol_sha256,
        )
        rich_tuning_raw.extend(rows)
        two_segment_record = _select(records)
        two_segment = _renamed(two_segment_record["policy"], "two_segment_aoii")
        multi_bin, convergence, rows = _coordinate_descent_multibin(
            case,
            flat,
            probability_grid,
            tuning,
            implementation_sha256,
            protocol_sha256,
        )
        rich_tuning_raw.extend(rows)

        flat_signature = _policy_signature(
            aoii_schedule(
                "embedded",
                (flat.tau, 2 * flat.tau),
                (flat.p, flat.p),
            )
        )
        flat_contained = any(_policy_signature(policy) == flat_signature for policy in candidates)
        evaluation = simulation_config(
            case,
            protocol["main_evaluation"],
            seed_offset=10_000 * protocol["main_cases"].index(case),
        )
        result = simulate_policy_batch(
            (
                PolicyExperiment("flat_mta", flat),
                PolicyExperiment("two_segment_aoii", two_segment),
                PolicyExperiment("multi_bin_aoii", multi_bin),
            ),
            evaluation,
        )
        rows = result_rows(
            result,
            evaluation,
            case_id=case_id,
            stage="rich_policy_evaluation",
            implementation_sha256=implementation_sha256,
            protocol_sha256=protocol_sha256,
            objective="independent_evaluation",
        )
        rich_evaluation_raw.extend(rows)
        rich_summaries.extend(summarize_rows(rows, ("case_id", "experiment_name")))
        rich_paired_effects.extend(_paired_effects(result, case_id))
        main_flat = main_results[case_id][0].mean_pre_aoii[0]
        flat_embedding_max = max(
            flat_embedding_max,
            float(np.max(np.abs(main_flat - result.mean_pre_aoii[0]))),
        )
        selected[case_id]["rich_policies"] = {
            "two_segment_aoii": policy_dict(two_segment),
            "multi_bin_aoii": policy_dict(multi_bin),
            "two_segment_tuning_objective_mean": two_segment_record["objective_mean"],
            "flat_schedule_contained": flat_contained,
            "multi_bin_coordinate_descent": convergence,
        }

    disjoint_seeds = tune_seed_set.isdisjoint(evaluation_seed_set)
    evaluation_rows_per_policy = {}
    for row in policy_summaries:
        evaluation_rows_per_policy[f"{row['case_id']}:{row['experiment_name']}"] = row[
            "replicas"
        ]
    gate = {
        "source_pairing_max_absolute_difference": source_pairing_max,
        "flat_embedding_max_absolute_difference": flat_embedding_max,
        "tuning_evaluation_seeds_disjoint": disjoint_seeds,
        "unresolved_boundary_selections": unresolved_boundaries,
        "all_main_evaluations_have_20_rows": all(
            count == int(protocol["main_evaluation"]["replicas"])
            for count in evaluation_rows_per_policy.values()
        ),
        "all_rich_sets_contain_flat_schedule": all(
            selected[case_id]["rich_policies"]["flat_schedule_contained"]
            for case_id in protocol["rich_policy_case_ids"]
        ),
    }
    gate["passed"] = bool(
        gate["source_pairing_max_absolute_difference"] == 0.0
        and gate["flat_embedding_max_absolute_difference"] == 0.0
        and gate["tuning_evaluation_seeds_disjoint"]
        and not gate["unresolved_boundary_selections"]
        and gate["all_main_evaluations_have_20_rows"]
        and gate["all_rich_sets_contain_flat_schedule"]
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(RAW_DIR / "phase4_policy_tuning_raw.csv", tuning_raw)
    write_csv(RAW_DIR / "phase4_policy_evaluation_raw.csv", evaluation_raw)
    write_csv(RAW_DIR / "phase4_rich_policy_tuning_raw.csv", rich_tuning_raw)
    write_csv(RAW_DIR / "phase4_rich_policy_evaluation_raw.csv", rich_evaluation_raw)
    write_csv(SUMMARY_DIR / "phase4_policy_summary.csv", policy_summaries)
    write_csv(SUMMARY_DIR / "phase4_rich_policy_summary.csv", rich_summaries)
    write_csv(SUMMARY_DIR / "phase4_energy_sensitivity.csv", energy_sensitivity)
    selected_payload = {
        "timing_convention": protocol["timing_convention"],
        "protocol_sha256": protocol_sha256,
        "implementation_sha256": implementation_sha256,
        "cases": selected,
    }
    write_json(SUMMARY_DIR / "phase4_selected_policies.json", selected_payload)
    write_json(
        SUMMARY_DIR / "phase4_policy_comparison.json",
        {
            "timing_convention": protocol["timing_convention"],
            "protocol_sha256": protocol_sha256,
            "implementation_sha256": implementation_sha256,
            "gate": gate,
            "policy_summary": policy_summaries,
            "paired_effects": paired_effects,
            "rich_policy_summary": rich_summaries,
            "rich_paired_effects": rich_paired_effects,
            "energy_sensitivity": energy_sensitivity,
        },
    )
    print(json.dumps(gate, indent=2), flush=True)
    if not gate["passed"]:
        raise SystemExit("Phase 4 policy-comparison gate failed")


if __name__ == "__main__":
    main()
