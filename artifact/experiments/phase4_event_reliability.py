"""Critical-event reliability and cost--miss--energy trade-off experiment."""

from __future__ import annotations

import json
import math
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
    flat_mta,
    random_aloha,
    random_reactive_hybrid,
    simulate_policy_batch,
    transition_reactive,
)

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


def _signature(policy: PolicySpec) -> str:
    payload = policy_dict(policy)
    payload.pop("name", None)
    payload.pop("parameter_count", None)
    payload.pop("feedback_required", None)
    return canonical_hash(payload)


def _deduplicate(policies: Iterable[PolicySpec]) -> list[PolicySpec]:
    output: list[PolicySpec] = []
    seen: set[str] = set()
    for policy in policies:
        signature = _signature(policy)
        if signature not in seen:
            seen.add(signature)
            output.append(policy)
    return output


def _renamed(policy: PolicySpec, name: str) -> PolicySpec:
    return policy_from_dict(policy_dict(policy), name=name)


def _evaluate(
    case_id: str,
    stage: str,
    policies: list[PolicySpec],
    simulation,
    implementation_sha256: str,
    protocol_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    result = simulate_policy_batch(
        tuple(
            PolicyExperiment(f"{stage}_{index:04d}", policy, track_events=True)
            for index, policy in enumerate(policies)
        ),
        simulation,
    )
    raw = result_rows(
        result,
        simulation,
        case_id=case_id,
        stage=stage,
        implementation_sha256=implementation_sha256,
        protocol_sha256=protocol_sha256,
        objective="weighted_aoii_and_event_reliability",
    )
    device_slots = (simulation.slots - simulation.burn) * simulation.n
    energy = (
        result.attempts + 0.1 * (result.feedback_listens + result.beacon_listens)
    ) / device_slots
    records: list[dict[str, Any]] = []
    for index, policy in enumerate(policies):
        records.append(
            {
                "policy": policy,
                "weighted_cost_mean": float(result.mean_weighted_pre_aoii[index].mean()),
                "miss_mean": float(result.event_missed_detection_probability[index].mean()),
                "conditional_miss_mean": float(
                    result.conditional_event_miss_probability[index].mean()
                ),
                "energy_mean": float(energy[index].mean()),
                "weighted_cost_values": result.mean_weighted_pre_aoii[index].copy(),
                "miss_values": result.event_missed_detection_probability[index].copy(),
                "energy_values": energy[index].copy(),
            }
        )
    return records, raw


def _best(records: list[dict[str, Any]], metric: str, predicate=None) -> dict[str, Any]:
    candidates = records if predicate is None else [item for item in records if predicate(item)]
    if not candidates:
        raise RuntimeError("no event-tuning candidate satisfies the selection predicate")
    return min(candidates, key=lambda item: (item[metric], _signature(item["policy"])))


def _pareto(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for candidate in records:
        vector = np.asarray(
            [
                candidate["weighted_cost_mean"],
                candidate["miss_mean"],
                candidate["energy_mean"],
            ]
        )
        dominated = False
        for other in records:
            if other is candidate:
                continue
            other_vector = np.asarray(
                [other["weighted_cost_mean"], other["miss_mean"], other["energy_mean"]]
            )
            if np.all(other_vector <= vector) and np.any(other_vector < vector):
                dominated = True
                break
        if not dominated:
            output.append(candidate)
    return output


def _downsample_pareto(
    records: list[dict[str, Any]], mandatory: list[dict[str, Any]], limit: int = 10
) -> list[dict[str, Any]]:
    frontier = sorted(_pareto(records), key=lambda item: item["miss_mean"])
    selected: dict[str, dict[str, Any]] = {
        _signature(item["policy"]): item for item in mandatory
    }
    remaining = max(0, limit - len(selected))
    if frontier and remaining:
        indices = np.linspace(0, len(frontier) - 1, min(remaining, len(frontier))).round().astype(int)
        for index in indices:
            selected[_signature(frontier[int(index)]["policy"])] = frontier[int(index)]
    return list(selected.values())


def _boundary(policy: PolicySpec, maximum_tau: int | None = None) -> str:
    if policy.kind in {"mta", "aoi_threshold"} and policy.p == 0.0:
        return "physical_probability_boundary"
    if policy.kind == "mta" and policy.tau == 1:
        return "structural_tau_one"
    if maximum_tau is not None and policy.tau == maximum_tau:
        return "unresolved"
    probabilities = (
        [policy.p]
        if policy.kind in {"mta", "aoi_threshold", "random"}
        else [policy.p_change, policy.p_idle]
        if policy.kind == "hybrid"
        else [policy.p_change]
    )
    if any(value in (0.0, 1.0) for value in probabilities):
        return "physical_probability_boundary"
    return "interior"


def main() -> None:
    protocol = load_protocol()
    protocol_sha256 = canonical_hash(protocol)
    implementation_sha256 = implementation_hash()
    event_case = protocol["event_case"]
    case_id = event_case["id"]
    tuning = simulation_config(
        event_case,
        protocol["event_tuning"],
        weight_zero=float(event_case["weight_zero"]),
        weight_one=float(event_case["weight_one"]),
    )
    tau_grid = [int(value) for value in event_case["tau_grid"]]
    p_grid = [float(value) for value in event_case["p_grid"]]
    tuning_raw: list[dict[str, Any]] = []

    print("[Phase 4 events] tuning MTA grid", flush=True)
    mta_policies = _deduplicate(
        flat_mta(f"event_mta_t{tau}_p{p:g}", tau, p)
        for tau in tau_grid
        for p in p_grid
    )
    mta_records, rows = _evaluate(
        case_id,
        "event_mta_tuning",
        mta_policies,
        tuning,
        implementation_sha256,
        protocol_sha256,
    )
    tuning_raw.extend(rows)
    mta_cost = _best(mta_records, "weighted_cost_mean")
    mta_miss = _best(mta_records, "miss_mean")
    maximum_mta_tau = max(tau_grid)
    if any(
        record["policy"].tau == maximum_mta_tau and record["policy"].p != 0.0
        for record in (mta_cost, mta_miss)
    ):
        extended_taus = [96, 128, 192, 256, 384, 512]
        records, rows = _evaluate(
            case_id,
            "event_mta_extension",
            [
                flat_mta(f"event_mta_t{tau}_p{p:g}", tau, p)
                for tau in extended_taus
                for p in p_grid
            ],
            tuning,
            implementation_sha256,
            protocol_sha256,
        )
        mta_records.extend(records)
        tuning_raw.extend(rows)
        maximum_mta_tau = max(extended_taus)
        mta_cost = _best(mta_records, "weighted_cost_mean")
        mta_miss = _best(mta_records, "miss_mean")
    mta_energy = _best(mta_records, "energy_mean")

    print("[Phase 4 events] tuning comparison policies", flush=True)
    aoi_policies = _deduplicate(
        aoi_threshold(f"event_aoi_t{tau}_p{p:g}", tau, p)
        for tau in tau_grid
        for p in p_grid
    )
    aoi_records, rows = _evaluate(
        case_id,
        "event_aoi_tuning",
        aoi_policies,
        tuning,
        implementation_sha256,
        protocol_sha256,
    )
    tuning_raw.extend(rows)
    aoi_cost = _best(aoi_records, "weighted_cost_mean")
    maximum_aoi_tau = max(tau_grid)
    if aoi_cost["policy"].tau == maximum_aoi_tau and aoi_cost["policy"].p != 0.0:
        extended_taus = [96, 128, 192, 256, 384, 512]
        records, rows = _evaluate(
            case_id,
            "event_aoi_extension",
            [
                aoi_threshold(f"event_aoi_t{tau}_p{p:g}", tau, p)
                for tau in extended_taus
                for p in p_grid
            ],
            tuning,
            implementation_sha256,
            protocol_sha256,
        )
        aoi_records.extend(records)
        tuning_raw.extend(rows)
        maximum_aoi_tau = max(extended_taus)
        aoi_cost = _best(aoi_records, "weighted_cost_mean")

    n = int(event_case["n"])
    random_grid = sorted(
        {min(1.0, float(multiplier) / n) for multiplier in protocol["random_load_multipliers"]}
    )
    random_records, rows = _evaluate(
        case_id,
        "event_random_tuning",
        [random_aloha(f"event_random_p{p:g}", p) for p in random_grid],
        tuning,
        implementation_sha256,
        protocol_sha256,
    )
    tuning_raw.extend(rows)
    random_cost = _best(random_records, "weighted_cost_mean")

    change_grid = [float(value) for value in protocol["change_probability_grid"]]
    transition_records, rows = _evaluate(
        case_id,
        "event_transition_tuning",
        [transition_reactive(f"event_transition_p{p:g}", p) for p in change_grid],
        tuning,
        implementation_sha256,
        protocol_sha256,
    )
    tuning_raw.extend(rows)
    transition_cost = _best(transition_records, "weighted_cost_mean")

    idle_grid = sorted(
        {min(1.0, float(multiplier) / n) for multiplier in protocol["idle_load_multipliers"]}
    )
    hybrid_records, rows = _evaluate(
        case_id,
        "event_hybrid_tuning",
        [
            random_reactive_hybrid(f"event_hybrid_{pc:g}_{pi:g}", pc, pi)
            for pc in change_grid
            for pi in idle_grid
        ],
        tuning,
        implementation_sha256,
        protocol_sha256,
    )
    tuning_raw.extend(rows)
    hybrid_cost = _best(hybrid_records, "weighted_cost_mean")
    persistent_cost = _best(
        mta_records,
        "weighted_cost_mean",
        lambda item: item["policy"].tau == 1,
    )

    pareto_records = _downsample_pareto(
        mta_records,
        [mta_cost, mta_miss, mta_energy],
        limit=10,
    )
    selected_policies: list[tuple[str, PolicySpec, str]] = [
        ("mta_cost_opt", _renamed(mta_cost["policy"], "mta_cost_opt"), "weighted_cost"),
        ("mta_miss_opt", _renamed(mta_miss["policy"], "mta_miss_opt"), "event_miss"),
        (
            "persistent_cost_opt",
            _renamed(persistent_cost["policy"], "persistent_cost_opt"),
            "weighted_cost",
        ),
        ("aoi_cost_opt", _renamed(aoi_cost["policy"], "aoi_cost_opt"), "weighted_cost"),
        (
            "random_cost_opt",
            _renamed(random_cost["policy"], "random_cost_opt"),
            "weighted_cost",
        ),
        (
            "transition_cost_opt",
            _renamed(transition_cost["policy"], "transition_cost_opt"),
            "weighted_cost",
        ),
        (
            "hybrid_cost_opt",
            _renamed(hybrid_cost["policy"], "hybrid_cost_opt"),
            "weighted_cost",
        ),
    ]
    existing = {_signature(policy) for _, policy, _ in selected_policies}
    pareto_counter = 0
    for record in pareto_records:
        signature = _signature(record["policy"])
        if signature in existing:
            continue
        name = f"mta_pareto_{pareto_counter:02d}"
        pareto_counter += 1
        selected_policies.append((name, _renamed(record["policy"], name), "pareto"))
        existing.add(signature)

    evaluation = simulation_config(
        event_case,
        protocol["event_evaluation"],
        weight_zero=float(event_case["weight_zero"]),
        weight_one=float(event_case["weight_one"]),
    )
    print(
        f"[Phase 4 events] evaluating {len(selected_policies)} points on 30 paired trajectories",
        flush=True,
    )
    result = simulate_policy_batch(
        tuple(
            PolicyExperiment(name, policy, track_events=True)
            for name, policy, _ in selected_policies
        ),
        evaluation,
    )
    raw = result_rows(
        result,
        evaluation,
        case_id=case_id,
        stage="event_evaluation",
        implementation_sha256=implementation_sha256,
        protocol_sha256=protocol_sha256,
        objective="independent_evaluation",
    )
    purpose = {name: role for name, _, role in selected_policies}
    for row in raw:
        row["selection_role"] = purpose[row["experiment_name"]]
    summary = summarize_rows(
        raw,
        ("case_id", "experiment_name", "selection_role"),
    )

    summary_lookup = {row["experiment_name"]: row for row in summary}
    evaluation_vectors = []
    for row in summary:
        evaluation_vectors.append(
            {
                "name": row["experiment_name"],
                "weighted_cost": row["mean_weighted_pre_aoii_mean"],
                "miss": row["event_missed_detection_probability_mean"],
                "energy": row["normalized_energy_per_device_slot_mean"],
            }
        )
    nondominated_names: list[str] = []
    for candidate in evaluation_vectors:
        vector = np.asarray(
            [candidate["weighted_cost"], candidate["miss"], candidate["energy"]],
            dtype=float,
        )
        dominated = False
        for other in evaluation_vectors:
            if other is candidate:
                continue
            other_vector = np.asarray(
                [other["weighted_cost"], other["miss"], other["energy"]], dtype=float
            )
            if np.all(other_vector <= vector) and np.any(other_vector < vector):
                dominated = True
                break
        if not dominated:
            nondominated_names.append(candidate["name"])
    for row in summary:
        row["evaluation_pareto_efficient"] = row["experiment_name"] in nondominated_names

    index = {name: position for position, name in enumerate(result.names)}
    cost_index = index["mta_cost_opt"]
    miss_index = index["mta_miss_opt"]
    paired_tradeoff = {}
    for label, values in {
        "miss_opt_minus_cost_opt_weighted_aoii": (
            result.mean_weighted_pre_aoii[miss_index]
            - result.mean_weighted_pre_aoii[cost_index]
        ),
        "miss_opt_minus_cost_opt_miss_probability": (
            result.event_missed_detection_probability[miss_index]
            - result.event_missed_detection_probability[cost_index]
        ),
        "miss_opt_minus_cost_opt_energy_per_device_slot": (
            (
                result.attempts[miss_index]
                + 0.1 * result.feedback_listens[miss_index]
                - result.attempts[cost_index]
                - 0.1 * result.feedback_listens[cost_index]
            )
            / ((evaluation.slots - evaluation.burn) * evaluation.n)
        ),
    }.items():
        mean, low, high = confidence_interval(values)
        paired_tradeoff[label] = {"mean": mean, "ci_low": low, "ci_high": high}

    tuning_seeds = {
        tuning.seed_base + 104_729 * (replica + 1) for replica in range(tuning.replicas)
    }
    evaluation_seeds = {
        evaluation.seed_base + 104_729 * (replica + 1)
        for replica in range(evaluation.replicas)
    }
    source_pairing = float(
        np.max(
            np.abs(
                result.source_one_probability - result.source_one_probability[[0], :]
            )
        )
    )
    completed_min = int(result.completed_critical_events.min())
    event_partition = bool(
        np.all(
            result.completed_critical_events
            == result.missed_critical_events + result.detected_completed_events
        )
        and np.all(
            result.completed_critical_events
            == result.conditional_onset_zero_completed
            + result.onset_gateway_one_completed
        )
    )
    count_identities = bool(
        np.all(result.attempts >= result.unique_decodes)
        and np.all(result.unique_decodes >= result.semantic_corrections)
    )
    boundaries = {
        "mta_cost_opt": _boundary(mta_cost["policy"], maximum_mta_tau),
        "mta_miss_opt": _boundary(mta_miss["policy"], maximum_mta_tau),
        "persistent_cost_opt": _boundary(persistent_cost["policy"]),
        "aoi_cost_opt": _boundary(aoi_cost["policy"], maximum_aoi_tau),
        "random_cost_opt": _boundary(random_cost["policy"]),
        "transition_cost_opt": _boundary(transition_cost["policy"]),
        "hybrid_cost_opt": _boundary(hybrid_cost["policy"]),
    }
    unresolved = [name for name, status in boundaries.items() if status == "unresolved"]
    gate = {
        "selected_evaluation_points": len(selected_policies),
        "replicas_per_point": evaluation.replicas,
        "minimum_completed_events_per_trajectory": completed_min,
        "source_pairing_max_absolute_difference": source_pairing,
        "event_partitions_hold": event_partition,
        "transmission_count_identities_hold": count_identities,
        "tuning_evaluation_seeds_disjoint": tuning_seeds.isdisjoint(evaluation_seeds),
        "unresolved_boundary_selections": unresolved,
        "all_points_have_30_rows": all(
            row["replicas"] == int(protocol["event_evaluation"]["replicas"])
            for row in summary
        ),
        "all_event_probabilities_finite": bool(
            np.all(np.isfinite(result.event_missed_detection_probability))
            and np.all(np.isfinite(result.conditional_event_miss_probability))
        ),
    }
    gate["passed"] = bool(
        source_pairing == 0.0
        and event_partition
        and count_identities
        and gate["tuning_evaluation_seeds_disjoint"]
        and not unresolved
        and gate["all_points_have_30_rows"]
        and gate["all_event_probabilities_finite"]
        and completed_min >= 1_000
    )

    write_csv(RAW_DIR / "phase4_event_tuning_raw.csv", tuning_raw)
    write_csv(RAW_DIR / "phase4_event_reliability_raw.csv", raw)
    write_csv(SUMMARY_DIR / "phase4_event_reliability_summary.csv", summary)
    write_json(
        SUMMARY_DIR / "phase4_event_reliability.json",
        {
            "timing_convention": protocol["timing_convention"],
            "protocol_sha256": protocol_sha256,
            "implementation_sha256": implementation_sha256,
            "gate": gate,
            "boundary_status": boundaries,
            "selected_policies": {
                name: {"role": role, "policy": policy_dict(policy)}
                for name, policy, role in selected_policies
            },
            "summary": summary,
            "evaluation_pareto_names": nondominated_names,
            "paired_cost_detection_tradeoff": paired_tradeoff,
        },
    )
    print(json.dumps(gate, indent=2), flush=True)
    if not gate["passed"]:
        raise SystemExit("Phase 4 critical-event gate failed")


if __name__ == "__main__":
    main()
