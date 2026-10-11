"""Reconstruct Phase 4 summaries from raw rows and issue the aggregate gate."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase4_common import (
    RAW_DIR,
    SUMMARY_DIR,
    SUMMARY_METRICS,
    canonical_hash,
    implementation_hash,
    load_protocol,
    summarize_rows,
    write_json,
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _numeric(value: Any) -> float:
    if value in (None, "", "None", "null"):
        return float("nan")
    return float(value)


def _same(left: Any, right: Any, tolerance: float = 1e-12) -> bool:
    first = _numeric(left)
    second = _numeric(right)
    if math.isnan(first) and math.isnan(second):
        return True
    if math.isinf(first) or math.isinf(second):
        return first == second
    return abs(first - second) <= tolerance * max(1.0, abs(first), abs(second))


def _summary_error(
    raw_path: Path,
    summary_path: Path,
    group_keys: tuple[str, ...],
) -> tuple[float, int, int]:
    raw = _read_csv(raw_path)
    archived = _read_csv(summary_path)
    reconstructed = summarize_rows(raw, group_keys)
    lookup = {tuple(row[key] for key in group_keys): row for row in archived}
    maximum = 0.0
    checked = 0
    for row in reconstructed:
        key = tuple(str(row[name]) for name in group_keys)
        if key not in lookup:
            raise RuntimeError(f"missing summary group {key} in {summary_path.name}")
        reference = lookup[key]
        if int(reference["replicas"]) != int(row["replicas"]):
            raise RuntimeError(f"replica mismatch for {key}")
        for metric in SUMMARY_METRICS:
            for suffix in ("mean", "ci_low", "ci_high"):
                field = f"{metric}_{suffix}"
                if field not in reference or field not in row:
                    continue
                if not _same(reference[field], row[field]):
                    first = _numeric(reference[field])
                    second = _numeric(row[field])
                    error = abs(first - second)
                    maximum = max(maximum, error)
                    raise RuntimeError(
                        f"summary mismatch {summary_path.name} {key} {field}: "
                        f"{first} versus {second}"
                    )
                checked += 1
    return maximum, checked, len(raw)


def _all_count_identities(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        attempts = int(row["attempts"])
        unique = int(row["unique_decodes"])
        corrections = int(row["semantic_corrections"])
        void = int(row["void_attempts"])
        if not (attempts >= unique >= corrections >= 0 and attempts >= void >= 0):
            return False
        completed = int(row["completed_critical_events"])
        if completed:
            detected = int(row["detected_completed_events"])
            missed = int(row["missed_critical_events"])
            onset_zero = int(row["conditional_onset_zero_completed"])
            onset_one = int(row["onset_gateway_one_completed"])
            if completed != detected + missed or completed != onset_zero + onset_one:
                return False
    return True


def main() -> None:
    protocol = load_protocol()
    protocol_sha256 = canonical_hash(protocol)
    implementation_sha256 = implementation_hash()
    components = {
        "policy": json.loads(
            (SUMMARY_DIR / "phase4_policy_comparison.json").read_text(encoding="utf-8")
        ),
        "ack": json.loads(
            (SUMMARY_DIR / "phase4_ack_robustness.json").read_text(encoding="utf-8")
        ),
        "event": json.loads(
            (SUMMARY_DIR / "phase4_event_reliability.json").read_text(encoding="utf-8")
        ),
        "selector": json.loads(
            (SUMMARY_DIR / "phase4_selector_crossover.json").read_text(encoding="utf-8")
        ),
    }
    component_hashes_match = all(
        item["protocol_sha256"] == protocol_sha256
        and item["implementation_sha256"] == implementation_sha256
        for item in components.values()
    )
    component_gates_pass = all(item["gate"]["passed"] for item in components.values())

    summary_specs = (
        (
            RAW_DIR / "phase4_policy_evaluation_raw.csv",
            SUMMARY_DIR / "phase4_policy_summary.csv",
            ("case_id", "experiment_name"),
        ),
        (
            RAW_DIR / "phase4_rich_policy_evaluation_raw.csv",
            SUMMARY_DIR / "phase4_rich_policy_summary.csv",
            ("case_id", "experiment_name"),
        ),
        (
            RAW_DIR / "phase4_ack_robustness_raw.csv",
            SUMMARY_DIR / "phase4_ack_robustness_summary.csv",
            (
                "case_id",
                "policy_family",
                "ack_erasure",
                "ack_delay",
                "resync_period",
                "recovery",
                "experiment_name",
            ),
        ),
        (
            RAW_DIR / "phase4_event_reliability_raw.csv",
            SUMMARY_DIR / "phase4_event_reliability_summary.csv",
            ("case_id", "experiment_name", "selection_role"),
        ),
        (
            RAW_DIR / "phase4_selector_evaluation_raw.csv",
            SUMMARY_DIR / "phase4_selector_evaluation_summary.csv",
            ("case_id", "experiment_name", "boundary_status"),
        ),
    )
    maximum_summary_error = 0.0
    checked_statistics = 0
    evaluation_rows = 0
    all_evaluation_rows: list[dict[str, Any]] = []
    for raw_path, summary_path, keys in summary_specs:
        error, checked, row_count = _summary_error(raw_path, summary_path, keys)
        maximum_summary_error = max(maximum_summary_error, error)
        checked_statistics += checked
        evaluation_rows += row_count
        all_evaluation_rows.extend(_read_csv(raw_path))

    raw_protocol_hashes = {row["protocol_sha256"] for row in all_evaluation_rows}
    raw_implementation_hashes = {
        row["implementation_sha256"] for row in all_evaluation_rows
    }
    raw_hashes_match = raw_protocol_hashes == {protocol_sha256} and raw_implementation_hashes == {
        implementation_sha256
    }

    policy_tuning = _read_csv(RAW_DIR / "phase4_policy_tuning_raw.csv")
    policy_evaluation = _read_csv(RAW_DIR / "phase4_policy_evaluation_raw.csv")
    event_tuning = _read_csv(RAW_DIR / "phase4_event_tuning_raw.csv")
    event_evaluation = _read_csv(RAW_DIR / "phase4_event_reliability_raw.csv")
    tuning_seeds = {int(row["trajectory_seed"]) for row in policy_tuning + event_tuning}
    evaluation_seeds = {
        int(row["trajectory_seed"]) for row in policy_evaluation + event_evaluation
    }
    seeds_disjoint = tuning_seeds.isdisjoint(evaluation_seeds)

    policy = components["policy"]
    ack = components["ack"]
    event = components["event"]
    selector = components["selector"]
    n_cases = ["n50_a002", "n100_a002", "n200_a002", "n500_a002", "n1000_a002"]
    gains = {
        row["case_id"]: row
        for row in policy["paired_effects"]
        if row["comparator"] == "persistent_reactive"
    }
    active_effects = [
        row
        for row in selector["paired_selector_effects"]
        if row["selector"] == "active_count_selected"
    ]
    first_effects = [
        row
        for row in selector["paired_selector_effects"]
        if row["selector"] == "first_order_selected"
    ]
    ack_effect = next(
        row
        for row in ack["effects_vs_perfect_ack"]
        if row["policy"] == "flat_mta"
        and float(row["ack_erasure"]) == 0.2
        and int(row["ack_delay"]) == 5
        and row["recovery"] == "none"
    )
    event_lookup = {row["experiment_name"]: row for row in event["summary"]}

    headline = {
        "mta_reduction_vs_persistent_reactive_percent_by_n": {
            case: 100.0 * float(gains[case]["reference_relative_reduction_mean"])
            for case in n_cases
        },
        "active_count_selector_max_absolute_regret_percent": 100.0
        * max(abs(float(row["relative_regret_mean"])) for row in active_effects),
        "first_order_selector_max_regret_percent": 100.0
        * max(float(row["relative_regret_mean"]) for row in first_effects),
        "ack_loss_020_delay_5_aoii_increase_percent": 100.0
        * float(ack_effect["aoii_relative_change"]["mean"]),
        "event_cost_opt_unconditional_miss_percent": 100.0
        * float(event_lookup["mta_cost_opt"]["event_missed_detection_probability_mean"]),
        "event_cost_opt_conditional_miss_percent": 100.0
        * float(event_lookup["mta_cost_opt"]["conditional_event_miss_probability_mean"]),
        "event_miss_opt_unconditional_miss_percent": 100.0
        * float(event_lookup["mta_miss_opt"]["event_missed_detection_probability_mean"]),
    }

    gate = {
        "component_gates_pass": component_gates_pass,
        "component_hashes_match": component_hashes_match,
        "raw_hashes_match": raw_hashes_match,
        "tuning_evaluation_seeds_disjoint": seeds_disjoint,
        "count_identities_hold": _all_count_identities(all_evaluation_rows),
        "maximum_reconstructed_summary_error": maximum_summary_error,
        "checked_summary_statistics": checked_statistics,
        "evaluation_raw_rows": evaluation_rows,
        "unit_test_count_expected": 53,
    }
    gate["passed"] = bool(
        component_gates_pass
        and component_hashes_match
        and raw_hashes_match
        and seeds_disjoint
        and gate["count_identities_hold"]
        and maximum_summary_error <= 1e-12
    )
    output = {
        "phase": 4,
        "timing_convention": protocol["timing_convention"],
        "protocol_sha256": protocol_sha256,
        "implementation_sha256": implementation_sha256,
        "gate": gate,
        "headline": headline,
        "component_gates": {name: item["gate"] for name, item in components.items()},
    }
    write_json(SUMMARY_DIR / "phase4_confirmatory.json", output)
    print(json.dumps(output, indent=2))
    if not gate["passed"]:
        raise SystemExit("aggregate Phase 4 gate failed")


if __name__ == "__main__":
    main()
