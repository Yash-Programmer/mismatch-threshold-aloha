"""Shared serialization and statistical helpers for Phase 4 runners."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import t as student_t

from mta_revision.policy_simulator import (
    FeedbackSpec,
    PolicySimulationConfig,
    PolicySimulationResult,
    PolicySpec,
)


REVISION_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REVISION_ROOT / "artifact" / "configs" / "phase4_confirmatory.json"
RAW_DIR = REVISION_ROOT / "artifact" / "results" / "raw"
SUMMARY_DIR = REVISION_ROOT / "artifact" / "results" / "summary"


def load_protocol() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def implementation_hash() -> str:
    files = (
        REVISION_ROOT / "artifact" / "src" / "mta_revision" / "policy_simulator.py",
        REVISION_ROOT / "artifact" / "src" / "mta_revision" / "event_accounting.py",
        REVISION_ROOT / "artifact" / "src" / "mta_revision" / "slot.py",
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def policy_dict(policy: PolicySpec) -> dict[str, Any]:
    return {
        "name": policy.name,
        "kind": policy.kind,
        "tau": policy.tau,
        "p": policy.p,
        "p_change": policy.p_change,
        "p_idle": policy.p_idle,
        "schedule_edges": list(policy.schedule_edges),
        "schedule_probabilities": list(policy.schedule_probabilities),
        "feedback_required": policy.feedback_required,
        "parameter_count": policy.parameter_count,
    }


def policy_from_dict(payload: dict[str, Any], *, name: str | None = None) -> PolicySpec:
    return PolicySpec(
        name=name or str(payload["name"]),
        kind=str(payload["kind"]),
        tau=int(payload.get("tau", 1)),
        p=float(payload.get("p", 0.0)),
        p_change=float(payload.get("p_change", 0.0)),
        p_idle=float(payload.get("p_idle", 0.0)),
        schedule_edges=tuple(int(value) for value in payload.get("schedule_edges", [])),
        schedule_probabilities=tuple(
            float(value) for value in payload.get("schedule_probabilities", [])
        ),
    )


def feedback_dict(feedback: FeedbackSpec) -> dict[str, Any]:
    return {
        "ack_erasure": feedback.ack_erasure,
        "ack_delay": feedback.ack_delay,
        "resync_period": feedback.resync_period,
    }


def confidence_interval(values: Iterable[float]) -> tuple[float, float, float]:
    array = np.asarray(tuple(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(array.mean())
    if array.size == 1:
        return mean, mean, mean
    half = float(
        student_t.ppf(0.975, array.size - 1)
        * array.std(ddof=1)
        / np.sqrt(array.size)
    )
    return mean, mean - half, mean + half


def metric_summary(values: Iterable[float], prefix: str) -> dict[str, float | None]:
    mean, low, high = confidence_interval(values)
    return {
        f"{prefix}_mean": finite_or_none(mean),
        f"{prefix}_ci_low": finite_or_none(low),
        f"{prefix}_ci_high": finite_or_none(high),
    }


def finite_or_none(value: float | int) -> float | int | None | str:
    numeric = float(value)
    if math.isnan(numeric):
        return None
    if math.isinf(numeric):
        return "Infinity" if numeric > 0 else "-Infinity"
    return value


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        return finite_or_none(float(value))
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def result_rows(
    result: PolicySimulationResult,
    simulation: PolicySimulationConfig,
    *,
    case_id: str,
    stage: str,
    implementation_sha256: str,
    protocol_sha256: str,
    objective: str = "",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    observed_slots = simulation.slots - simulation.burn
    device_slots = observed_slots * simulation.n
    primary_energy = result.normalized_energy(
        rx_tx_ratio=0.1,
        idle_tx_ratio=0.0,
        observed_device_slots=device_slots,
    )
    total_energy = primary_energy * device_slots
    energy_per_correction = np.divide(
        total_energy,
        result.semantic_corrections,
        out=np.full_like(total_energy, np.inf),
        where=result.semantic_corrections > 0,
    )
    energy_per_decode = np.divide(
        total_energy,
        result.unique_decodes,
        out=np.full_like(total_energy, np.inf),
        where=result.unique_decodes > 0,
    )
    for configuration, (name, policy, feedback) in enumerate(
        zip(result.names, result.policies, result.feedback)
    ):
        policy_payload = policy_dict(policy)
        feedback_payload = feedback_dict(feedback)
        configuration_payload = {
            "case_id": case_id,
            "policy": policy_payload,
            "feedback": feedback_payload,
            "slots": simulation.slots,
            "burn": simulation.burn,
            "timing_convention": "PRE_COST_POST_RESET_V1",
        }
        configuration_hash = canonical_hash(configuration_payload)
        for replica in range(simulation.replicas):
            row = {
                "case_id": case_id,
                "stage": stage,
                "objective": objective,
                "experiment_name": name,
                "policy_name": policy.name,
                "policy_kind": policy.kind,
                "parameter_count": policy.parameter_count,
                "feedback_required": policy.feedback_required,
                "tau": policy.tau,
                "p": policy.p,
                "p_change": policy.p_change,
                "p_idle": policy.p_idle,
                "schedule_edges": json.dumps(policy.schedule_edges),
                "schedule_probabilities": json.dumps(policy.schedule_probabilities),
                "ack_erasure": feedback.ack_erasure,
                "ack_delay": feedback.ack_delay,
                "resync_period": feedback.resync_period,
                "n": simulation.n,
                "a01": simulation.a01,
                "a10": simulation.a10,
                "weight_zero": simulation.weight_zero,
                "weight_one": simulation.weight_one,
                "replica": replica,
                "trajectory_seed": int(result.effective_seeds[replica]),
                "slots": simulation.slots,
                "burn": simulation.burn,
                "observed_slots": observed_slots,
                "timing_convention": "PRE_COST_POST_RESET_V1",
                "configuration_sha256": configuration_hash,
                "implementation_sha256": implementation_sha256,
                "protocol_sha256": protocol_sha256,
                "mean_pre_aoii": result.mean_pre_aoii[configuration, replica],
                "mean_weighted_pre_aoii": result.mean_weighted_pre_aoii[
                    configuration, replica
                ],
                "source_one_probability": result.source_one_probability[
                    configuration, replica
                ],
                "estimate_error_probability": result.estimate_error_probability[
                    configuration, replica
                ],
                "false_alarm_probability": result.false_alarm_probability[
                    configuration, replica
                ],
                "missed_state_probability": result.missed_state_probability[
                    configuration, replica
                ],
                "belief_disagreement_probability": result.belief_disagreement_probability[
                    configuration, replica
                ],
                "state_time_precision": result.state_time_precision[configuration, replica],
                "state_time_recall": result.state_time_recall[configuration, replica],
                "attempts_per_device_slot": result.attempts_per_device_slot[
                    configuration, replica
                ],
                "throughput": result.throughput[configuration, replica],
                "correction_rate": result.correction_rate[configuration, replica],
                "attempts_per_unique_decode": result.attempts_per_unique_decode[
                    configuration, replica
                ],
                "attempts_per_correction": result.attempts_per_correction[
                    configuration, replica
                ],
                "void_attempt_fraction": result.void_attempt_fraction[
                    configuration, replica
                ],
                "semantic_efficiency": result.semantic_efficiency[configuration, replica],
                "feedback_listens_per_device_slot": result.feedback_listens_per_device_slot[
                    configuration, replica
                ],
                "beacon_listens_per_device_slot": result.beacon_listens_per_device_slot[
                    configuration, replica
                ],
                "ack_receptions_per_device_slot": result.ack_receptions_per_device_slot[
                    configuration, replica
                ],
                "normalized_energy_per_device_slot": primary_energy[configuration, replica],
                "normalized_energy_per_decode": energy_per_decode[configuration, replica],
                "normalized_energy_per_correction": energy_per_correction[
                    configuration, replica
                ],
                "completed_critical_events": result.completed_critical_events[
                    configuration, replica
                ],
                "missed_critical_events": result.missed_critical_events[
                    configuration, replica
                ],
                "conditional_onset_zero_completed": result.conditional_onset_zero_completed[
                    configuration, replica
                ],
                "conditional_onset_zero_missed": result.conditional_onset_zero_missed[
                    configuration, replica
                ],
                "onset_gateway_one_completed": result.onset_gateway_one_completed[
                    configuration, replica
                ],
                "detected_completed_events": result.detected_completed_events[
                    configuration, replica
                ],
                "event_missed_detection_probability": result.event_missed_detection_probability[
                    configuration, replica
                ],
                "conditional_event_miss_probability": result.conditional_event_miss_probability[
                    configuration, replica
                ],
                "onset_gateway_one_probability": result.onset_gateway_one_probability[
                    configuration, replica
                ],
                "mean_detection_delay": result.mean_detection_delay[configuration, replica],
                "p95_detection_delay": result.p95_detection_delay[configuration, replica],
                "detected_event_duration_fraction": result.detected_event_duration_fraction[
                    configuration, replica
                ],
                "right_censored_critical_events": result.right_censored_critical_events[
                    configuration, replica
                ],
                "attempts": result.attempts[configuration, replica],
                "unique_decodes": result.unique_decodes[configuration, replica],
                "semantic_corrections": result.semantic_corrections[configuration, replica],
                "void_attempts": result.void_attempts[configuration, replica],
                "feedback_listens": result.feedback_listens[configuration, replica],
                "beacon_listens": result.beacon_listens[configuration, replica],
                "ack_receptions": result.ack_receptions[configuration, replica],
            }
            rows.append(row)
    return rows


def simulation_config(
    case: dict[str, Any],
    run: dict[str, Any],
    *,
    seed_offset: int = 0,
    weight_zero: float = 1.0,
    weight_one: float = 1.0,
) -> PolicySimulationConfig:
    return PolicySimulationConfig(
        n=int(case["n"]),
        a01=float(case["a01"]),
        a10=float(case["a10"]),
        slots=int(run["slots"]),
        burn=int(run["burn"]),
        replicas=int(run["replicas"]),
        seed_base=int(run["seed_base"]) + seed_offset,
        weight_zero=weight_zero,
        weight_one=weight_one,
    )


SUMMARY_METRICS = (
    "mean_pre_aoii",
    "mean_weighted_pre_aoii",
    "throughput",
    "correction_rate",
    "attempts_per_device_slot",
    "attempts_per_unique_decode",
    "attempts_per_correction",
    "void_attempt_fraction",
    "semantic_efficiency",
    "normalized_energy_per_device_slot",
    "normalized_energy_per_correction",
    "estimate_error_probability",
    "false_alarm_probability",
    "missed_state_probability",
    "belief_disagreement_probability",
    "event_missed_detection_probability",
    "conditional_event_miss_probability",
    "onset_gateway_one_probability",
    "mean_detection_delay",
    "p95_detection_delay",
    "detected_event_duration_fraction",
    "state_time_precision",
    "state_time_recall",
)


def summarize_rows(
    rows: list[dict[str, Any]],
    group_keys: tuple[str, ...],
    metrics: tuple[str, ...] = SUMMARY_METRICS,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in group_keys), []).append(row)
    output: list[dict[str, Any]] = []
    for key, group in grouped.items():
        record = {name: value for name, value in zip(group_keys, key)}
        record["replicas"] = len(group)
        for metric in metrics:
            values: list[float] = []
            for row in group:
                value = row.get(metric, float("nan"))
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    values.append(float("nan"))
            record.update(metric_summary(values, metric))
        for field in (
            "policy_kind",
            "parameter_count",
            "feedback_required",
            "tau",
            "p",
            "p_change",
            "p_idle",
            "schedule_edges",
            "schedule_probabilities",
            "ack_erasure",
            "ack_delay",
            "resync_period",
            "n",
            "a01",
            "a10",
        ):
            if field in group[0] and field not in record:
                record[field] = group[0][field]
        output.append(record)
    return output
