"""Generate the Phase 1 analytical-versus-simulation validation record."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from mta_revision.analytics import single_device_stationary
from mta_revision.simulator import SimulationConfig, simulate_mta


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("revised_version/artifact/results/summary/phase1_single_device_validation.json"),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("revised_version/artifact/src/mta_revision"),
    )
    args = parser.parse_args()

    config = SimulationConfig(
        n=1,
        a01=0.1,
        a10=0.1,
        tau=4,
        p=0.3,
        slots=50_000,
        burn=3_000,
        seed=20260818,
    )
    analytical = single_device_stationary(0.1, 4, 0.3)
    simulated = simulate_mta(config)
    analytical_throughput = config.p * analytical.active_probability
    record = {
        "schema_version": 1,
        "timing_convention": "PRE_COST_POST_RESET_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "analytical": {
            **asdict(analytical),
            "throughput": analytical_throughput,
        },
        "simulation": asdict(simulated),
        "absolute_error": {
            "mean_pre_aoii": abs(simulated.mean_pre_aoii - analytical.mean_pre_aoii),
            "throughput": abs(simulated.throughput - analytical_throughput),
        },
        "acceptance_threshold": {
            "mean_pre_aoii": 0.12,
            "throughput": 0.01,
        },
        "code_sha256": {
            path.name: sha256(path)
            for path in sorted(args.source_root.glob("*.py"))
        },
    }
    record["pass"] = all(
        record["absolute_error"][metric] < threshold
        for metric, threshold in record["acceptance_threshold"].items()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "pass": record["pass"], "absolute_error": record["absolute_error"]}))
    if not record["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

