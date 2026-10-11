"""Generate publication figures exclusively from archived Phase 4 summaries."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "artifact" / "results" / "summary"
FIGURES = ROOT / "artifact" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#666666"
LIGHT = "#B8B8B8"


def _load(name: str):
    return json.loads((SUMMARY / name).read_text(encoding="utf-8"))


def _interval(row, metric):
    mean = float(row[f"{metric}_mean"])
    low = float(row[f"{metric}_ci_low"])
    high = float(row[f"{metric}_ci_high"])
    return mean, mean - low, high - mean


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 130,
            "savefig.dpi": 300,
        }
    )


def policy_selector_figure() -> None:
    policy = _load("phase4_policy_comparison.json")
    selector = _load("phase4_selector_crossover.json")
    n_cases = ["n50_a002", "n100_a002", "n200_a002", "n500_a002", "n1000_a002"]
    populations = np.asarray([50, 100, 200, 500, 1000])
    policies = [
        ("flat_mta", "flat MTA", BLUE, "o"),
        ("persistent_reactive", "persistent reactive", ORANGE, "s"),
        ("aoi_threshold", "AoI threshold", PURPLE, "^"),
        ("random_aloha", "random ALOHA", GRAY, "D"),
    ]
    policy_lookup = {
        (row["case_id"], row["experiment_name"]): row for row in policy["policy_summary"]
    }
    paired_lookup = {
        (row["case_id"], row["comparator"]): row for row in policy["paired_effects"]
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    ax = axes[0, 0]
    for name, label, color, marker in policies:
        means, lower, upper = [], [], []
        for case in n_cases:
            row = policy_lookup[(case, name)]
            mean, lo, hi = _interval(row, "mean_pre_aoii")
            means.append(mean)
            lower.append(lo)
            upper.append(hi)
        ax.errorbar(
            populations,
            means,
            yerr=np.asarray([lower, upper]),
            color=color,
            marker=marker,
            ms=4.2,
            lw=1.4,
            capsize=2,
            label=label,
        )
    ax.axhline(25.0, color=LIGHT, ls="--", lw=1.0, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(populations, [str(value) for value in populations])
    ax.set_ylim(0.0, 25.8)
    ax.set_xlabel("number of devices $n$")
    ax.set_ylabel("mean pre-access AoII (slots)")
    ax.set_title("(a) Independently tuned policies, $a=0.02$", loc="left")
    ax.grid(alpha=0.18)
    ax.text(
        0.03,
        0.965,
        "no-transmission reference",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=GRAY,
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.2},
    )
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        borderaxespad=0.0,
        columnspacing=1.2,
        handlelength=1.8,
    )

    ax = axes[0, 1]
    for comparator, label, color, marker in (
        ("persistent_reactive", "vs persistent reactive", ORANGE, "s"),
        ("aoi_threshold", "vs AoI threshold", PURPLE, "^"),
    ):
        means, lower, upper = [], [], []
        for case in n_cases:
            row = paired_lookup[(case, comparator)]
            mean = 100.0 * float(row["reference_relative_reduction_mean"])
            low = 100.0 * float(row["reference_relative_reduction_ci_low"])
            high = 100.0 * float(row["reference_relative_reduction_ci_high"])
            means.append(mean)
            lower.append(mean - low)
            upper.append(high - mean)
        ax.errorbar(
            populations,
            means,
            yerr=np.asarray([lower, upper]),
            color=color,
            marker=marker,
            ms=4.2,
            lw=1.4,
            capsize=2,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xticks(populations, [str(value) for value in populations])
    ax.set_xlabel("number of devices $n$")
    ax.set_ylabel("paired AoII reduction of MTA (%)")
    ax.set_title("(b) Benefit narrows with population", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    effects = selector["paired_selector_effects"]
    for name, label, color, marker in (
        ("first_order_selected", "optimistic first order", RED, "x"),
        ("active_count_selected", "active-count correction", GREEN, "o"),
    ):
        rows = sorted(
            (row for row in effects if row["selector"] == name),
            key=lambda row: float(row["a"]),
        )
        x = np.asarray([float(row["a"]) for row in rows])
        mean = 100.0 * np.asarray([float(row["relative_regret_mean"]) for row in rows])
        low = 100.0 * np.asarray([float(row["relative_regret_ci_low"]) for row in rows])
        high = 100.0 * np.asarray([float(row["relative_regret_ci_high"]) for row in rows])
        ax.errorbar(
            x,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            color=color,
            marker=marker,
            ms=4.5,
            lw=1.35,
            capsize=2,
            label=label,
        )
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2], [".01", ".02", ".05", ".10", ".20"])
    ax.set_xlabel("symmetric source flip probability $a$")
    ax.set_ylabel("paired selection regret (%)")
    ax.set_title("(c) Finite-population selection, $n=100$", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    rich_cases = ["n100_a002", "n200_a002", "n500_a002"]
    rich_n = np.asarray([100, 200, 500])
    rich_lookup = {
        (row["case_id"], row["comparator"]): row
        for row in policy["rich_paired_effects"]
    }
    width = 0.34
    x = np.arange(len(rich_cases))
    for offset, comparator, label, color in (
        (-width / 2, "two_segment_aoii", "two segment", ORANGE),
        (width / 2, "multi_bin_aoii", "five bin", GREEN),
    ):
        means, low, high = [], [], []
        for case in rich_cases:
            row = rich_lookup[(case, comparator)]
            # Positive means that the richer comparator costs more than flat MTA.
            mean = 10_000.0 * float(row["reference_relative_reduction_mean"])
            ci_low = 10_000.0 * float(row["reference_relative_reduction_ci_low"])
            ci_high = 10_000.0 * float(row["reference_relative_reduction_ci_high"])
            means.append(mean)
            low.append(mean - ci_low)
            high.append(ci_high - mean)
        ax.bar(x + offset, means, width, color=color, alpha=0.78, label=label)
        ax.errorbar(
            x + offset,
            means,
            yerr=np.asarray([low, high]),
            fmt="none",
            ecolor="#222222",
            capsize=2,
            lw=0.8,
        )
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x, [str(value) for value in rich_n])
    ax.set_xlabel("number of devices $n$")
    ax.set_ylabel("richer minus flat AoII (basis points)")
    ax.set_title("(d) No resolved gain from richer schedules", loc="left")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIGURES / "fig_phase4_policy_selector.png", bbox_inches="tight")
    plt.close(fig)


def ack_energy_figure() -> None:
    ack = _load("phase4_ack_robustness.json")
    policy = _load("phase4_policy_comparison.json")
    effects = [
        row
        for row in ack["effects_vs_perfect_ack"]
        if row["policy"] == "flat_mta" and row["recovery"] == "none"
    ]
    recovery = [
        row
        for row in ack["periodic_resynchronization_effects"]
        if row["policy"] == "flat_mta"
    ]
    policy_lookup = {
        (row["case_id"], row["experiment_name"]): row for row in policy["policy_summary"]
    }
    n_cases = ["n50_a002", "n100_a002", "n200_a002", "n500_a002", "n1000_a002"]
    populations = np.asarray([50, 100, 200, 500, 1000])

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.1))
    ax = axes[0, 0]
    for delay, color, marker in ((0, BLUE, "o"), (2, ORANGE, "s"), (5, RED, "^")):
        rows = sorted(
            (row for row in effects if int(row["ack_delay"]) == delay),
            key=lambda row: float(row["ack_erasure"]),
        )
        x = np.asarray([float(row["ack_erasure"]) for row in rows])
        mean = 100.0 * np.asarray([float(row["aoii_relative_change"]["mean"]) for row in rows])
        low = 100.0 * np.asarray([float(row["aoii_relative_change"]["ci_low"]) for row in rows])
        high = 100.0 * np.asarray([float(row["aoii_relative_change"]["ci_high"]) for row in rows])
        ax.errorbar(
            x,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            color=color,
            marker=marker,
            lw=1.35,
            ms=4.3,
            capsize=2,
            label=f"delay {delay}",
        )
    ax.set_xlabel("ACK erasure probability")
    ax.set_ylabel("AoII increase from perfect ACK (%)")
    ax.set_title("(a) ACK impairment at fixed MTA parameters", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    for delay, color, marker in ((2, ORANGE, "s"), (5, RED, "^")):
        rows = sorted(
            (row for row in recovery if int(row["ack_delay"]) == delay),
            key=lambda row: float(row["ack_erasure"]),
        )
        x = np.asarray([float(row["ack_erasure"]) for row in rows])
        mean = np.asarray([float(row["no_recovery_minus_resync_aoii"]["mean"]) for row in rows])
        low = np.asarray([float(row["no_recovery_minus_resync_aoii"]["ci_low"]) for row in rows])
        high = np.asarray([float(row["no_recovery_minus_resync_aoii"]["ci_high"]) for row in rows])
        ax.errorbar(
            x,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            color=color,
            marker=marker,
            lw=1.35,
            ms=4.3,
            capsize=2,
            label=f"delay {delay}",
        )
    ax.set_xlabel("ACK erasure probability")
    ax.set_ylabel("AoII recovered by 50-slot resync")
    ax.set_title("(b) Explicit recovery benefit", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for name, label, color, marker in (
        ("flat_mta", "flat MTA", BLUE, "o"),
        ("persistent_reactive", "persistent reactive", ORANGE, "s"),
        ("aoi_threshold", "AoI threshold", PURPLE, "^"),
    ):
        means, lower, upper = [], [], []
        for case in n_cases:
            row = policy_lookup[(case, name)]
            mean, lo, hi = _interval(row, "attempts_per_correction")
            means.append(mean)
            lower.append(lo)
            upper.append(hi)
        ax.errorbar(
            populations,
            means,
            yerr=np.asarray([lower, upper]),
            color=color,
            marker=marker,
            lw=1.35,
            ms=4.3,
            capsize=2,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(populations, [str(value) for value in populations])
    ax.set_xlabel("number of devices $n$")
    ax.set_ylabel("attempts per semantic correction")
    ax.set_title("(c) Semantic transmission expenditure", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    for name, label, color, marker in (
        ("flat_mta", "flat MTA", BLUE, "o"),
        ("aoi_threshold", "AoI threshold", PURPLE, "^"),
        ("random_aloha", "random ALOHA", GRAY, "D"),
    ):
        means, lower, upper = [], [], []
        for case in n_cases:
            row = policy_lookup[(case, name)]
            mean, lo, hi = _interval(row, "void_attempt_fraction")
            means.append(100.0 * mean)
            lower.append(100.0 * lo)
            upper.append(100.0 * hi)
        ax.errorbar(
            populations,
            means,
            yerr=np.asarray([lower, upper]),
            color=color,
            marker=marker,
            lw=1.35,
            ms=4.3,
            capsize=2,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xticks(populations, [str(value) for value in populations])
    ax.set_xlabel("number of devices $n$")
    ax.set_ylabel("semantically void attempts (%)")
    ax.set_title("(d) Current-mismatch efficiency", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)

    fig.tight_layout(pad=0.9)
    fig.savefig(FIGURES / "fig_phase4_ack_energy.png", bbox_inches="tight")
    plt.close(fig)


def event_figure() -> None:
    event = _load("phase4_event_reliability.json")
    rows = event["summary"]
    lookup = {row["experiment_name"]: row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))

    ax = axes[0]
    mta_rows = [
        row
        for row in rows
        if row["experiment_name"] in event["evaluation_pareto_names"]
        and row["experiment_name"].startswith("mta_")
    ]
    for row in mta_rows:
        x_mean, x_low, x_high = _interval(row, "mean_weighted_pre_aoii")
        y_mean, y_low, y_high = _interval(row, "event_missed_detection_probability")
        ax.errorbar(
            x_mean,
            100.0 * y_mean,
            xerr=np.asarray([[x_low], [x_high]]),
            yerr=np.asarray([[100.0 * y_low], [100.0 * y_high]]),
            fmt="o",
            color=LIGHT,
            alpha=0.75,
            ms=3.0,
            capsize=1.5,
            lw=0.65,
            zorder=1,
        )
    labels = {
        "mta_cost_opt": ("MTA cost", BLUE, "o"),
        "mta_miss_opt": ("MTA miss", RED, "s"),
        "aoi_cost_opt": ("AoI threshold", PURPLE, "^"),
        "random_cost_opt": ("random", GRAY, "D"),
        "hybrid_cost_opt": ("hybrid", GREEN, "v"),
    }
    for name, (label, color, marker) in labels.items():
        row = lookup[name]
        energy = float(row["normalized_energy_per_device_slot_mean"])
        x_mean, x_low, x_high = _interval(row, "mean_weighted_pre_aoii")
        y_mean, y_low, y_high = _interval(row, "event_missed_detection_probability")
        ax.errorbar(
            x_mean,
            100.0 * y_mean,
            xerr=np.asarray([[x_low], [x_high]]),
            yerr=np.asarray([[100.0 * y_low], [100.0 * y_high]]),
            fmt="none",
            ecolor=color,
            capsize=2,
            lw=0.8,
            zorder=2,
        )
        ax.scatter(
            x_mean,
            100.0 * y_mean,
            s=35 + 2200 * energy,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.5,
            label=label,
            zorder=3,
        )
    ax.set_xlabel("mean weighted pre-access AoII")
    ax.set_ylabel("missed critical events (%)")
    ax.set_title("(a) Cost--miss--energy trade-off", loc="left")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1]
    names = ["mta_cost_opt", "mta_miss_opt", "aoi_cost_opt", "random_cost_opt"]
    x = np.arange(len(names))
    width = 0.24
    metrics = [
        ("conditional_event_miss_probability", "conditional miss", RED),
        ("onset_gateway_one_probability", "gateway one at onset", ORANGE),
        ("false_alarm_probability", "false-alarm time", PURPLE),
    ]
    for metric_index, (metric, label, color) in enumerate(metrics):
        values = [100.0 * float(lookup[name][f"{metric}_mean"]) for name in names]
        lower = [
            100.0
            * (
                float(lookup[name][f"{metric}_mean"])
                - float(lookup[name][f"{metric}_ci_low"])
            )
            for name in names
        ]
        upper = [
            100.0
            * (
                float(lookup[name][f"{metric}_ci_high"])
                - float(lookup[name][f"{metric}_mean"])
            )
            for name in names
        ]
        ax.bar(
            x + (metric_index - 1) * width,
            values,
            width,
            color=color,
            alpha=0.8,
            label=label,
        )
        ax.errorbar(
            x + (metric_index - 1) * width,
            values,
            yerr=np.asarray([lower, upper]),
            fmt="none",
            ecolor="#222222",
            capsize=1.5,
            lw=0.65,
        )
    ax.set_xticks(x, ["MTA\ncost", "MTA\nmiss", "AoI\ncost", "random\ncost"])
    ax.set_ylabel("probability / time fraction (%)")
    ax.set_title("(b) Why unconditional miss can mislead", loc="left")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
    )

    fig.tight_layout(pad=0.9)
    fig.savefig(FIGURES / "fig_phase4_event_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _style()
    policy_selector_figure()
    ack_energy_figure()
    event_figure()
    print("wrote Phase 4 figures")


if __name__ == "__main__":
    main()
