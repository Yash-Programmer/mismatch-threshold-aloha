"""Create Phase 3 estimator/heterogeneity manuscript figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "artifact" / "results" / "summary" / "phase3_estimator_heterogeneity.json"
RAW = ROOT / "artifact" / "results" / "summary" / "phase3_estimator_heterogeneity_raw.csv"
ARTIFACT_FIGURES = ROOT / "artifact" / "figures"
MANUSCRIPT = ROOT / "manuscript"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    ARTIFACT_FIGURES.mkdir(parents=True, exist_ok=True)
    for directory in (ARTIFACT_FIGURES, MANUSCRIPT):
        fig.savefig(directory / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_accuracy_figure(data: dict[str, object]) -> None:
    rows = data["classwise"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    colors = {"symmetric": "#2f6f9f", "asymmetric": "#c44e52"}
    markers = {"decode_hold": "o", "open_loop_map": "s"}
    labels_used: set[tuple[str, str]] = set()
    all_values: list[float] = []
    for row in rows:
        class_name = str(row["class"])
        estimator = str(row["estimator"])
        key = (class_name, estimator)
        label = None
        if key not in labels_used:
            estimator_label = "D&H" if estimator == "decode_hold" else "OL-MAP"
            label = f"{class_name}, {estimator_label}"
            labels_used.add(key)
        x = float(row["analytical_mean_pre_aoii"])
        y = float(row["simulation_mean_pre_aoii"])
        all_values.extend((x, y))
        axes[0].errorbar(
            x,
            y,
            yerr=np.asarray(
                [
                    [y - float(row["simulation_ci_low"])],
                    [float(row["simulation_ci_high"]) - y],
                ]
            ),
            fmt=markers[estimator],
            color=colors[class_name],
            ms=4.2,
            alpha=0.82,
            capsize=1.8,
            lw=0.8,
            label=label,
        )
    upper = max(all_values) * 1.04
    axes[0].plot([0, upper], [0, upper], "k--", lw=1, label="identity")
    axes[0].set_xlim(0, upper)
    axes[0].set_ylim(0, upper)
    axes[0].set_xlabel("Vector mean-field AoII")
    axes[0].set_ylabel("Simulation AoII")
    axes[0].set_title("(a) Class-wise prediction")
    axes[0].grid(alpha=0.22)
    axes[0].legend(loc="lower right", frameon=False, ncol=1)

    offsets = {"decode_hold": -6.0, "open_loop_map": 6.0}
    for estimator in ("decode_hold", "open_loop_map"):
        for class_name in ("symmetric", "asymmetric"):
            selected = [
                row
                for row in rows
                if row["estimator"] == estimator and row["class"] == class_name
            ]
            if not selected:
                continue
            axes[1].scatter(
                [float(row["n"]) + offsets[estimator] for row in selected],
                [100.0 * float(row["relative_error"]) for row in selected],
                marker=markers[estimator],
                color=colors[class_name],
                s=24,
                alpha=0.78,
            )
    axes[1].axhline(5.0, color="#666666", ls="--", lw=1, label="5% target")
    axes[1].set_yscale("log")
    axes[1].set_xticks([100, 200, 500])
    axes[1].set_xlim(65, 535)
    axes[1].set_ylim(8e-4, 6.2)
    axes[1].set_xlabel("Population n")
    axes[1].set_ylabel("Absolute relative error (%)")
    axes[1].set_title("(b) Every class and mixture")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig_phase3_heterogeneity.png")


def make_estimator_figure(data: dict[str, object], raw_rows: list[dict[str, str]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    colors = {100: "#4c78a8", 200: "#f28e2b", 500: "#59a14f"}
    for n in (100, 200, 500):
        effects = [
            row
            for row in data["paired_estimator_effects"]
            if int(row["n"]) == n and row["class"] == "asymmetric"
        ]
        effects.sort(key=lambda row: float(row["asymmetric_fraction"]))
        fractions = np.asarray(
            [100.0 * float(row["asymmetric_fraction"]) for row in effects]
        )
        relative = np.asarray([100.0 * float(row["paired_relative_change"]) for row in effects])
        axes[0].plot(
            fractions,
            relative,
            marker="o",
            ms=4,
            lw=1.5,
            color=colors[n],
            label=f"n={n}",
        )
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Asymmetric devices (%)")
    axes[0].set_ylabel("Paired OL-MAP AoII change (%)")
    axes[0].set_title("(a) Estimator effect")
    axes[0].set_xticks([25, 50, 75, 100])
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)

    selected = [
        row
        for row in raw_rows
        if int(row["n"]) == 200
        and float(row["asymmetric_fraction"]) == 0.5
        and row["class"] == "asymmetric"
    ]
    estimators = ("decode_hold", "open_loop_map")
    false_alarm = []
    missed = []
    for estimator in estimators:
        group = [row for row in selected if row["estimator"] == estimator]
        false_alarm.append(np.mean([float(row["false_alarm_probability"]) for row in group]))
        missed.append(np.mean([float(row["missed_state_probability"]) for row in group]))
    positions = np.arange(2)
    axes[1].bar(
        positions,
        false_alarm,
        width=0.58,
        color="#76b7b2",
        label=r"false alarm: $X=0,\hat X=1$",
    )
    axes[1].bar(
        positions,
        missed,
        width=0.58,
        bottom=false_alarm,
        color="#e15759",
        label=r"missed state: $X=1,\hat X=0$",
    )
    totals = np.asarray(false_alarm) + np.asarray(missed)
    for position, total in zip(positions, totals):
        axes[1].text(position, total + 0.006, f"{total:.3f}", ha="center", va="bottom")
    axes[1].set_xticks(positions, ["D&H", "OL-MAP"])
    axes[1].set_ylim(0, 0.27)
    axes[1].set_ylabel("Stationary probability")
    axes[1].set_title("(b) Error decomposition, n=200, 50/50")
    axes[1].grid(axis="y", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig_phase3_estimators.png")


def main() -> None:
    _style()
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    with RAW.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    make_accuracy_figure(data)
    make_estimator_figure(data, raw_rows)


if __name__ == "__main__":
    main()
