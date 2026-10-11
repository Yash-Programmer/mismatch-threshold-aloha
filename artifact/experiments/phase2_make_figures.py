"""Generate the two Phase 2 manuscript figures from archived JSON only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "artifact" / "results" / "summary"
FIGURES = ROOT / "artifact" / "figures"
MANUSCRIPT = ROOT / "manuscript"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 320,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, bbox_inches="tight")
    figure.savefig(MANUSCRIPT / name, bbox_inches="tight")
    plt.close(figure)


def bifurcation_figure(document: dict[str, object]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 3.55))
    axis = axes[0]
    first_label = {"stable": True, "unstable": True, "neutral": True}
    for branch in document["branches"]:
        p = branch["p"]
        for root in branch["roots"]:
            stability = root["stability"]
            color = {"stable": "#1f5aa6", "unstable": "#c43c39", "neutral": "#555555"}[stability]
            marker = "o" if stability == "stable" else "x"
            label = stability.capitalize() if first_label[stability] else None
            first_label[stability] = False
            axis.plot(p, root["q"], marker=marker, color=color, ms=3.2, mew=0.8, label=label)
    for fold in document["folds"]:
        if fold["admissible"]:
            axis.plot(fold["p"], fold["q"], marker="D", color="black", ms=4.2)
    regression = document["regression"]
    axis.plot(
        regression["p"],
        regression["active_count_closure"]["q"],
        marker="s",
        color="#2b8c4b",
        ms=5,
        label="finite-count mean",
    )
    simulation_q = 0.5 * (
        regression["simulation"]["all_correct_mean_q"]
        + regression["simulation"]["all_active_mean_q"]
    )
    axis.plot(regression["p"], simulation_q, marker="*", color="#7b3294", ms=7, label="simulation")
    axis.set_xlabel("Access probability $p$")
    axis.set_ylabel("Attempt probability $q$")
    axis.set_title("(a) All first-order equilibria")
    axis.grid(alpha=0.22, linewidth=0.5)
    left_handles, left_labels = axis.get_legend_handles_labels()

    axis = axes[1]
    closure = np.asarray(regression["active_count_probabilities"], dtype=float)
    simulation = np.asarray(
        regression["simulation"]["combined_active_count_probabilities"], dtype=float
    )
    counts = np.arange(closure.size)
    axis.plot(counts, closure, color="#2b8c4b", lw=1.8, label="active-count closure")
    axis.scatter(counts, simulation, color="#7b3294", s=8, alpha=0.8, label="simulation")
    for index, root in enumerate(regression["roots"]):
        active_count = 100.0 * root["q"] / regression["p"]
        axis.axvline(
            active_count,
            color="#1f5aa6" if root["stability"] == "stable" else "#c43c39",
            linestyle="-" if root["stability"] == "stable" else "--",
            linewidth=0.9,
            alpha=0.85,
            label="mean-field roots" if index == 0 else None,
        )
    axis.set_xlim(0, 36)
    axis.set_xlabel("Number of active devices $M$")
    axis.set_ylabel("Stationary probability")
    axis.set_title("(b) One finite stationary law, $p=0.24$")
    axis.grid(alpha=0.22, linewidth=0.5)
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout(w_pad=1.4, rect=(0, 0.13, 1, 1))
    figure.legend(
        left_handles,
        left_labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        fontsize=9,
    )
    save(figure, "fig_phase2_bifurcation.png")


def finite_n_figure(document: dict[str, object]) -> None:
    rows = [row for row in document["rows"] if row["a"] == 0.02]
    rows.sort(key=lambda row: row["n"])
    n = np.asarray([row["n"] for row in rows])
    simulated = np.asarray([row["simulation"]["aoii"]["mean"] for row in rows])
    low = np.asarray([row["simulation"]["aoii"]["ci95_low"] for row in rows])
    high = np.asarray([row["simulation"]["aoii"]["ci95_high"] for row in rows])
    first = np.asarray([row["first_order"]["aoii"] for row in rows])
    count = np.asarray([row["active_count"]["aoii"] for row in rows])
    pair = np.asarray(
        [np.nan if row["pair"] is None else row["pair"]["aoii"] for row in rows]
    )

    figure, axes = plt.subplots(1, 2, figsize=(7.15, 3.2))
    axis = axes[0]
    axis.errorbar(
        n,
        simulated,
        yerr=np.vstack((simulated - low, high - simulated)),
        fmt="o",
        color="black",
        capsize=2.5,
        lw=1,
        label="simulation (95% CI)",
    )
    axis.plot(n, first, "--s", color="#c43c39", ms=4, label="first-order MF")
    axis.plot(n, pair, ":^", color="#d98c20", ms=4, label="pair closure")
    axis.plot(n, count, "-D", color="#2b8c4b", ms=4, label="active-count closure")
    axis.set_xlabel("Population $n$")
    axis.set_ylabel("Mean pre-access AoII")
    axis.set_title("(a) Submitted validation settings")
    axis.grid(alpha=0.22, linewidth=0.5)
    axis.legend(frameon=False)

    axis = axes[1]
    first_error = 100.0 * np.abs(first / simulated - 1.0)
    count_error = 100.0 * np.abs(count / simulated - 1.0)
    pair_error = 100.0 * np.abs(pair / simulated - 1.0)
    axis.plot(n, first_error, "--s", color="#c43c39", ms=4, label="first-order MF")
    axis.plot(n, pair_error, ":^", color="#d98c20", ms=4, label="pair closure")
    axis.plot(n, count_error, "-D", color="#2b8c4b", ms=4, label="active-count closure")
    axis.axhline(5.0, color="#555555", linestyle="--", linewidth=0.8, label="5% target")
    axis.set_yscale("log")
    axis.set_xlabel("Population $n$")
    axis.set_ylabel("Absolute relative error (\%)")
    axis.set_title("(b) Collective-load correction")
    axis.grid(alpha=0.22, linewidth=0.5, which="both")
    axis.legend(
        frameon=True,
        framealpha=0.94,
        facecolor="white",
        edgecolor="none",
        loc="center left",
        bbox_to_anchor=(0.02, 0.46),
        borderpad=0.35,
        labelspacing=0.35,
        handlelength=1.8,
    )
    figure.tight_layout(w_pad=1.5)
    save(figure, "fig_phase2_finite_n.png")


def main() -> None:
    style()
    bifurcation = json.loads((SUMMARY / "phase2_bifurcation.json").read_text(encoding="utf-8"))
    finite_n = json.loads((SUMMARY / "phase2_finite_n_validation.json").read_text(encoding="utf-8"))
    bifurcation_figure(bifurcation)
    finite_n_figure(finite_n)
    print(FIGURES / "fig_phase2_bifurcation.png")
    print(FIGURES / "fig_phase2_finite_n.png")


if __name__ == "__main__":
    main()
