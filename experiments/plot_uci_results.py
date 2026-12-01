"""Plot the corrected UCI LSTM sweep from its aggregate CSV."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SUMMARY = Path("results/uci_lstm_summary.csv")
OUTPUT = Path("results/figures/uci_lstm_results.png")


def main():
    summary = pd.read_csv(SUMMARY)
    data = summary.loc[(summary["dataset"] == "uci") & (summary["model"] == "lstm")].copy()
    data["case"] = [
        f"{kind.title()} · {speed} · {severity:g}"
        for kind, speed, severity in zip(data["shift_type"], data["speed"], data["severity"])
    ]
    data["coverage_pct"] = data["post_cov_mean"] * 100
    data["width_mw"] = data["width_mean"] / 1000
    data["recovered_pct"] = data["n_recovered"] / data["n_seeds"] * 100
    metrics = [
        ("coverage_pct", "Post-shift coverage (%)", "Blues", (0, 100), ".1f"),
        ("recovered_pct", "Recovered or never below threshold (%)", "Greens", (0, 100), ".0f"),
        ("recovery_mean", "Recovery time among recovered runs (h)", "Oranges", (0, None), ".0f"),
        ("width_mw", "Mean finite interval width (MW)", "Purples", (0, None), ".1f"),
        ("streak_mean", "Mean longest miss streak (h)", "Reds", (0, None), ".1f"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
    fig.suptitle("UCI electricity with corrected shift scaling", fontsize=20, weight="bold")
    for ax, (metric, title, palette, limits, digits) in zip(axes.flat, metrics):
        pivot = data.pivot(index="case", columns="gamma", values=metric).sort_index(axis=1)
        values = pivot.to_numpy()
        cmap = plt.get_cmap(palette).with_extremes(bad="#dedede")
        plot = ax.imshow(values, cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            valid = np.isfinite(value)
            color = "white" if valid and plot.norm(value) > .62 else "#202832"
            label = format(value, digits) if valid else "—"
            ax.text(col, row, label, ha="center", va="center", color=color, fontsize=9)
        ax.set_xticks(range(len(pivot.columns)),
                      ["Split CP" if g == 0 else f"{g:g}" for g in pivot.columns], rotation=25)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_title(title, fontsize=11, weight="bold")
    note = axes.flat[-1]
    note.axis("off")
    note.text(.05, .70, "LSTM forecaster · five seeds per condition\n"
              "90% target coverage\n"
              "Numeric columns show ACI learning rate γ\n"
              "— indicates no recovered runs\n"
              "Recovery uses 50 consecutive steps at\n"
              "88% or higher in a 100-hour rolling window.",
              va="top", linespacing=1.7, transform=note.transAxes)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
