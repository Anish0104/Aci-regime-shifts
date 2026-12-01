"""Plot the verified dataset and severity checks from the repo root."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.entsoe import load_entsoe
from data.shifts import inject_shift
from data.splits import chronological_split
from data.synthetic import generate_ar1
from data.uci import load_uci


OUTPUT = Path("results/figures/data_verification.png")


def main():
    uci = load_uci()
    corrected, onset = inject_shift(uci, "mean", "abrupt", 2)
    train_end, _ = chronological_split(len(uci))
    old_scale = uci[:train_end].std()
    new_scale = (corrected[onset] - uci[onset]) / 2
    ar1, ar1_onset = generate_ar1()
    italy, lockdown = load_entsoe()
    ink, teal, amber = "#24364b", "#007e7c", "#bd571d"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    fig.suptitle("Verification of the regime-shift datasets", fontsize=21, color=ink, weight="bold")

    ax = axes[0, 0]
    bars = ax.barh([0, 1], [2*old_scale/1000, old_scale/1000],
                   height=.3, color="#8796aa", label="Previous · raw std")
    seasonal = ax.barh([-.32, .68], [2*new_scale/1000, new_scale/1000],
                       height=.3, color=teal, label="Corrected · 24-hour difference std")
    for group in (bars, seasonal):
        ax.bar_label(group, fmt="%.1f", padding=4)
    ax.set_yticks([-.16, .84], ["Severity-2 jump", "Training scale"])
    ax.set(xlim=(0, 200), xlabel="Load (MW)", title="UCI shift magnitude")
    ax.legend(frameon=False, loc="center right")

    ax = axes[0, 1]
    offsets = np.arange(-48, 97)
    idx = onset + offsets
    ax.plot(offsets, (uci[idx] + (offsets >= 0) * 2 * old_scale)/1000,
            color="#8796aa", label="Previous scaling")
    ax.plot(offsets, corrected[idx]/1000, color=teal, label="Corrected scaling")
    ax.axvline(0, color=amber, linestyle="--", linewidth=1)
    ax.set(xlabel="Hours from injected onset", ylabel="Load (MW)", title="UCI severity-2 abrupt mean shift")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for row, (name, n, start) in enumerate([
        ("AR(1)", len(ar1), ar1_onset),
        ("UCI", len(uci), onset),
        ("ENTSO-E", len(italy), lockdown),
    ]):
        a, b = chronological_split(n)
        boundaries = np.array([0, a, b, n]) / n * 100
        for i, (color, label) in enumerate(zip(
                ["#e4ebf3", "#b8dce6", "#80c7be"], ["Train", "Calibration", "Test"])):
            left, right = boundaries[i:i+2]
            ax.barh(row, right-left, left=left, height=.57, color=color)
            if row == 0:
                ax.text((left+right)/2, row, label, ha="center", va="center", color=ink)
        ax.plot(start/n*100, row, marker="D", linestyle="none", color=amber, markersize=6,
                label="Shift onset" if row == 0 else None)
        ax.text(101, row, f"{n:,} obs.", va="center", color=ink)
    ax.set_yticks(range(3), ["AR(1)", "UCI", "ENTSO-E"])
    ax.invert_yaxis()
    ax.set(xlim=(0, 117), xlabel="Share of timeline (%)", title="Chronological splits and shift onsets")
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.22))

    ax = axes[1, 1]
    _, test_start = chronological_split(len(italy))
    days = np.arange(test_start, len(italy)) / 24 - lockdown / 24
    ax.plot(days, italy[test_start:]/1000, color=teal, linewidth=.75)
    ax.axvline(0, color=amber, linestyle="--", label="Mar 9, 2020 · 466 hours into test")
    ax.set(xlabel="Days from lockdown marker (UTC)", ylabel="Load (GW)", title="Italy ENTSO-E test segment")
    ax.legend(frameon=False)

    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.title.set_weight("bold")
        ax.title.set_color(ink)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
