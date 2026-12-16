"""Plot the saved, untimed Anderson probes. The new plot is written beside this script."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


project = Path(__file__).resolve().parents[1]
output = project / "demos" / "anderson-step-comparison.pdf"
with (project / "demos/anderson_tv/diagnostic_1024.csv").open(newline="") as f:
    tv = list(csv.DictReader(f))
with (project / "demos/anderson_risk/diagnostics.csv").open(newline="") as f:
    risk = list(csv.DictReader(f))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.labelsize": 8.3,
    "axes.titlesize": 9.5,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.55,
    "pdf.fonttype": 42,
    "text.color": "#1c2429",
    "axes.labelcolor": "#1c2429",
    "xtick.color": "#374149",
    "ytick.color": "#374149",
})
fig, axes = plt.subplots(1, 2, figsize=(6.28, 2.16))
fig.subplots_adjust(left=.115, right=.99, bottom=.245, top=.845, wspace=.33)
for ax, title in zip(axes, ["Image deblurring", "Correlation calibration"]):
    ax.set_title(title, pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_color("#899194")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde1e4", linewidth=.45)
    ax.axhline(1, linestyle=(0, (3, 2)), color="#444b52", linewidth=.85)
    ax.tick_params(axis="both", width=.5, length=2.5, pad=3)

iterations = [row["index"] for row in tv]
ratio_tv = np.array([float(row["aa_next_relative_residual"]) /
                     float(row["plain_next_relative_residual"]) for row in tv])
assert np.allclose(ratio_tv, [float(row["aa_over_plain"]) for row in tv])
assert len(tv) == 9 and all(row["accepted"] == "True" for row in tv)
axes[0].scatter(range(len(tv)), ratio_tv, c="#155f6e", s=23, zorder=4,
                edgecolor="white", linewidth=.45)
axes[0].set_xticks(range(len(tv)), labels=iterations)
axes[0].set_xlim(-.5, len(tv)-.5)
axes[0].set_ylim(.906, 1.025)
axes[0].set_yticks([.92, .95, .98, 1, 1.02])
axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axes[0].set_ylabel("Next residual ratio (AA / DYS)", labelpad=3)

all_ratios = []
accepted_count = 0
for seed, offset, marker, color in [(11, -.175, "o", "#1e627e"),
                                    (22, 0, "s", "#b35a22"),
                                    (33, .175, "^", "#4c803d")]:
    selected = sorted([r for r in risk if int(r["seed"]) == seed],
                      key=lambda r: int(r["iteration"]))
    assert [int(row["iteration"]) for row in selected] == [1,2,4,8,16,32,64]
    ratio = np.array([float(row["anderson_next_relative"]) /
                      float(row["plain_next_relative"]) for row in selected])
    all_ratios.extend(ratio)
    accepted = np.array([row["accepted"] == "True" for row in selected])
    accepted_count += int(accepted.sum())
    x = np.arange(len(selected)) + offset
    axes[1].scatter(x[accepted], ratio[accepted],
                    marker=marker, s=21, color=color, edgecolor="white",
                    linewidth=.45, zorder=4, label=str(seed))
    axes[1].scatter(x[~accepted], ratio[~accepted], marker=marker, s=24,
                    facecolor="white", edgecolor=color, linewidth=1, zorder=4)
axes[1].set_xlim(-.56, 6.56)
axes[1].set_ylim(.90, 1.62)
axes[1].set_xticks(range(7), labels=[1,2,4,8,16,32,64])
axes[1].set_yticks([.9, 1, 1.2, 1.4, 1.6])
axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
axes[1].legend(loc="upper right", ncol=3, title="Data seed", title_fontsize=7.4,
               fontsize=7.3, alignment="left", frameon=False, borderaxespad=.22,
               labelspacing=.28, columnspacing=.7, handlelength=.9, handletextpad=.22)
fig.text(.55, .06, "Sampled iteration  $k$", ha="center", fontsize=8.7)
assert sum(ratio_tv < 1) == 7 and sum(r < 1 for r in all_ratios) == 9
assert len(all_ratios) == 21 and accepted_count == 17
fig.savefig(output, metadata={"Title": "Same-state next residual ratios for Anderson and ordinary DYS"})
print(output.resolve())
