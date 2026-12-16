"""Rebuild the compressed-modes figure in Section 6 from the saved T4 run.

Run python plot_modes.py with NumPy and Matplotlib. Use --output to change
the destination. The stored signed columns appear in their original order.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N, P, PERIOD = 64, 4, 50.0
MU = 0.1


def energy(x):
    # tr(X^T H X) for H = -Delta_h/2 with the last site joined to the first.
    diff = np.roll(x, -1, axis=0) - x
    return 0.5 * (N / PERIOD)**2 * np.sum(diff**2)


def max_mass(x, width):
    """Largest share of each column's squared norm on any cyclic block."""
    mass = x**2 / np.sum(x**2, axis=0)
    return sum(np.roll(mass, -i, axis=0) for i in range(width)).max(axis=0)


def fourier_frame():
    # One energy-minimizing frame, with a cosine chosen in the final
    # two-dimensional eigenspace. Other bases are possible.
    theta = 2 * np.pi * np.arange(N) / N
    modes = np.column_stack((np.ones(N) / np.sqrt(2), np.cos(theta),
                             np.sin(theta), np.cos(2 * theta))) * np.sqrt(2 / N)
    lam = 2 * (N / PERIOD)**2 * np.sin(np.pi * np.arange(N) / N)**2
    np.testing.assert_allclose(energy(modes), np.sort(lam)[:P].sum())
    return modes


def computed_frame():
    with (RESULTS / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        trials = [row for row in csv.DictReader(stream)
                  if int(row["n"]) == N and int(row["seed"]) == 11
                  and row["method"] == "Certified"]
    assert {row["repeat"] for row in trials} == {"1", "2"}
    assert len(trials) == 2
    frames = []
    for row in trials:
        assert int(row["p"]) == P and float(row["mu"]) == MU
        assert row["status"] == "pass" and int(row["iterations"]) == 150
        name = f"{N}_11_{row['repeat']}_Certified.bin"
        frame = np.fromfile(RESULTS / "frames" / name, dtype="<f8").reshape(N, P, order="F")
        np.testing.assert_allclose(energy(frame) + MU * np.abs(frame).sum(),
                                   float(row["objective"]), rtol=1e-12)
        frames.append(frame)
    np.testing.assert_array_equal(*frames)
    return frames[0]


def draw(output):
    bases = (fourier_frame(), computed_frame())
    for label, mat in zip(("Fourier", "Computed"), bases):
        np.testing.assert_allclose(mat.T @ mat, np.eye(P), atol=1e-12)
        widths = [next(k for k in range(1, N + 1) if max_mass(mat, k)[j] >= .99)
                  for j in range(P)]
        print(label, "K", energy(mat), "l1", np.abs(mat).sum(), "99% widths", widths,
              "9-site shares", max_mass(mat, 9))
    assert np.all(max_mass(bases[1], 9) >= .99)
    assert np.all(max_mass(bases[1], 8) < .99)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    ink, blue, rust = "#273843", "#18527B", "#B44412"
    fig, axes = plt.subplots(1, 2, figsize=(6.42, 1.93))
    fig.subplots_adjust(left=.066, right=.971, bottom=.212, top=.852, wspace=.145)
    titles = [r"Fourier modes  ($\mu=0$)", r"Compressed modes  ($\mu=0.1$)"]
    # Repeat the first sample at x=50 only to draw the periodic closure.
    t = np.linspace(0, PERIOD, N + 1)
    for idx, (ax, mat, title, color) in enumerate(zip(axes, bases, titles, (blue, rust))):
        ax.set_xlim(0, PERIOD)
        ax.set_ylim(-.52, P - .48)
        ax.set_title(title, color=color, size=9.7, pad=3, weight="bold")
        for col in range(P):
            base = P - 1 - col
            z = np.r_[mat[:, col], mat[0, col]]
            ax.axhline(base, lw=.55, color="#B6C4CC", zorder=0)
            ax.fill_between(t, base, base + z, color=color, alpha=.15, linewidth=0)
            ax.plot(t, base + z, color=color, lw=1.4, solid_capstyle="round")
        ax.set_xticks(np.arange(0, 51, 10))
        ax.set_yticks(range(P), [str(j) for j in range(P, 0, -1)])
        ax.tick_params(axis="both", length=0, labelsize=8.1, pad=2.2, labelcolor=ink)
        if not idx:
            ax.set_ylabel("Mode", color=ink, fontsize=8.8, labelpad=3)
        ax.grid(axis="x", color="#E0E6EA", lw=.47)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.517, .01, "Position around the ring", va="bottom", ha="center",
             color=ink, size=9)
    fig.savefig(output, metadata={"Title": "Four modes on a periodic grid",
                                  "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("compressed-modes.pdf"))
    draw(parser.parse_args().output)
