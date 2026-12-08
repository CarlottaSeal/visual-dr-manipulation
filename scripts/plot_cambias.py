"""Figure for the fixed camera bias study from results/cambias.csv."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [("none", "no DR", "#2a78d6"), ("camera", "camera DR", "#eb6834"), ("all", "all groups", "#1baf7a")]
FAMILIES = [("shift_y", "camera slid sideways (cm)", [-10, -5, 0, 5, 10]),
            ("aim_y", "camera turned: look-at moved (cm)", [-6, -3, 0, 3, 6])]

rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "cambias.csv"))))


def cell(model, spec, key):
    v = [float(r[key]) for r in rows if r["model"][:-1] == model and r["bias"] == spec]
    return np.mean(v), np.std(v, ddof=1)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex="col")
for col, (fam, xlabel, xs) in enumerate(FAMILIES):
    specs = ["0" if x == 0 else f"{fam}={x / 100:g}" for x in xs]
    for row, (key, ylabel, scale) in enumerate([("carry_dy_cm", "carry offset y (cm)", 1),
                                               ("success", "success (%)", 100)]):
        ax = axes[row, col]
        for k, (m, label, color) in enumerate(SERIES):
            mu, sd = zip(*(cell(m, s, key) for s in specs))
            x = np.array(xs) + (k - 1) * 0.25
            ax.errorbar(x, np.array(mu) * scale, np.array(sd) * scale, color=color, marker="o", ms=4, lw=1.6,
                        capsize=2, label=label)
        if row == 0:
            ax.axhline(0, color=INK2, lw=0.8)
        else:
            ax.set_ylim(0, 105)
            ax.set_xlabel(xlabel)
        if col == 0:
            ax.set_ylabel(ylabel)
        ax.grid(color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
axes[0, 0].legend(frameon=False, loc="upper left")
fig.tight_layout()
out = os.path.join(ROOT, "media", "cambias.png")
fig.savefig(out, dpi=200)
print("saved", out)
