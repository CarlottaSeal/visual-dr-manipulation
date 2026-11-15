"""Figures for the report from results/seed*.csv."""

import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["none", "lighting", "material", "camera", "postfx", "scene", "all"]
LABELS = ["no DR", "lighting", "material", "camera", "postfx", "scene", "all"]
GROUPS = ["lighting", "material", "camera", "postfx", "scene"]
DOMAINS = ["source"] + [f"shift_{g}" for g in GROUPS] + ["target_a", "target_b"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

runs = {}
for p in sorted(glob.glob(os.path.join(ROOT, "results", "seed*.csv"))):
    for r in csv.DictReader(open(p)):
        runs.setdefault((r["model"], r["domain"]), []).append(100 * float(r["success"]))
mean = np.array([[np.mean(runs[m, d]) for d in DOMAINS] for m in MODELS])
std = np.array([[np.std(runs[m, d], ddof=1) for d in DOMAINS] for m in MODELS])
n_seeds = len(runs["none", "source"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
out = os.path.join(ROOT, "media")

# heatmap
cmap = LinearSegmentedColormap.from_list("blue", ["#f5f9fe", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
fig, ax = plt.subplots(figsize=(8.2, 3.9))
ax.imshow(mean, cmap=cmap, vmin=0, vmax=100, aspect="auto")
for i in range(len(MODELS)):
    for j in range(len(DOMAINS)):
        c = "white" if mean[i, j] > 55 else INK
        ax.text(j, i - 0.12, f"{mean[i, j]:.1f}", ha="center", va="center", color=c, fontsize=9, weight="bold")
        ax.text(j, i + 0.22, f"±{std[i, j]:.1f}", ha="center", va="center", color=c, fontsize=7)
ax.set_xticks(range(len(DOMAINS)), [d.replace("shift_", "shift\n") .replace("target_", "target ") for d in DOMAINS])
ax.set_yticks(range(len(MODELS)), LABELS)
ax.set_ylabel("trained with")
ax.set_xlabel("evaluated on")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(DOMAINS)), minor=True)
ax.set_yticks(np.arange(-0.5, len(MODELS)), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
fig.tight_layout()
fig.savefig(os.path.join(out, "results_heatmap.png"), dpi=200)

# matched single group vs all vs none, per shift
series = [("no DR", "#2a78d6", lambda g: "none"), ("same group only", "#eb6834", lambda g: g), ("all groups", "#1baf7a", lambda g: "all")]
fig, ax = plt.subplots(figsize=(8.2, 3.0))
w = 0.26
x = np.arange(len(GROUPS))
for k, (name, color, pick) in enumerate(series):
    ys = [mean[MODELS.index(pick(g)), DOMAINS.index(f"shift_{g}")] for g in GROUPS]
    es = [std[MODELS.index(pick(g)), DOMAINS.index(f"shift_{g}")] for g in GROUPS]
    ax.bar(x + (k - 1) * w, ys, w - 0.03, color=color, label=name, zorder=2)
    ax.errorbar(x + (k - 1) * w, ys, es, fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=3)
ax.set_xticks(x, [f"shift_{g}" for g in GROUPS])
ax.set_ylabel("success (%)")
ax.set_ylim(0, 105)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(INK2)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
fig.tight_layout()
fig.savefig(os.path.join(out, "results_shift_bars.png"), dpi=200)
print(f"{n_seeds} seeds, saved figures to {out}")
