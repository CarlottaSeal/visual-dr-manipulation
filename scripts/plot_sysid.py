"""Figure for the shoulder sysid study from results/sysid_traj.csv and results/shoulder_eval.csv."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# label -> teachers averaged into one bar
TEACHERS = [(["base"], "original", "#8a8985"), (["ft_nominal"], "+300 it, nominal", "#2a78d6"),
            (["ft_ident"], "+300 it, identified", "#1baf7a"), (["ft_dr_long"], "+1500 it, shoulder DR", "#eb6834"),
            (["ft_dr_std_s0", "ft_dr_std_s1"], "+300 it, shoulder DR, noise reset (2 seeds)", "#d6a12a"),
            (["dr_scratch0", "dr_scratch1"], "shoulder DR from scratch (2 seeds)", "#7b4fd6")]
PLANTS = [("nominal", "nominal"), ("stiffness=36,viscous=4,armature=0.4,static=0.3,dynamic=0.3", "real\n(hidden)"),
          ("stiffness=24", "stiffness 24"), ("stiffness=60,armature=1", "stiffness 60\narmature 1"),
          ("stiffness=120,viscous=8", "stiffness 120\nviscous 8")]

traj = list(csv.DictReader(open(os.path.join(ROOT, "results", "sysid_traj.csv"))))
ev = {(r["teacher"], r["plant"]): float(r["success"]) for r in
      csv.DictReader(open(os.path.join(ROOT, "results", "shoulder_eval.csv")))}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})

t = np.array([float(r["t"]) for r in traj])
for key, label, color, lw, ls in [("target", "commanded target", INK2, 1.0, ":"),
                                  ("measured", "real robot (encoder)", INK, 2.2, "-"),
                                  ("nominal", "nominal model", "#2a78d6", 1.3, "-"),
                                  ("identified", "identified model", "#1baf7a", 1.3, "--")]:
    a.plot(t, [float(r[key]) for r in traj], color=color, lw=lw, ls=ls, label=label)
a.set_xlabel("time (s)")
a.set_ylabel("shoulder angle (rad)")
a.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))

x = np.arange(len(PLANTS))
w = 0.135
for k, (ms, label, color) in enumerate(TEACHERS):
    b.bar(x + (k - 2.5) * w, [100 * np.mean([ev[(m, p)] for m in ms]) for p, _ in PLANTS], w, color=color, label=label)
b.set_xticks(x, [lbl for _, lbl in PLANTS])
b.set_ylabel("teacher success (%)")
b.set_ylim(0, 105)
b.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.36))
for ax in (a, b):
    ax.grid(color=GRID, lw=0.8, axis="y" if ax is b else "both")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
out = os.path.join(ROOT, "media", "sysid.png")
fig.savefig(out, dpi=200)
print("saved", out)
