"""Identify the hidden shoulder plant of the "real" robot from one excitation run.

The real robot is the same sim with shoulder parameters the identifier never sees. It plays a fixed
open-loop joint-target trajectory once; joint encoders are recorded with noise. Then CEM searches
the shoulder parameters, every population member being one parallel env replaying the same
trajectory. Damping is left at nominal: with a zero velocity target, PD damping and viscous
friction are the same torque, so only their sum is observable and viscous carries it.
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--real", default="stiffness=36,viscous=4,armature=0.4,static=0.3,dynamic=0.3")
parser.add_argument("--pop", type=int, default=2048)
parser.add_argument("--iters", type=int, default=12)
parser.add_argument("--elite", type=float, default=0.05)
parser.add_argument("--restarts", type=int, default=3)
parser.add_argument("--noise", type=float, default=2e-3, help="encoder noise, rad")
parser.add_argument("--out", default="results/sysid.csv")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import envs  # noqa: F401
from envs import shoulder
from envs.franka_lift_vision import FrankaLiftTeacherEnvCfg

SEARCH = shoulder.BOX
STEPS = 200

cfg = FrankaLiftTeacherEnvCfg()
cfg.scene.num_envs = args.pop


def excitation(dt, n, dev):
    """(STEPS, n, 8) actions: shoulder steps then a chirp, elbow sine, gripper open."""
    t = torch.arange(STEPS, device=dev) * dt
    a = torch.zeros(STEPS, 8, device=dev)
    steps = torch.tensor([-0.6, 0.4, -0.2], device=dev)
    seg = 1.5
    a[:, 1] = torch.where(t < seg, steps[(t / (seg / 3)).long().clamp(max=2)], 0.0)
    tc = (t - seg).clamp(min=0)
    f = 0.3 + (2.0 - 0.3) * tc / (STEPS * dt - seg)
    a[:, 1] += torch.where(t >= seg, -0.2 + 0.6 * torch.sin(2 * math.pi * f * tc), 0.0)
    a[:, 3] = 0.3 * torch.sin(2 * math.pi * 0.7 * t)
    a[:, 7] = 1.0
    return a[:, None].expand(-1, n, -1)


with launch_simulation(cfg, args):
    base = gym.make("VisualDR-Lift-Franka-Teacher-v0", cfg=cfg).unwrapped
    dev = base.device
    robot = base.scene["robot"]
    cube = base.scene["object"]
    j = shoulder.joint_index(robot)
    N = args.pop
    act = excitation(base.step_dt, N, dev)
    nominal = shoulder.read(robot)[0].clone()

    def run(values):
        """Play the excitation with per-env shoulder values; return shoulder q, qd (STEPS, N)."""
        shoulder.write(robot, values)
        base.reset()
        c0 = cube.data.root_pos_w.torch.clone()
        q, qd = [], []
        with torch.no_grad():
            for k in range(STEPS):
                base.step(act[k])
                q.append(robot.data.joint_pos.torch[:, j].clone())
                qd.append(robot.data.joint_vel.torch[:, j].clone())
        # the cube settles onto the table after reset by the same amount everywhere; more means a hit
        moved = (cube.data.root_pos_w.torch - c0).norm(dim=1)
        hit = moved - moved.median() > 0.005
        if hit.any():
            print(f"warning: excitation touched the cube in {int(hit.sum())} envs")
        return torch.stack(q), torch.stack(qd)

    real = shoulder.parse(args.real, nominal)
    gen = torch.Generator(device=dev).manual_seed(0)
    q_real, qd_real = run(real.expand(N, -1))
    q_meas = q_real[:, 0] + args.noise * torch.randn(STEPS, generator=gen, device=dev)
    qd_meas = (q_meas[1:] - q_meas[:-1]) / base.step_dt

    def cost(q):
        dq = q - q_meas[:, None]
        dv = (q[1:] - q[:-1]) / base.step_dt - qd_meas[:, None]
        return dq.pow(2).mean(0).sqrt() + 0.02 * dv.pow(2).mean(0).sqrt()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    names = [s[0] for s in SEARCH]
    best_all = None
    for r in range(args.restarts):
        torch.manual_seed(100 + r)
        mu = torch.full((len(SEARCH),), 0.5, device=dev)
        sd = torch.full((len(SEARCH),), 0.3, device=dev)
        for it in range(args.iters):
            u = (mu + sd * torch.randn(N, len(SEARCH), device=dev)).clamp(0, 1)
            vals = shoulder.from_unit(u, nominal)
            c = cost(run(vals)[0])
            k = max(2, int(args.elite * N))
            idx = c.topk(k, largest=False).indices
            mu = 0.3 * mu + 0.7 * u[idx].mean(0)
            sd = 0.3 * sd + 0.7 * u[idx].std(0)
            best = vals[idx[0]]
            est = shoulder.from_unit(mu[None], nominal)[0]
            row = {"restart": r, "iter": it, "best_cost": c[idx[0]].item(), "elite_cost": c[idx].mean().item()}
            row.update({n: est[shoulder.PARAMS.index(n)].item() for n in names})
            rows.append(row)
            print(f"restart {r} iter {it:2d} best {row['best_cost']:.5f} "
                  + " ".join(f"{n}={row[n]:.3f}" for n in names))
            if best_all is None or row["best_cost"] < best_all[0]:
                best_all = (row["best_cost"], best.clone())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # final estimate: mean of the restarts' last CEM means
    last = [rw for rw in rows if rw["iter"] == args.iters - 1]
    ident = nominal.clone()
    for n in names:
        ident[shoulder.PARAMS.index(n)] = sum(rw[n] for rw in last) / len(last)
    ident[shoulder.PARAMS.index("dynamic")] = ident[shoulder.PARAMS.index("static")]
    spec = ",".join(f"{n}={ident[shoulder.PARAMS.index(n)].item():.4g}" for n in shoulder.PARAMS)
    print("REAL ", args.real)
    print("IDENT", spec)

    # trajectories for the plot: measured, nominal model, identified model
    three = torch.stack([nominal, ident, real] + [nominal] * (N - 3))
    q3 = run(three)[0]
    c3 = cost(q3)
    print(f"fit rms: nominal {c3[0]:.5f}  identified {c3[1]:.5f}  true params {c3[2]:.5f}")
    with open(args.out.replace(".csv", "_traj.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "target", "measured", "nominal", "identified"])
        tgt = robot.data.default_joint_pos.torch[0, j].item() + 0.5 * act[:, 0, 1]
        for k in range(STEPS):
            w.writerow([f"{(k + 1) * base.step_dt:.3f}", f"{tgt[k].item():.5f}", f"{q_meas[k].item():.5f}",
                        f"{q3[k, 0].item():.5f}", f"{q3[k, 1].item():.5f}"])
    with open(args.out.replace(".csv", "_ident.txt"), "w") as f:
        f.write(spec + "\n")
    base.close()
