"""Evaluate students on fixed episode sets across visual domains.

Every env plays exactly one episode per (domain, model); the RNG is reseeded per domain so all
models see the same initial states and the same sampled visuals.
"""

import argparse
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--students", nargs="+", required=True, help="name=path/to/student.pt")
parser.add_argument("--domains", default="all", help="comma list, or 'all'")
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--out", default="runs/eval/results.csv")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import envs  # noqa: F401
from envs.franka_lift_vision import goal_reached
from envs.visual_dr import DOMAINS, domain, FrankaLiftDREnvCfg, postfx_rgb
from networks.vision_encoder import VisionStudent


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


domains = list(DOMAINS) if args.domains == "all" else args.domains.split(",")
cfg = FrankaLiftDREnvCfg()
cfg.scene.num_envs = args.episodes

with launch_simulation(cfg, args):
    base = gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg).unwrapped
    dev = base.device
    dr = base.event_manager.get_term_cfg("visual_dr").func
    act_dim = base.action_manager.total_action_dim
    obs, _ = base.reset()
    pro_dim = obs["student_proprio"].shape[1]

    students = {}
    for spec in args.students:
        name, path = spec.split("=", 1)
        net = VisionStudent(pro_dim, act_dim, img_size=obs["student_rgb"].shape[1]).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        students[name] = net.eval()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    f = open(args.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["model", "domain", "episodes", "success", "ci_lo", "ci_hi"])

    steps = base.max_episode_length
    results = {}
    for dom in domains:
        dr.r = domain(dom)
        for name, net in students.items():
            t0 = time.time()
            torch.manual_seed(args.seed)
            base.seed(args.seed)
            obs, _ = base.reset()
            reached = torch.zeros(base.num_envs, dtype=torch.bool, device=dev)
            finished = torch.zeros_like(reached)
            with torch.no_grad():
                for _ in range(steps):
                    rgb = postfx_rgb(obs["student_rgb"], base.postfx)
                    a = net(rgb, obs["student_proprio"])
                    reached |= goal_reached(base) & ~finished
                    obs, _, term, trunc, _ = base.step(a)
                    finished |= term | trunc
                    if bool(finished.all()):
                        break
            k, n = int(reached.sum()), base.num_envs
            lo, hi = wilson(k, n)
            results[(name, dom)] = k / n
            w.writerow([name, dom, n, round(k / n, 4), round(lo, 4), round(hi, 4)])
            f.flush()
            print(f"{name:>16} {dom:>16}  {k}/{n} = {k / n:.3f}  [{lo:.3f}, {hi:.3f}]  {time.time() - t0:.0f}s")
    f.close()

    if "source" in domains:
        print("\ndegradation vs source (%)")
        for name in students:
            src = results[(name, "source")]
            row = [f"{d}={100 * (src - results[(name, d)]) / max(src, 1e-6):.1f}" for d in domains if d != "source"]
            print(f"{name:>16}  " + "  ".join(row))
    base.close()
