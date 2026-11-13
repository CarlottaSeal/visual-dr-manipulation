"""Render a grid of student camera frames, nominal or under a set of DR groups."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--groups", default="", help="comma list of DR groups, empty = nominal")
parser.add_argument("--test", action="store_true", help="use the held-out ranges")
parser.add_argument("--out", default="media/camera_check.png")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch
import torchvision

import envs  # noqa: F401
from envs.visual_dr import TEST, TRAIN, FrankaLiftDREnvCfg, postfx_rgb, ranges

cfg = FrankaLiftDREnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.events.visual_dr.params["ranges"] = ranges([g for g in args.groups.split(",") if g], TEST if args.test else TRAIN)

with launch_simulation(cfg, args):
    env = gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg)
    base = env.unwrapped
    obs, _ = env.reset()
    act = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    for _ in range(args.steps):
        obs, *_ = env.step(act)

    rgb = postfx_rgb(obs["student_rgb"], base.postfx)
    print("student_rgb", tuple(rgb.shape), rgb.dtype)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    x = rgb.permute(0, 3, 1, 2).float() / 255.0
    torchvision.utils.save_image(torchvision.utils.make_grid(x, nrow=4), args.out)
    print("saved", args.out)
    env.close()
