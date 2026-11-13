"""Render a grid of student camera frames to check framing."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--out", default="media/camera_check.png")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch
import torchvision

import envs  # noqa: F401
from envs.franka_lift_vision import FrankaLiftVisionEnvCfg

cfg = FrankaLiftVisionEnvCfg()
cfg.scene.num_envs = args.num_envs

with launch_simulation(cfg, args):
    env = gym.make("VisualDR-Lift-Franka-v0", cfg=cfg)
    obs, _ = env.reset()
    act = torch.zeros(env.unwrapped.num_envs, env.unwrapped.action_manager.total_action_dim, device=env.unwrapped.device)
    for _ in range(args.steps):
        obs, *_ = env.step(act)

    rgb = obs["student_rgb"]
    print("student_rgb", tuple(rgb.shape), rgb.dtype, "proprio", tuple(obs["student_proprio"].shape))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    x = rgb.permute(0, 3, 1, 2).float()
    if rgb.dtype == torch.uint8:
        x = x / 255.0
    torchvision.utils.save_image(torchvision.utils.make_grid(x, nrow=4), args.out)
    print("saved", args.out)
    env.close()
