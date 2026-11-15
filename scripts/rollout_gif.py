"""Record student-camera rollouts as a GIF: one row per model, one column per env.

Border turns green once the episode succeeds, red if it terminates early.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--students", nargs="+", required=True, help="name=path/to/student.pt")
parser.add_argument("--domain", default="target_a")
parser.add_argument("--num_envs", type=int, default=6)
parser.add_argument("--every", type=int, default=4, help="keep every n-th step")
parser.add_argument("--scale", type=float, default=1.5)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", default="media/rollout.gif")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import envs  # noqa: F401
from envs.franka_lift_vision import goal_reached
from envs.visual_dr import DOMAINS, FrankaLiftDREnvCfg, postfx_rgb
from networks.vision_encoder import VisionStudent

LABEL_W, BORDER = 110, 3
GREEN, RED = torch.tensor([40, 200, 60]), torch.tensor([210, 40, 40])

cfg = FrankaLiftDREnvCfg()
cfg.scene.num_envs = args.num_envs

with launch_simulation(cfg, args):
    base = gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg).unwrapped
    dev = base.device
    base.event_manager.get_term_cfg("visual_dr").func.r = DOMAINS[args.domain]
    act_dim = base.action_manager.total_action_dim
    obs, _ = base.reset()
    pro_dim, size = obs["student_proprio"].shape[1], obs["student_rgb"].shape[1]

    rows = {}
    for spec in args.students:
        name, path = spec.split("=", 1)
        net = VisionStudent(pro_dim, act_dim, img_size=size).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        net.eval()

        torch.manual_seed(args.seed)
        base.seed(args.seed)
        obs, _ = base.reset()
        reached = torch.zeros(base.num_envs, dtype=torch.bool, device=dev)
        dropped = torch.zeros_like(reached)
        last = None
        frames = []
        with torch.no_grad():
            for t in range(base.max_episode_length):
                rgb = postfx_rgb(obs["student_rgb"], base.postfx)
                last = rgb if last is None else torch.where(dropped[:, None, None, None], last, rgb)
                if t % args.every == 0:
                    x = last.cpu().clone()
                    for i in range(base.num_envs):
                        c = GREEN if reached[i] else RED if dropped[i] else None
                        if c is not None:
                            x[i, :BORDER], x[i, -BORDER:], x[i, :, :BORDER], x[i, :, -BORDER:] = c, c, c, c
                    frames.append(x)
                reached |= goal_reached(base) & ~dropped
                obs, _, term, _, _ = base.step(net(rgb, obs["student_proprio"]))
                dropped |= term & ~reached
        rows[name] = frames
        print(f"{name}: {int(reached.sum())}/{base.num_envs} reached")

    out = []
    font = ImageFont.load_default(size=18)
    for t in range(len(next(iter(rows.values())))):
        strips = []
        for frames in rows.values():
            x = frames[t].permute(0, 3, 1, 2).float()
            x = F.interpolate(x, scale_factor=args.scale, mode="bilinear").clamp(0, 255)
            strips.append(torch.cat(list(x), dim=2))
        grid = torch.cat(strips, dim=1).permute(1, 2, 0).byte().numpy()
        img = Image.new("RGB", (grid.shape[1] + LABEL_W, grid.shape[0]), "white")
        img.paste(Image.fromarray(grid), (LABEL_W, 0))
        d = ImageDraw.Draw(img)
        h = grid.shape[0] // len(rows)
        for r, name in enumerate(rows):
            d.text((10, r * h + h // 2 - 10), name, fill="black", font=font)
        out.append(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    dt = round(1000 * base.step_dt * args.every)
    out[0].save(args.out, save_all=True, append_images=out[1:], duration=dt, loop=0, optimize=True)
    print("saved", args.out, f"{os.path.getsize(args.out) / 1e6:.1f} MB")
    base.close()
