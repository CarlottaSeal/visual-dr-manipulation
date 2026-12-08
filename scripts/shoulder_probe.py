"""State teacher success under shoulder plant changes; several teachers, several plants, one CSV."""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teachers", nargs="+", default=["nominal=runs/teacher/2026-11-12_22-59-58/model_1499.pt"],
                    help="label=checkpoint")
parser.add_argument("--out", default=None)
parser.add_argument("--plants", nargs="+", default=["nominal"], help="e.g. static=0.2,armature=0.5")
parser.add_argument("--episodes", type=int, default=512)
parser.add_argument("--seed", type=int, default=1234)
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import envs  # noqa: F401
from envs import shoulder
from envs.franka_lift_vision import FrankaLiftTeacherEnvCfg, goal_reached, lifted_in_hand
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.contrib.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg

cfg = FrankaLiftTeacherEnvCfg()
cfg.scene.num_envs = args.episodes

with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make("VisualDR-Lift-Franka-Teacher-v0", cfg=cfg))
    base = env.unwrapped
    dev = base.device
    robot = base.scene["robot"]
    agent_cfg = LiftCubePPORunnerCfg()
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg.device = dev
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(env, agent_cfg)
    nominal = shoulder.read(robot)[0].clone()
    print("nominal shoulder", dict(zip(shoulder.PARAMS, nominal.tolist())))
    E = args.episodes
    rows = []
    for label, ck in (t.split("=", 1) for t in args.teachers):
        runner.load(ck)
        teacher = runner.get_inference_policy(device=dev)
        for spec in args.plants:
            v = shoulder.parse(spec, nominal)
            shoulder.write(robot, v.expand(E, -1))
            torch.manual_seed(args.seed)
            base.seed(args.seed)
            base.reset()
            obs = env.get_observations()
            reached = torch.zeros(E, dtype=torch.bool, device=dev)
            lifted, dropped, finished = (torch.zeros_like(reached) for _ in range(3))
            with torch.no_grad():
                for _ in range(base.max_episode_length):
                    live = ~finished
                    reached |= goal_reached(base) & live
                    lifted |= lifted_in_hand(base, 0.04).bool() & live
                    obs, _, done, extras = env.step(teacher(obs))
                    d = done.bool()
                    dropped |= d & ~extras["time_outs"].bool() & live
                    finished |= d
                    if bool(finished.all()):
                        break
            ok = reached
            row = [ok, ~ok & lifted & ~dropped, ~ok & ~lifted & ~dropped, ~ok & dropped]
            rows.append({"teacher": label, "plant": spec, "success": row[0].float().mean().item(),
                         "missed": row[1].float().mean().item(), "no_lift": row[2].float().mean().item(),
                         "dropped": row[3].float().mean().item()})
            print(f"{label:>12} {spec:>40}  success={row[0].float().mean():.3f} missed={row[1].float().mean():.3f} "
                  f"no_lift={row[2].float().mean():.3f} dropped={row[3].float().mean():.3f}")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    env.close()
