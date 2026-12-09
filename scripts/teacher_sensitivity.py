"""How sensitive each teacher's action is to its inputs, on its own rollouts.

A student has to read the cube position from pixels, with a few cm of error. If one teacher's
action moves more per cm of cube error, the same perception error costs its student more.
Per step: action change when one observation term is perturbed, action size, step-to-step change.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teachers", nargs="+", required=True, help="label=checkpoint")
parser.add_argument("--plants", nargs="+", default=["nominal"])
parser.add_argument("--episodes", type=int, default=256)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--out", default="results/teacher_sensitivity.csv")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import envs  # noqa: F401
from envs import shoulder
from envs.franka_lift_vision import FrankaLiftTeacherEnvCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.contrib.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg

# perturbation size per observation term (units of that term)
PERTURB = {"object_position": 0.01, "joint_pos": 0.01, "joint_vel": 0.1}

cfg = FrankaLiftTeacherEnvCfg()
cfg.scene.num_envs = args.episodes

with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make("VisualDR-Lift-Franka-Teacher-v0", cfg=cfg))
    base = env.unwrapped
    dev = base.device
    robot = base.scene["robot"]
    names = base.observation_manager.active_terms["policy"]
    dims = [d[0] for d in base.observation_manager.group_obs_term_dim["policy"]]
    starts = [sum(dims[:i]) for i in range(len(dims))]
    span = {n: slice(s, s + d) for n, s, d in zip(names, starts, dims)}
    print("policy obs terms", dict(zip(names, dims)))
    agent_cfg = LiftCubePPORunnerCfg()
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg.device = dev
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(env, agent_cfg)
    nominal = shoulder.read(robot)[0].clone()
    E = args.episodes
    gen = torch.Generator(device=dev).manual_seed(0)

    rows = []
    for label, ck in (t.split("=", 1) for t in args.teachers):
        runner.load(ck)
        teacher = runner.get_inference_policy(device=dev)
        for spec in args.plants:
            shoulder.write(robot, shoulder.parse(spec, nominal).expand(E, -1))
            torch.manual_seed(args.seed)
            base.seed(args.seed)
            base.reset()
            obs = env.get_observations()
            acc = {k: 0.0 for k in ["act_norm", "act_step"] + [f"sens_{n}" for n in PERTURB]}
            cnt = 0
            prev = None
            with torch.no_grad():
                for t in range(base.max_episode_length):
                    a = teacher(obs)
                    if t > 0:
                        acc["act_norm"] += a[:, :7].norm(dim=1).sum().item()
                        acc["act_step"] += (a[:, :7] - prev[:, :7]).norm(dim=1).sum().item()
                        for n, eps in PERTURB.items():
                            o = obs.clone()
                            sl = span[n]
                            d = torch.randn(E, sl.stop - sl.start, generator=gen, device=dev)
                            o["policy"][:, sl] += eps * d / d.norm(dim=1, keepdim=True)
                            acc[f"sens_{n}"] += (teacher(o)[:, :7] - a[:, :7]).norm(dim=1).sum().item()
                        cnt += E
                    prev = a
                    obs, _, done, _ = env.step(a)
            row = {"teacher": label, "plant": spec, **{k: v / cnt for k, v in acc.items()}}
            rows.append(row)
            print(f"{label:>12} {spec[:20]:>20} " + " ".join(f"{k}={v:.4f}" for k, v in row.items()
                                                             if k not in ("teacher", "plant")))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    env.close()
