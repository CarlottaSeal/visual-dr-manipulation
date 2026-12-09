"""Train the state-based PPO teacher on the gain-corrected cube lift."""

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iters", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", default=None, help="checkpoint to fine-tune from")
parser.add_argument("--shoulder", default=None, help="fixed shoulder plant, e.g. stiffness=36,viscous=4")
parser.add_argument("--shoulder_dr", action="store_true", help="per-env shoulder plant drawn once from the sysid box")
parser.add_argument("--name", default="teacher")
parser.add_argument("--reset_std", type=float, default=None, help="after --resume, set the action noise std to this")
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

cfg = FrankaLiftTeacherEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed

with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make("VisualDR-Lift-Franka-Teacher-v0", cfg=cfg))
    robot = env.unwrapped.scene["robot"]
    nominal = shoulder.read(robot)[0].clone()
    if args.shoulder:
        shoulder.write(robot, shoulder.parse(args.shoulder, nominal).expand(args.num_envs, -1))
    if args.shoulder_dr:
        gen = torch.Generator(device=nominal.device).manual_seed(args.seed)
        shoulder.write(robot, shoulder.sample_box(args.num_envs, nominal, gen))
    agent_cfg = LiftCubePPORunnerCfg()
    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.iters
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    log_dir = os.path.abspath(os.path.join("runs", args.name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")))
    runner = create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)
    if args.resume:
        runner.load(args.resume)
    if args.reset_std is not None:
        with torch.no_grad():
            runner.alg.actor.distribution.std_param.fill_(args.reset_std)
    runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True)
    env.close()
