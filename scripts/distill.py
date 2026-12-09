"""DAgger: distill the state-based PPO teacher into an RGB + proprio student."""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", required=True, help="path to teacher model_*.pt")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--iters", type=int, default=300)
parser.add_argument("--steps_per_iter", type=int, default=24)
parser.add_argument("--updates_per_iter", type=int, default=40)
parser.add_argument("--batch", type=int, default=512)
parser.add_argument("--buffer", type=int, default=60000, help="samples kept on GPU (~49 KB each at 128px)")
parser.add_argument("--beta_iters", type=int, default=100, help="iters to anneal teacher-execution prob 1 -> 0")
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--groups", default="", help="comma list of DR groups to train under; empty = no DR")
parser.add_argument("--run", default="baseline")
parser.add_argument("--init", default="", help="student checkpoint to fine-tune from")
parser.add_argument("--shoulder_dr", action="store_true", help="per-env shoulder plant drawn once from the sysid box")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import psutil
import torch
import torch.nn.functional as F

import envs  # noqa: F401
from envs import shoulder
from envs.franka_lift_vision import goal_reached
from envs.visual_dr import TRAIN, FrankaLiftDREnvCfg, postfx_rgb, ranges
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.contrib.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg
from networks.vision_encoder import VisionStudent

torch.manual_seed(args.seed)
cfg = FrankaLiftDREnvCfg()
cfg.events.visual_dr.params["ranges"] = ranges([g for g in args.groups.split(",") if g], TRAIN)
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed

with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg))
    base = env.unwrapped
    dev = base.device
    if args.shoulder_dr:
        robot = base.scene["robot"]
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        shoulder.write(robot, shoulder.sample_box(base.num_envs, shoulder.read(robot)[0].clone(), gen))

    agent_cfg = LiftCubePPORunnerCfg()
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg.device = dev
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(args.teacher)
    teacher = runner.get_inference_policy(device=dev)

    obs = env.get_observations()
    proprio_dim = obs["student_proprio"].shape[1]
    img = obs["student_rgb"].shape[1:]
    student = VisionStudent(proprio_dim, env.num_actions, img_size=img[0]).to(dev)
    if args.init:
        student.load_state_dict(torch.load(args.init, map_location=dev))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)

    buf_rgb = torch.empty((args.buffer, *img), dtype=torch.uint8, device=dev)
    buf_pro = torch.empty((args.buffer, proprio_dim), device=dev)
    buf_act = torch.empty((args.buffer, env.num_actions), device=dev)
    buf_n, buf_ptr = 0, 0

    def push(rgb, pro, act):
        global buf_n, buf_ptr
        idx = (torch.arange(rgb.shape[0], device=dev) + buf_ptr) % args.buffer
        buf_rgb[idx], buf_pro[idx], buf_act[idx] = rgb, pro, act
        buf_ptr = (buf_ptr + rgb.shape[0]) % args.buffer
        buf_n = min(buf_n + rgb.shape[0], args.buffer)

    out_dir = os.path.join("runs", args.run, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    log_f = open(os.path.join(out_dir, "log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "beta", "loss", "reward", "success", "episodes", "sec", "ram_gb", "vram_gb"])
    proc = psutil.Process()

    reached = torch.zeros(base.num_envs, dtype=torch.bool, device=dev)
    t0 = time.time()
    for it in range(args.iters):
        beta = max(0.0, 1.0 - it / args.beta_iters) if args.beta_iters else 0.0
        student.eval()
        rew_sum, succ, eps = 0.0, 0, 0
        with torch.no_grad():
            for _ in range(args.steps_per_iter):
                a_t = teacher(obs)
                rgb = postfx_rgb(obs["student_rgb"], base.postfx)
                push(rgb, obs["student_proprio"], a_t)
                a_s = student(rgb, obs["student_proprio"])
                use_t = (torch.rand(base.num_envs, 1, device=dev) < beta).float()
                reached |= goal_reached(base)
                obs, rew, done, _ = env.step(use_t * a_t + (1 - use_t) * a_s)
                d = done.bool()
                succ += int(reached[d].sum())
                eps += int(d.sum())
                reached[d] = False
                rew_sum += float(rew.mean())

        student.train()
        loss_sum = 0.0
        for _ in range(args.updates_per_iter):
            i = torch.randint(0, buf_n, (args.batch,), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = student(buf_rgb[i], buf_pro[i])
            loss = F.mse_loss(pred.float(), buf_act[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item()

        row = [it, round(beta, 3), loss_sum / args.updates_per_iter, rew_sum / args.steps_per_iter,
               succ / max(eps, 1), eps, round(time.time() - t0),
               round(proc.memory_info().rss / 2**30, 1), round(torch.cuda.max_memory_allocated() / 2**30, 1)]
        log.writerow(row)
        log_f.flush()
        print("it {} beta {:.2f} loss {:.4f} rew {:.3f} success {:.2f} ({} eps) {}s ram {}G vram {}G".format(*row))
        if (it + 1) % 50 == 0 or it == args.iters - 1:
            torch.save(student.state_dict(), os.path.join(out_dir, f"student_{it + 1}.pt"))

    log_f.close()
    env.close()
