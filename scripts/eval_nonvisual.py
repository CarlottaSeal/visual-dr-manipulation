"""Shifts the camera can't see: latency and dynamics, on the source visuals.

The state teacher runs alongside the students as a reference that never looks at pixels: a shift
that also breaks the teacher is a dynamics/control problem, one that breaks only the students is
a perception problem. Dynamics shifts are set once at startup, so each runs in its own process.
For each student a second, teacher-driven pass gives act_rmse: student vs teacher action on the
same states. Low act_rmse with closed-loop failure points at compounding error, not perception.
Latency is simulated in the loop: action delay = commands reach the robot k policy steps (20 ms
each) late; image delay = the student sees the frame from k steps ago, proprio stays current.
"""

import argparse
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", default="runs/teacher/2026-11-12_22-59-58/model_1499.pt")
parser.add_argument("--students", nargs="*", default=[], help="name=path/to/student.pt")
parser.add_argument("--dynamics", default="nominal", help="nominal | mass=4 | friction=0.3 | stiffness=0.5 | damping=3 | shoulder=stiffness=36,viscous=4")
parser.add_argument("--act_delay", default="0", help="comma list of delays in policy steps")
parser.add_argument("--img_delay", default="0")
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--out", default="results/nonvisual.csv")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import envs  # noqa: F401
from envs import shoulder
from envs.franka_lift_vision import goal_reached, lifted_in_hand
from envs.visual_dr import FrankaLiftDREnvCfg, postfx_rgb
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.contrib.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg
from networks.vision_encoder import VisionStudent

cfg = FrankaLiftDREnvCfg()
cfg.scene.num_envs = args.episodes
kind, _, val = args.dynamics.partition("=")
if kind == "mass":
    cfg.events.dyn = EventTermCfg(func=base_mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("object"), "mass_distribution_params": (float(val),) * 2, "operation": "scale"})
elif kind == "friction":
    f = (float(val),) * 2
    cfg.events.dyn = EventTermCfg(func=base_mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("object"), "static_friction_range": f, "dynamic_friction_range": f,
        "restitution_range": (0.0, 0.0), "num_buckets": 1})
elif kind in ("stiffness", "damping"):
    cfg.events.dyn = EventTermCfg(func=base_mdp.randomize_actuator_gains, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"]),
        f"{kind}_distribution_params": (float(val),) * 2, "operation": "scale"})
elif kind not in ("nominal", "shoulder"):
    raise ValueError(args.dynamics)

with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg))
    base = env.unwrapped
    dev = base.device
    obj = base.scene["object"]
    if kind == "shoulder":
        robot = base.scene["robot"]
        shoulder.write(robot, shoulder.parse(val, shoulder.read(robot)[0].clone()).expand(base.num_envs, -1))
    print("cube mass", obj.data.body_mass.torch[0].tolist())

    agent_cfg = LiftCubePPORunnerCfg()
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg.device = dev
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(args.teacher)
    teacher = runner.get_inference_policy(device=dev)

    obs = env.get_observations()
    pro_dim, size = obs["student_proprio"].shape[1], obs["student_rgb"].shape[1]
    models = {"teacher": None}
    for spec in args.students:
        name, path = spec.split("=", 1)
        net = VisionStudent(pro_dim, env.num_actions, img_size=size).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        models[name] = net.eval()

    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    f = open(args.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["model", "dynamics", "act_delay", "img_delay", "success", "missed_goal", "no_lift", "dropped",
                    "act_rmse"])

    E = args.episodes
    delays = [(int(a), 0) for a in args.act_delay.split(",")] + [(0, int(i)) for i in args.img_delay.split(",") if i != "0"]
    for act_k, img_k in delays:
        for name, net in models.items():
            if name == "teacher" and img_k:
                continue
            torch.manual_seed(args.seed)
            base.seed(args.seed)
            base.reset()
            obs = env.get_observations()
            acts = collections.deque([torch.zeros(E, env.num_actions, device=dev)] * act_k)
            imgs = collections.deque(maxlen=img_k + 1)
            reached = torch.zeros(E, dtype=torch.bool, device=dev)
            lifted, dropped, finished = (torch.zeros_like(reached) for _ in range(3))
            with torch.no_grad():
                for _ in range(base.max_episode_length):
                    if net is None:
                        a = teacher(obs)
                    else:
                        imgs.append(postfx_rgb(obs["student_rgb"], base.postfx))
                        a = net(imgs[0], obs["student_proprio"])
                    acts.append(a)
                    live = ~finished
                    reached |= goal_reached(base) & live
                    lifted |= lifted_in_hand(base, 0.04).bool() & live
                    obs, _, done, extras = env.step(acts.popleft())
                    d = done.bool()
                    dropped |= d & ~extras["time_outs"].bool() & live
                    finished |= d
                    if bool(finished.all()):
                        break
            ok = reached
            row = [ok, ~ok & lifted & ~dropped, ~ok & ~lifted & ~dropped, ~ok & dropped]
            row = [round(float(v.float().mean()), 3) for v in row]
            rmse = ""
            if net is not None:
                torch.manual_seed(args.seed)
                base.seed(args.seed)
                base.reset()
                obs = env.get_observations()
                imgs.clear()
                acts = collections.deque([torch.zeros(E, env.num_actions, device=dev)] * act_k)
                err, cnt = 0.0, 0
                finished = torch.zeros(E, dtype=torch.bool, device=dev)
                with torch.no_grad():
                    for t in range(base.max_episode_length):
                        a_t = teacher(obs)
                        imgs.append(postfx_rgb(obs["student_rgb"], base.postfx))
                        if t > 0:  # t = 0 still shows the previous episode's frame
                            live = ~finished
                            err += float(((net(imgs[0], obs["student_proprio"]) - a_t).pow(2).mean(1) * live).sum())
                            cnt += int(live.sum())
                        acts.append(a_t)
                        obs, _, done, _ = env.step(acts.popleft())
                        finished |= done.bool()
                rmse = round((err / max(cnt, 1)) ** 0.5, 4)
            w.writerow([name, args.dynamics, act_k, img_k, *row, rmse])
            f.flush()
            print(f"{name:>10} {args.dynamics:>12} act+{act_k} img+{img_k}  success={row[0]} missed={row[1]} "
                  f"no_lift={row[2]} dropped={row[3]} act_rmse={rmse}")
    f.close()
    env.close()
