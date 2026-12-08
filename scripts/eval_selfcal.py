"""Correct a fixed camera bias without a calibration target: use the robot's own kinematics.

While the cube is in the hand, forward kinematics says where it is, with no camera involved. So
the carry residual (hand - goal, robot frame) can be measured on the robot itself. Calibration:
run a few episodes under the deployed camera and under the nominal one (commissioning), take the
difference of the mean residuals as the bias estimate, and subtract it from the goal the student
is given. The student does not follow a goal shift 1:1 (a 1 cm goal shift moves the cube ~1.5 cm),
so this is repeated: measure again with the current correction applied and add half of what is
left. Adding all of it overshoots and oscillates. Calibration and evaluation use different seeds, so the estimate is tested on new
cubes and goals. Nothing is retrained.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--students", nargs="+", required=True, help="name=path/to/student.pt")
parser.add_argument("--biases", default="shift_y=-0.1,shift_y=-0.05,shift_y=0.05,shift_y=0.1,aim_y=-0.06,aim_y=0.06")
parser.add_argument("--calib", type=int, default=20, help="calibration episodes per camera and round")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--step", type=float, default=0.5, help="fraction of the residual added per round after the first")
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--calib_seed", type=int, default=99)
parser.add_argument("--out", default="results/selfcal.csv")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

import envs  # noqa: F401
from envs.franka_lift_vision import goal_reached, lifted_in_hand
from envs.visual_dr import FrankaLiftDREnvCfg, Ranges, postfx_rgb
from isaaclab_tasks.contrib.lift import mdp
from networks.vision_encoder import VisionStudent

AXES = {"x": 0, "y": 1, "z": 2}
CARRY_FROM = 150
GOAL = slice(18, 21)  # goal xyz inside student_proprio: joint_pos (9), joint_vel (9), then the command


def bias(spec):
    if spec == "0":
        return Ranges()
    key, val = spec.split("=")
    kind, axis = key.split("_")
    v = [0.0, 0.0, 0.0]
    v[AXES[axis]] = float(val)
    return Ranges(**{f"cam_{kind}": tuple(v)})


cfg = FrankaLiftDREnvCfg()
cfg.scene.num_envs = args.episodes

with launch_simulation(cfg, args):
    base = gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg).unwrapped
    dev = base.device
    dr = base.event_manager.get_term_cfg("visual_dr").func
    obs, _ = base.reset()
    pro_dim, size = obs["student_proprio"].shape[1], obs["student_rgb"].shape[1]
    goal_cmd = base.command_manager.get_command("object_pose")
    assert torch.allclose(obs["student_proprio"][:, GOAL], goal_cmd[:, :3]), "goal is not where GOAL says"
    robot = base.scene["robot"]
    ee_frame = base.scene["ee_frame"]
    students = {}
    for spec in args.students:
        name, path = spec.split("=", 1)
        net = VisionStudent(pro_dim, base.action_manager.total_action_dim, img_size=size).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        students[name] = net.eval()

    def rollout(net, cam, seed, n, offset):
        """n episodes; the student's goal is shifted by -offset. Returns success, carry residuals."""
        dr.r = bias(cam)
        torch.manual_seed(seed)
        base.seed(seed)
        obs, _ = base.reset()
        reached = torch.zeros(base.num_envs, dtype=torch.bool, device=dev)
        finished = torch.zeros_like(reached)
        hand_res, cube_res = torch.zeros(base.num_envs, 3, device=dev), torch.zeros(base.num_envs, 3, device=dev)
        cnt = torch.zeros(base.num_envs, device=dev)
        with torch.no_grad():
            for t in range(base.max_episode_length):
                pro = obs["student_proprio"].clone()
                pro[:, GOAL] -= offset
                a = net(postfx_rgb(obs["student_rgb"], base.postfx), pro)
                reached |= goal_reached(base) & ~finished
                if t >= CARRY_FROM:
                    held = lifted_in_hand(base, 0.04).bool() & ~finished
                    goal = base.command_manager.get_command("object_pose")[:, :3]
                    # hand from forward kinematics, in the robot root frame (root yaw is identity here)
                    hand = ee_frame.data.target_pos_w.torch[:, 0] - robot.data.root_pos_w.torch
                    hand_res += (hand - goal) * held[:, None]
                    cube_res += (mdp.object_position_in_robot_root_frame(base) - goal) * held[:, None]
                    cnt += held
                obs, _, term, trunc, _ = base.step(a)
                finished |= term | trunc
                if bool(finished.all()):
                    break
        m = (cnt > 0)[:n]
        k = cnt[:n, None].clamp(min=1)
        return float(reached[:n].float().mean()), (hand_res[:n] / k)[m], (cube_res[:n] / k)[m]

    # resume after a crash: keep (model, bias) pairs that finished every round, drop partial ones
    done = set()
    if os.path.exists(args.out):
        old = list(csv.reader(open(args.out)))
        count = {}
        for r in old[1:]:
            count[r[0], r[1]] = count.get((r[0], r[1]), 0) + 1
        done = {k for k, v in count.items() if v == args.rounds + 1}
        with open(args.out, "w", newline="") as g:
            csv.writer(g).writerows([old[0]] + [r for r in old[1:] if (r[0], r[1]) in done])
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    f = open(args.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["model", "bias", "round", "calib_episodes", "est_x_cm", "est_y_cm", "est_z_cm",
                    "success", "carry_dx_cm", "carry_dy_cm", "carry_dz_cm", "carry_sd_dy_cm", "carry_dist_cm"])
    zero = torch.zeros(3, device=dev)
    for name, net in students.items():
        todo = [spec for spec in args.biases.split(",") if (name, spec) not in done]
        if not todo:
            continue
        _, ref, _ = rollout(net, "0", args.calib_seed, args.calib, zero)  # commissioning, nominal camera
        ref = ref.mean(0)
        for spec in todo:
            est = zero.clone()
            for rnd in range(args.rounds + 1):
                # round 0 is the uncorrected student; each later round first recalibrates, then evaluates
                if rnd > 0:
                    _, res, _ = rollout(net, spec, args.calib_seed + rnd, args.calib, est)
                    est = est + (1.0 if rnd == 1 else args.step) * (res.mean(0) - ref)
                s_ok, _, c = rollout(net, spec, args.seed, args.episodes, est)
                row = [*(round(float(v) * 100, 2) for v in est), round(s_ok, 3),
                       *(round(float(v) * 100, 2) for v in c.mean(0)), round(float(c[:, 1].std()) * 100, 2),
                       round(float(c.norm(dim=1).mean()) * 100, 2)]
                w.writerow([name, spec, rnd, args.calib, *row])
                f.flush()
                print(f"{name:>10} {spec:>14} round {rnd}  est=({row[0]}, {row[1]}, {row[2]})  success={row[3]}  "
                      f"carry=({row[4]}, {row[5]}, {row[6]})  sd_dy={row[7]}  |carry|={row[8]}")
    f.close()
    base.close()
