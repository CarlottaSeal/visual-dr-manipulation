"""Fixed camera calibration bias: the camera sits slightly off its nominal pose, the same way in every episode.

Camera DR samples a fresh offset with a random sign each episode, so a student can learn to be
invariant to it. A miscalibrated real camera is different: one offset, always. The question is
whether that turns into a systematic, signed error at the grasp (the student reaches beside the
cube, always to the same side) rather than just a lower success rate.

Two families: shift moves eye and target together (the mount slid sideways), aim moves only the
target (the mount turned). Per episode the grasp attempt is the first step the gripper closes
with the hand at cube height; ee - cube (x, y) is recorded there, or at the closest approach if
it never closes. The cube has not moved yet at that point, so the offset is the student's aim.
The carry offset is cube - goal (robot frame), averaged over the steps from CARRY_FROM on where
the cube is lifted and in hand: where the student holds the cube once it thinks it is there.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--students", nargs="+", required=True, help="name=path/to/student.pt")
parser.add_argument("--biases", default="0,shift_y=-0.1,shift_y=-0.05,shift_y=0.05,shift_y=0.1,"
                    "aim_y=-0.06,aim_y=-0.03,aim_y=0.03,aim_y=0.06")
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--out", default="results/cambias.csv")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch

from isaaclab_tasks.contrib.lift import mdp

import envs  # noqa: F401
from envs.franka_lift_vision import goal_reached, lifted_in_hand
from envs.visual_dr import FrankaLiftDREnvCfg, Ranges, postfx_rgb
from networks.vision_encoder import VisionStudent

AXES = {"x": 0, "y": 1, "z": 2}
CARRY_FROM = 150  # of 250 steps; the carry is over by then in source episodes


def bias(spec):
    """'0' = nominal; 'shift_y=0.05' / 'aim_y=-0.03' (m)."""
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
    students = {}
    for spec in args.students:
        name, path = spec.split("=", 1)
        net = VisionStudent(pro_dim, base.action_manager.total_action_dim, img_size=size).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        students[name] = net.eval()

    cube_body = base.scene["object"]
    ee_frame = base.scene["ee_frame"]
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    f = open(args.out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["model", "bias", "success", "missed_goal", "no_lift", "dropped", "closed_at_cube", "mean_dx_cm", "mean_dy_cm", "std_dy_cm", "mean_abs_xy_cm",
                    "carried", "carry_dx_cm", "carry_dy_cm", "carry_dz_cm", "carry_dist_cm"])

    E = args.episodes
    for spec in args.biases.split(","):
        dr.r = bias(spec)
        for name, net in students.items():
            torch.manual_seed(args.seed)
            base.seed(args.seed)
            obs, _ = base.reset()
            reached = torch.zeros(E, dtype=torch.bool, device=dev)
            finished = torch.zeros_like(reached)
            lifted, dropped = torch.zeros_like(reached), torch.zeros_like(reached)
            grasp = torch.zeros(E, 2, device=dev)
            have = torch.zeros_like(reached)
            best = torch.full((E,), 1e9, device=dev)
            near = torch.zeros(E, 2, device=dev)
            carry, ncarry = torch.zeros(E, 3, device=dev), torch.zeros(E, device=dev)
            with torch.no_grad():
                for t in range(base.max_episode_length):
                    a = net(postfx_rgb(obs["student_rgb"], base.postfx), obs["student_proprio"])
                    cube = cube_body.data.root_pos_w.torch
                    ee = ee_frame.data.target_pos_w.torch[:, 0]
                    d = ee - cube
                    on_table = (cube[:, 2] - base.scene.env_origins[:, 2]) < 0.04
                    live = ~finished & on_table & ~have
                    if t > 0:  # t = 0 still shows the previous episode's frame
                        dist = d.norm(dim=1)
                        closer = live & (dist < best)
                        best = torch.where(closer, dist, best)
                        near[closer] = d[closer, :2]
                        attempt = live & (a[:, -1] < 0) & (d[:, 2].abs() < 0.03)
                        grasp[attempt] = d[attempt, :2]
                        have |= attempt
                    reached |= goal_reached(base) & ~finished
                    held = lifted_in_hand(base, 0.04).bool() & ~finished
                    lifted |= held
                    if t >= CARRY_FROM:
                        g = mdp.object_position_in_robot_root_frame(base) - base.command_manager.get_command("object_pose")[:, :3]
                        carry += g * held[:, None]
                        ncarry += held
                    obs, _, term, trunc, _ = base.step(a)
                    dropped |= term & ~finished
                    finished |= term | trunc
                    if bool(finished.all()):
                        break
            xy = torch.where(have[:, None], grasp, near) * 100
            ok = reached
            buckets = [ok, ~ok & lifted & ~dropped, ~ok & ~lifted & ~dropped, ~ok & dropped]
            row = [*(round(float(b.float().mean()), 3) for b in buckets), round(float(have.float().mean()), 3),
                   round(float(xy[:, 0].mean()), 2), round(float(xy[:, 1].mean()), 2), round(float(xy[:, 1].std()), 2),
                   round(float(xy.norm(dim=1).mean()), 2)]
            c = ncarry > 0
            g = carry[c] / ncarry[c, None] * 100
            row += [round(float(c.float().mean()), 3), *(round(float(v), 2) for v in g.mean(0)), round(float(g.norm(dim=1).mean()), 2)]
            w.writerow([name, spec, *row])
            f.flush()
            print(f"{name:>12} {spec:>14}  success={row[0]} missed={row[1]} no_lift={row[2]} dropped={row[3]} "
                  f"closed={row[4]} dx={row[5]} dy={row[6]} sd_dy={row[7]} |xy|={row[8]} carried={row[9]} "
                  f"carry=({row[10]}, {row[11]}, {row[12]}) |carry|={row[13]}")
    f.close()
    base.close()
