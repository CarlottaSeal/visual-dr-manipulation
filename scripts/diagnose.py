"""Where does a student break under a visual shift: perception or control?

Pass 1 (paired): the state teacher drives every env, so all domains replay the same physical
states and only the pixels change. On those frames, for every student:
  kp_drift  - mean move of the spatial-softmax keypoints vs the source frame (pixels)
  probe_cm  - error of a linear probe from keypoints to cube position, fit on source frames
  act_err   - RMS gap between student and teacher action on the same state, first 60 steps
Pass 2 (closed loop): each student acts; episodes are sorted into success / missed goal
(lifted but never at the goal) / no lift / dropped (cube fell off the table).
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", default="runs/teacher/2026-11-12_22-59-58/model_1499.pt")
parser.add_argument("--students", nargs="+", required=True, help="name=path/to/student.pt")
parser.add_argument("--domains", default="all")
parser.add_argument("--episodes", type=int, default=200)
parser.add_argument("--every", type=int, default=5, help="sample every n-th step in the paired pass")
parser.add_argument("--seed", type=int, default=1234)
parser.add_argument("--out", default="results/diagnose_seed0.csv")
parser.add_argument("--fig", default="media/keypoints.png")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym
import torch
import torch.nn.functional as F
import torchvision

import envs  # noqa: F401
from envs.franka_lift_vision import goal_reached, lifted_in_hand
from envs.visual_dr import DOMAINS, domain, FrankaLiftDREnvCfg, VisualDR, postfx_rgb
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.contrib.lift import mdp
from isaaclab_tasks.contrib.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg
from networks.vision_encoder import VisionStudent

domains = list(DOMAINS) if args.domains == "all" else args.domains.split(",")

# DR draws a domain-dependent number of random values; keep it off the task's RNG stream so
# cube spawn and goals match across domains
_dr_call = VisualDR.__call__


def _isolated(self, *a, **k):
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    _dr_call(self, *a, **k)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)


VisualDR.__call__ = _isolated
assert domains[0] == "source"
SHOT = 20  # step shown in the keypoint figure: arm approaching, cube still on the table
REACH = 60  # action error is measured over the reach and grasp phase only
cfg = FrankaLiftDREnvCfg()
cfg.scene.num_envs = args.episodes


def keypoints(net, rgb):
    e = net.encoder
    x = rgb.permute(0, 3, 1, 2).float() / 255.0
    return e.keypoints(e.backbone((x - e.mean) / e.std)).view(rgb.shape[0], -1, 2)  # (B, K, 2) in [-1, 1]


def ridge(x, y, lam=1e-2):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = torch.cat([(x - mu) / sd, torch.ones(len(x), 1, device=x.device)], 1)
    w = torch.linalg.solve(z.T @ z + lam * len(x) * torch.eye(z.shape[1], device=x.device), z.T @ y)
    return lambda q: torch.cat([(q - mu) / sd, torch.ones(len(q), 1, device=q.device)], 1) @ w


with launch_simulation(cfg, args):
    env = RslRlVecEnvWrapper(gym.make("VisualDR-Lift-Franka-DR-v0", cfg=cfg))
    base = env.unwrapped
    dev = base.device
    dr = base.event_manager.get_term_cfg("visual_dr").func

    agent_cfg = LiftCubePPORunnerCfg()
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    agent_cfg.device = dev
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(args.teacher)
    teacher = runner.get_inference_policy(device=dev)

    obs = env.get_observations()
    pro_dim, size = obs["student_proprio"].shape[1], obs["student_rgb"].shape[1]
    students = {}
    for spec in args.students:
        name, path = spec.split("=", 1)
        net = VisionStudent(pro_dim, env.num_actions, img_size=size).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        students[name] = net.eval()

    def reset(dom):
        dr.r = domain(dom)
        torch.manual_seed(args.seed)
        base.seed(args.seed)
        base.reset()
        return env.get_observations()

    # ---- pass 1: teacher-driven, paired frames
    feats, acts, cube, frames, paired = {}, {}, {}, {}, {}
    for dom in domains:
        obs = reset(dom)
        kp = {n: [] for n in students}
        err = {n: [] for n in students}
        pos, shots = [], []
        with torch.no_grad():
            for t in range(base.max_episode_length):
                a_t = teacher(obs)
                # the camera is not re-rendered on reset (num_rerenders_on_reset = 0), so the t = 0 frame
                # still shows the previous episode; skip it
                if t > 0 and t % args.every == 0:
                    rgb = postfx_rgb(obs["student_rgb"], base.postfx)
                    for n, net in students.items():
                        kp[n].append(keypoints(net, rgb))
                        err[n].append((net(rgb, obs["student_proprio"]) - a_t).pow(2).mean(1))
                    pos.append(mdp.object_position_in_robot_root_frame(base))
                    if t == SHOT:
                        shots = rgb[:4].clone()
                obs, _, _, _ = env.step(a_t)
        feats[dom] = {n: torch.stack(v, 1) for n, v in kp.items()}  # (E, T, K, 2)
        acts[dom] = {n: torch.stack(v, 1) for n, v in err.items()}  # (E, T)
        cube[dom] = torch.stack(pos, 1)  # (E, T, 3)
        frames[dom] = shots
        # GPU physics is not bit-exact; an env whose rollout forked (e.g. a regrasp) is left out of the drift metric
        paired[dom] = (cube[dom] - cube["source"]).norm(dim=-1).amax(1) < 0.02
        print(f"paired {dom:>16}  {int(paired[dom].sum())}/{args.episodes} envs within 2 cm of the source states")

    E = args.episodes
    tr, te = slice(0, int(0.75 * E)), slice(int(0.75 * E), E)
    rows, probes = {}, {}
    for n in students:
        f = feats["source"][n]
        probe = ridge(f[tr].flatten(2).flatten(0, 1).double(), cube["source"][tr].flatten(0, 1).double())
        probes[n] = probe
        for dom in domains:
            k = feats[dom][n]
            m = paired[dom]
            drift_px = ((k[m] - f[m]).norm(dim=-1).mean() * size / 2).item()
            pred = probe(k[te].flatten(2).flatten(0, 1).double())
            probe_cm = (100 * (pred - cube[dom][te].flatten(0, 1).double()).norm(dim=-1).mean()).item()
            act_err = acts[dom][n][:, :REACH // args.every].mean().sqrt().item()
            rows[n, dom] = [round(drift_px, 2), round(probe_cm, 2), round(act_err, 4)]

    # keypoint figure: the 12 keypoints the probe leans on most, for the first and last student
    show = [list(students)[0], list(students)[-1]]
    cols = [d for d in ("source", "shift_lighting", "shift_material", "shift_camera", "shift_postfx") if d in domains]
    palette = torch.tensor([[230, 60, 60], [60, 120, 230], [40, 180, 90], [240, 170, 0], [200, 80, 200], [0, 200, 200],
                            [255, 255, 255], [120, 60, 20], [255, 120, 160], [100, 100, 255], [180, 230, 60], [0, 0, 0]])
    tiles = []
    for n in show:
        # keypoints whose image coords track the cube best (|corr| over the 2x3 coord pairs)
        x = feats["source"][n][tr].flatten(0, 1).flatten(1).double()
        y = cube["source"][tr].flatten(0, 1).double()
        x, y = (x - x.mean(0)) / (x.std(0) + 1e-9), (y - y.mean(0)) / y.std(0)
        top = (x.T @ y / len(x)).abs().view(-1, 2, 3).amax(dim=(1, 2)).topk(12).indices
        for dom in cols:
            img = frames[dom][0].permute(2, 0, 1).clone()
            img = F.interpolate(img[None].float(), scale_factor=3, mode="nearest")[0]
            k = feats[dom][n][0, SHOT // args.every - 1, top]
            for c, (u, v) in enumerate(((k + 1) / 2 * img.shape[-1]).round().long().tolist()):
                u, v = min(max(u, 3), img.shape[-1] - 4), min(max(v, 3), img.shape[-2] - 4)
                img[:, v - 3:v + 4, u - 3:u + 4] = palette[c].float().view(3, 1, 1).to(dev)
            tiles.append(img / 255)
    os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
    torchvision.utils.save_image(torchvision.utils.make_grid(tiles, nrow=len(cols), padding=4, pad_value=1), args.fig)
    print("saved", args.fig, "rows:", show, "cols:", cols)

    # ---- pass 2: closed loop failure breakdown
    for dom in domains:
        for n, net in students.items():
            dr.r = domain(dom)
            torch.manual_seed(args.seed)
            base.seed(args.seed)
            obs, _ = base.reset()
            reached = torch.zeros(E, dtype=torch.bool, device=dev)
            lifted, dropped, finished = torch.zeros_like(reached), torch.zeros_like(reached), torch.zeros_like(reached)
            with torch.no_grad():
                for _ in range(base.max_episode_length):
                    rgb = postfx_rgb(obs["student_rgb"], base.postfx)
                    live = ~finished
                    reached |= goal_reached(base) & live
                    lifted |= lifted_in_hand(base, 0.04).bool() & live
                    obs, _, term, trunc, _ = base.step(net(rgb, obs["student_proprio"]))
                    dropped |= term & live
                    finished |= term | trunc
                    if bool(finished.all()):
                        break
            ok = reached
            miss = ~ok & lifted & ~dropped
            drop = ~ok & dropped
            nolift = ~ok & ~lifted & ~dropped
            rows[n, dom] += [round(float(v.float().mean()), 3) for v in (ok, miss, nolift, drop)]
            print(f"{n:>10} {dom:>16}  " + "  ".join(f"{h}={v}" for h, v in zip(
                ("drift_px", "probe_cm", "act_err", "success", "missed_goal", "no_lift", "dropped"), rows[n, dom])))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "domain", "kp_drift_px", "probe_cm", "act_rmse_reach", "success", "missed_goal", "no_lift", "dropped"])
        for (n, dom), r in rows.items():
            w.writerow([n, dom, *r])
    print("saved", args.out)
    env.close()
