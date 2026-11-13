# Visual Domain Randomization for Vision-Based Manipulation

Ablation study of visual domain randomization (lighting, material, camera, post-processing, scene) for an RGB-based Franka Panda lift policy in Isaac Lab, measured as sim-to-sim transfer.

Work in progress. Done so far: state-based PPO teacher, RGB student distilled with DAgger, no randomization yet.

## Setup

- Isaac Lab v3.0.0 + Isaac Sim 6.2, Python 3.12, PyTorch 2.11 (cu130), RSL-RL 5.5.1
- Tested on Windows 11, RTX 5070 Ti 16 GB, driver 610.88

```
git clone --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
UV_PROJECT_ENVIRONMENT=<this repo>/.venv312 uv sync --frozen --extra isaacsim --extra rsl-rl
```

## Pipeline

1. **Teacher.** PPO on privileged state (joint state, cube pose, goal). `scripts/train_teacher.py`
2. **Student.** RGB 128×128 + proprioception (no cube pose). ResNet-18 cut after conv4_x, spatial softmax, MLP head. Trained by DAgger: teacher-execution probability annealed 1 → 0 over the first 100 iterations, teacher actions as labels, MSE loss. `scripts/distill.py`

```
python scripts/train_teacher.py --iters 1500
python scripts/distill.py --teacher runs/teacher/<run>/model_1499.pt --num_envs 512 --run baseline
```

## Changes to the stock task

The task is Isaac Lab's `IsaacContrib-Lift-Cube-Franka`, which was not retuned for the Franka asset introduced in 3.0. Out of the box, PPO learned to knock the cube above the 4 cm lift threshold and let it fall off the table (~90% of episodes ended in `object_dropping`). Two changes, in `envs/franka_lift_vision.py`:

- Lift and goal-tracking rewards (and the success metric) only count while the cube is within 5 cm of the grasp point.
- Arm and hand PD gains restored to the Isaac Lab 2.3 values the task was tuned against.

## Results so far

| Run | Envs | Iterations | Success (source domain) |
|---|---|---|---|
| Teacher (state) | 4096 | 1500 | 100% |
| Student baseline (RGB, no DR) | 512 | 300 | 98.1% over 9,796 student-only episodes |

Student success is measured during training on the training scene. Transfer to unseen visual conditions has not been evaluated yet.

## Notes

- At 1024 camera envs an iteration took ~335 s vs ~4.7 s at 512 on a 16 GB card; experiments use 512.
- The dome light lives at `/World/light`, outside the per-env namespace, so it is shared by all envs and environment-map randomization cannot be per env.
