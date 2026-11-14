# Visual Domain Randomization for Vision-Based Manipulation

Ablation study of visual domain randomization (lighting, material, camera, post-processing, scene) for an RGB-based Franka Panda lift policy in Isaac Lab, measured as sim-to-sim transfer.

Work in progress. Done so far: state-based PPO teacher, RGB students distilled with DAgger under each DR group, evaluation on held-out visual domains (one seed).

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
python scripts/distill.py --teacher runs/teacher/<run>/model_1499.pt --groups lighting,material --run dr_lm
python scripts/eval.py --students lm=runs/dr_lm/seed0/student_300.pt
```

`scripts/run_ablation.ps1` trains the seven configurations above.

## Changes to the stock task

The task is Isaac Lab's `IsaacContrib-Lift-Cube-Franka`, which was not retuned for the Franka asset introduced in 3.0. Out of the box, PPO learned to knock the cube above the 4 cm lift threshold and let it fall off the table (~90% of episodes ended in `object_dropping`). Two changes, in `envs/franka_lift_vision.py`:

- Lift and goal-tracking rewards (and the success metric) only count while the cube is within 5 cm of the grasp point.
- Arm and hand PD gains restored to the Isaac Lab 2.3 values the task was tuned against.

## Visual randomization

The stock table and cube are instanceable USDs, so their materials can't be changed per env. Visual-only prims are layered on top (table cover, cube skin, backdrop, distractors, one lamp per env) and randomized on every reset. `envs/visual_dr.py`

| Group | Factors |
|---|---|
| lighting | lamp intensity, color temperature, position |
| material | cube and table color (HSV), roughness |
| camera | eye / look-at offset, focal length |
| postfx | brightness, contrast, saturation, gamma, noise, blur (applied to the rendered image) |
| scene | backdrop color, 0-3 distractors (spheres, cylinders) |

Held-out test ranges lie outside the training range for every factor: colors use a hue band (cyan-blue) never seen in training, lighting and camera go past the training extremes, and the scene test adds distractor shapes (cone, capsule) not used in training.

| Source | Train (all groups) | Held-out (all groups) |
|---|---|---|
| ![](media/nominal.png) | ![](media/dr_train.png) | ![](media/dr_test.png) |

## Results

Success rate, 200 episodes per cell, same initial states and visuals for every model. `shift_X` changes only group X to held-out values; `target_a` samples all groups from the training ranges, `target_b` from the held-out ranges. One seed so far; the 95% interval is about ±7 points around 50% and ±4 around 90%.

| Trained with | source | shift_lighting | shift_material | shift_camera | shift_postfx | shift_scene | target_a | target_b |
|---|---|---|---|---|---|---|---|---|
| no DR | 97.0 | 49.5 | 0.0 | 9.0 | 1.0 | 34.5 | 1.0 | 0.0 |
| lighting | 93.0 | **92.0** | 0.0 | 5.5 | 15.5 | 59.0 | 3.0 | 0.0 |
| material | 88.5 | 82.0 | **81.5** | 6.0 | 22.0 | 1.5 | 14.5 | 0.5 |
| camera | 97.0 | 22.0 | 0.0 | **58.0** | 1.0 | 30.0 | 1.0 | 0.0 |
| postfx | 88.5 | 40.0 | 0.0 | 4.0 | **42.5** | 43.5 | 3.5 | 0.0 |
| scene | 92.5 | 63.0 | 0.0 | 4.0 | 0.5 | **85.0** | 1.5 | 0.0 |
| all | 90.5 | 89.5 | 52.0 | 29.0 | 69.5 | 83.5 | 78.0 | 10.0 |

Early observations (single seed):

- Without DR the student does not survive any held-out shift except partly lighting and scene. A cube color outside its training hue band is fatal for every model not trained on material DR.
- Each single group mostly fixes its own shift and little else. Material DR also helps under lighting and postfx shifts, which change apparent color too.
- Randomizing everything costs ~6 points on the source domain and is the only model that transfers to `target_a`, but it is weaker than the matching single-group model on the material and camera shifts (52 vs 81.5, 29 vs 58), stronger on postfx (69.5 vs 42.5), and drops to 10% when every shift is held out at once.
- Camera and postfx are the hardest to cover from training ranges alone.

Teacher (state, 4096 envs, 1500 iterations): 100% on the training scene.

## Notes

- At 1024 camera envs an iteration took ~335 s vs ~4.7 s at 512 on a 16 GB card; experiments use 512.
- The dome light lives at `/World/light`, outside the per-env namespace, so it is shared by all envs; lighting DR uses a per-env sphere light instead, with the dome kept dim.
- RTX adds a uniform ambient term by default (`/rtx/sceneDb/ambientLightIntensity = 1`), which washes out light randomization; it is set to 0.
- Under the largest held-out camera offsets the top of the arm can leave the frame; the cube on the table stays in view.
