# Visual Domain Randomization for Vision-Based Manipulation

Ablation study of visual domain randomization (lighting, material, camera, post-processing, scene) for an RGB-based Franka Panda lift policy in Isaac Lab, measured as sim-to-sim transfer.

State-based PPO teacher, RGB students distilled with DAgger under each DR group, evaluated on held-out visual domains over 3 seeds. Full write-up: [report/report.pdf](report/report.pdf).

![](media/rollout_target_a.gif)

*Student camera, six episodes with all groups randomized within training ranges (`target_a`). Top: student trained without DR. Bottom: trained with all groups. Green border: success.*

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
python scripts/rollout_gif.py --students none=runs/dr_none/seed0/student_300.pt all=runs/dr_all/seed0/student_300.pt --domain target_a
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

Success rate (%), mean ± std over 3 seeds, 200 episodes per cell, same initial states and visuals for every model. `shift_X` changes only group X to held-out values; `target_a` samples all groups from the training ranges, `target_b` from the held-out ranges. Per-cell 95% interval of a single seed is about ±7 points around 50% and ±4 around 90%.

| Trained with | source | shift_lighting | shift_material | shift_camera | shift_postfx | shift_scene | target_a | target_b |
|---|---|---|---|---|---|---|---|---|
| no DR | 95.7 ± 1.3 | 46.8 ± 2.5 | 0.0 ± 0.0 | 9.7 ± 0.8 | 1.5 ± 1.3 | 37.5 ± 2.8 | 0.3 ± 0.6 | 0.0 ± 0.0 |
| lighting | 91.5 ± 4.4 | **81.3 ± 17.2** | 0.0 ± 0.0 | 5.5 ± 1.5 | 8.0 ± 6.9 | 56.5 ± 12.4 | 2.2 ± 0.8 | 0.0 ± 0.0 |
| material | 86.3 ± 2.6 | 84.5 ± 6.6 | **75.7 ± 5.1** | 8.7 ± 2.4 | 16.0 ± 7.9 | 1.0 ± 0.5 | 14.8 ± 2.5 | 0.5 ± 0.0 |
| camera | 95.2 ± 2.4 | 18.3 ± 3.3 | 0.0 ± 0.0 | **44.7 ± 11.9** | 0.3 ± 0.6 | 31.0 ± 4.6 | 0.7 ± 0.6 | 0.0 ± 0.0 |
| postfx | 89.8 ± 4.2 | 57.2 ± 21.3 | 0.0 ± 0.0 | 5.2 ± 1.0 | **50.0 ± 7.8** | 47.5 ± 10.1 | 2.8 ± 0.6 | 0.0 ± 0.0 |
| scene | 92.0 ± 0.5 | 75.8 ± 11.2 | 0.0 ± 0.0 | 6.2 ± 2.9 | 0.7 ± 0.8 | **89.3 ± 4.0** | 2.0 ± 0.5 | 0.0 ± 0.0 |
| all | 93.0 ± 2.2 | 92.0 ± 2.3 | 73.7 ± 19.6 | 32.3 ± 2.9 | 75.0 ± 7.1 | 89.3 ± 5.2 | 83.3 ± 4.6 | 10.7 ± 1.2 |

Per-seed numbers are in `results/seed{0,1,2}.csv`; `scripts/plot_results.py` draws the figures below.

![](media/results_shift_bars.png)

![](media/rollout_shift_material.gif)

*Held-out cube and table hue (`shift_material`). Rows: no DR, material DR only, all groups.*

Observations:

- Without DR the student does not survive any held-out shift except partly lighting and scene. A cube color outside its training hue band is fatal for every model not trained on material or all-group DR.
- Each single group mostly fixes its own shift and little else. Material DR also helps under lighting and postfx shifts, which change apparent color too. Lighting and postfx DR vary a lot across seeds on the lighting shift (±17, ±21).
- Randomizing everything costs ~3 points on the source domain and is the only model that transfers to `target_a`. It matches or beats the matching single-group model on lighting, material, postfx and scene shifts (postfx 75 vs 50), but not on camera (32 vs 45), and its material result is the least stable across seeds (±20). With every shift held out at once it drops to 11%.
- Camera is the hardest group to cover from training ranges alone, for both the single-group and the all-group model.

Teacher (state, 4096 envs, 1500 iterations): 100% on the training scene.

## Notes

- At 1024 camera envs an iteration took ~335 s vs ~4.7 s at 512 on a 16 GB card; experiments use 512.
- The dome light lives at `/World/light`, outside the per-env namespace, so it is shared by all envs; lighting DR uses a per-env sphere light instead, with the dome kept dim.
- RTX adds a uniform ambient term by default (`/rtx/sceneDb/ambientLightIntensity = 1`), which washes out light randomization; it is set to 0.
- Under the largest held-out camera offsets the top of the arm can leave the frame; the cube on the table stays in view.
