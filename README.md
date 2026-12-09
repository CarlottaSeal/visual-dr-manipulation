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
python scripts/diagnose.py --students none=runs/dr_none/seed0/student_300.pt all=runs/dr_all/seed0/student_300.pt
python scripts/distill.py --teacher runs/teacher/<run>/model_1499.pt --groups lighting_v2 --init runs/dr_lighting/seed0/student_300.pt --iters 100 --beta_iters 0 --run ft_lighting_v2
python scripts/eval.py --students v2=runs/ft_lighting_v2/seed0/student_100.pt --domains source,morning,evening,evening:lamp_temp,evening-dome
python scripts/eval_nonvisual.py --students all=runs/dr_all/seed0/student_300.pt --dynamics stiffness=2 --act_delay 0,1,2 --img_delay 2
python scripts/eval_cambias.py --students none=runs/dr_none/seed0/student_300.pt camera=runs/dr_camera/seed0/student_300.pt
python scripts/eval_selfcal.py --students none=runs/dr_none/seed0/student_300.pt
python scripts/shoulder_sysid.py --real stiffness=36,viscous=4,armature=0.4,static=0.3,dynamic=0.3
python scripts/train_teacher.py --iters 300 --resume runs/teacher/<run>/model_1499.pt --name ft_ident --shoulder <identified>
python scripts/shoulder_probe.py --teachers ident=runs/ft_ident/<run>/model_1798.pt --plants nominal stiffness=36,viscous=4
python scripts/distill.py --teacher runs/dr_scratch/<run>/model_1499.pt --run stu_drT_drS --shoulder_dr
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

## Diagnosis: perception or control?

`scripts/diagnose.py` (seed 0 students, 200 episodes per domain) separates the two. In a first pass the state teacher drives every env, so all domains replay the same physical states and only the pixels change (198-200 of 200 envs stay within 2 cm of the source rollout; the rest are left out of the drift metric). On those frames it measures, per student:

- **kp drift**: how far the encoder's spatial-softmax keypoints move from their position on the source frame of the same state.
- **probe**: error of a linear probe from keypoints to cube position, fit on source frames. Tests whether the cube location is still decodable.
- **reach action RMSE**: student vs teacher action on the same state, first 60 steps (reach and grasp).

A second pass lets each student act and sorts episodes into success / lifted but missed the goal / never lifted / dropped. Full table: `results/diagnose_seed0.csv`.

| shift | model | kp drift (px) | probe (cm) | reach action RMSE | success | no lift |
|---|---|---|---|---|---|---|
| source | no DR | 0.0 | 1.72 | 0.052 | 94% | 3% |
|  | all | 0.0 | 2.6 | 0.064 | 90% | 4% |
| lighting | no DR | 3.01 | 7.37 | 0.179 | 44% | 47% |
|  | same group | 1.45 | 2.98 | 0.066 | 88% | 7% |
|  | all | 1.15 | 3.12 | 0.073 | 86% | 8% |
| material | no DR | 5.27 | 17.13 | 0.558 | 0% | 100% |
|  | same group | 1.39 | 3.43 | 0.075 | 74% | 10% |
|  | all | 1.44 | 4.22 | 0.097 | 52% | 28% |
| camera | no DR | 3.24 | 12.82 | 0.277 | 8% | 78% |
|  | same group | 2.77 | 9.93 | 0.127 | 52% | 35% |
|  | all | 3.15 | 11.48 | 0.246 | 24% | 67% |
| postfx | no DR | 5.03 | 16.09 | 0.456 | 2% | 98% |
|  | same group | 2.43 | 5.15 | 0.241 | 36% | 50% |
|  | all | 2.24 | 7.19 | 0.113 | 70% | 16% |
| scene | no DR | 3.52 | 8.44 | 0.180 | 30% | 49% |
|  | same group | 1.24 | 2.28 | 0.069 | 88% | 4% |
|  | all | 1.4 | 3.52 | 0.069 | 86% | 9% |
|  | material | 6.07 | 20.07 | 0.488 | 2% | 84% |
| target_a | no DR | 5.26 | 20.45 | 0.516 | 2% | 97% |
|  | all | 2.24 | 5.87 | 0.094 | 74% | 15% |

![](media/keypoints.png)

*The 12 keypoints most correlated with cube position, step 20 of one episode. Top: no DR, bottom: all groups. Columns: source, held-out lighting, material, camera, postfx. Under the material shift two of the no-DR student's keypoints jump onto the table.*

What it shows:

- **Failures are perception failures.** Under the material, postfx and combined shifts the untrained student's probe error goes from 1.7 cm to 16-20 cm, its reach actions are 9-11x further from the teacher's, and 97-100% of its episodes never lift the cube. A student randomized on that group keeps the cube decodable (probe 3-6 cm) and keypoint drift under 2.5 px.
- **Once the cube is lifted, the policy mostly finishes.** Across all 56 model x domain cells, at most 5% of episodes drop the cube and at most 22% lift it but miss the goal; the gap to success is almost entirely "never lifted". Extra data should target seeing and reaching the cube, not grasp or transport.
- **Material DR has a blind spot that scene DR covers.** The material-only student fails the scene shift (2%) with the largest keypoint drift in the table (6.1 px) and a 20 cm probe error. It was trained to ignore the cube's color, and the held-out distractors are saturated objects in a hue it has never seen; it appears to lock onto them. The no-DR student, keyed on red, is fooled less (30%).
- **Camera: the probe does not apply, the action error does.** A probe fit at the nominal viewpoint is wrong for any student once the camera moves (10-13 cm everywhere), so it can't rank them. Reach action error can: 0.13 for camera-only DR vs 0.25 for all groups and 0.28 for no DR. The all-group student acts almost as badly as the unrandomized one on held-out viewpoints, matching its lower success.

Two problems the paired setup exposed along the way:

- The DR event drew from the same RNG as the task, and the number of draws depends on the domain, so "same seed" did not mean the same cube spawn across domains (up to 37 cm apart). Fine for the success table, where each domain is compared across models, but it broke pairing; the diagnosis runs DR on its own RNG state.
- Source-domain reach error first came out ~10x too high. Isaac Lab defaults to `num_rerenders_on_reset = 0`, so the first observation of every episode shows the previous episode's frame. This also holds during training and evaluation (1 of 250 steps per episode); the diagnosis skips that frame.

## Case study: works in the morning, fails in the evening

A repair loop on one deployment condition, run end to end on the lighting-only student. Two scenarios outside every training table (`DEPLOY` in `envs/visual_dr.py`):

- **morning**: daylight-white lamp (5500-6500 K) high over the table.
- **evening**: the room fill (dome light) drops to 15-25%, and the only key light is a dim 2200-2600 K lamp low off to one side.

The dome is a new factor. It is one prim shared by all envs and is resampled on every reset call, so during training (staggered resets) it can change mid-episode; in evaluation all envs reset together and it holds for the whole episode.

**1. Symptom.** The lighting student scores 93% in the morning and 0.5% in the evening, although it scores 78 ± 22% on the held-out lighting shift.

**2. Perception or control.** `diagnose.py` (seed 0): in the evening the cube probe error goes from 1.6 to 12.8 cm, keypoints drift 3.7 px and 90% of episodes never lift the cube. Same signature as the visual shifts above.

**3. Which factor.** `domain()` builds partial domains: `evening:lamp_temp` applies only that factor, `evening-dome` applies all but that one. Lighting student, seed 0:

| applied | success |
|---|---|
| dome only | 92.5% |
| lamp position only | 92.5% |
| lamp intensity only | 92.5% |
| color temperature only | 45% |
| evening without dome | 26.5% |
| full evening | 0.5% |

The color temperature is below the 3500 K training floor and is the main cause. The dim dome is harmless alone but compounds it: the neutral fill no longer dilutes the warm cast. This is also why the held-out lighting shift, which includes warm lamps, did not catch it: there the warm lamp is either very dim (dome dominates) or very bright.

**4. Fix and regenerate.** `lighting_v2` extends the lamp temperature to 2000-8000 K and adds dome 0.1-1.0. The student is fine-tuned from its checkpoint with DAgger under the new ranges (`distill.py --init`, student executes from the first step). `lighting_v3` instead puts half of the temperature and dome draws in the warm-and-dim corner.

Success (%), mean ± std over 3 seeds, 200 episodes per cell:

| model | source | morning | evening | shift_lighting | shift_scene | shift_postfx |
|---|---|---|---|---|---|---|
| lighting | 95.7 ± 4.5 | 93.0 ± 3.1 | 0.5 ± 0.9 | 77.5 ± 21.5 | 55.7 ± 7.6 | 6.8 ± 7.1 |
| + v2, 100 iters | 86.2 ± 5.5 | 83.2 ± 12.8 | 43.7 ± 16.3 | 85.3 ± 13.0 | 68.2 ± 15.9 | 16.3 ± 7.3 |
| + v2, 100 more (uniform) | 94.2 ± 1.5 | 92.8 ± 2.1 | 80.7 ± 10.5 | 93.3 ± 2.5 | 81.3 ± 5.8 | 19.5 ± 5.3 |
| + v2, 100 more (v3, targeted) | 88.2 ± 1.6 | 90.3 ± 1.9 | 79.2 ± 12.3 | 87.5 ± 2.8 | 70.8 ± 16.8 | 16.0 ± 2.6 |
| all groups (reference) | 93.7 ± 1.5 | 93.5 ± 3.5 | 87.3 ± 6.8 | 91.2 ± 1.5 | 90.2 ± 4.8 | 76.2 ± 7.4 |

Both second passes restart from the v2 checkpoint at iteration 100 with a fresh optimizer. Material, camera and target_a are unchanged by the fix (`results/evening_seed{0,1,2}.csv`).

What it shows:

- **The first fix covered the condition but did not learn it.** After v2 the evening sits inside the training ranges, the training-distribution success is ~98%, and evening success is 34-62%. The warm-and-dim corner is under 2% of v2 draws.
- **Targeted sampling did not beat uniform sampling.** Both reach ~80% in the evening; targeting costs ~6 points on source and 10 on the scene shift. On seed 0 alone uniform looked clearly better (87 vs 67.5), on seeds 1-2 targeted looked clearly better; neither held at 3 seeds.
- **Performance on the rare corner is unstable across checkpoints.** Continuing the v2 run without a restart, evening success moves between 12% and 62% from one 50-iteration checkpoint to the next while source stays between 75% and 99% (`results/evening_checkpoints.csv`, `v2_*` rows; the continuous 200-iteration run is `v2_200_continuous` in the seed 1-2 files). A checkpoint picked on source or training success says nothing about the evening. Why the restart from iteration 100 does so much better than continuing is not established here.

The deployment condition has to be in the regression set used to pick checkpoints, not just checked once after training.

## Failures the camera can't see: latency and dynamics

Visual DR closes appearance gaps. `scripts/eval_nonvisual.py` keeps the source visuals and changes what the pixels don't show: command latency (actions reach the robot k policy steps late, 20 ms each), image latency (the student sees the frame from k steps ago, proprioception stays current), cube mass, cube friction, and arm PD gains (set once at startup). The state teacher runs alongside as a reference that never looks at pixels.

Success (%); all = mean of the three all-group seeds, buckets are for the all-group students:

| shift | teacher | no DR | all | missed goal | no lift | dropped |
|---|---|---|---|---|---|---|
| none | 100 | 89.5 | 92.5 | 3.2 | 3.2 | 1.2 |
| action delay 20 ms | 52.5 | 64.0 | 51.0 | 23.8 | 17.8 | 7.3 |
| action delay 40 ms | 7.0 | 16.5 | 10.3 | 19.0 | 55.2 | 15.5 |
| action delay 60 ms | 1.0 | 5.0 | 0.8 | 7.7 | 60.2 | 31.3 |
| image delay 20 ms | - | 85.5 | 83.2 | 7.2 | 5.8 | 3.8 |
| image delay 40 ms | - | 74.0 | 73.3 | 7.8 | 15.7 | 3.2 |
| image delay 80 ms | - | 42.0 | 48.7 | 11.5 | 34.0 | 5.8 |
| image delay 160 ms | - | 19.5 | 24.2 | 10.3 | 59.2 | 6.3 |
| cube mass x2 | 99.5 | 88.0 | 91.5 | 3.0 | 3.3 | 2.2 |
| cube mass x4 | 99.5 | 82.5 | 80.0 | 10.8 | 4.7 | 4.5 |
| cube mass x8 | 75.5 | 51.5 | 41.0 | 42.2 | 6.8 | 10.0 |
| cube friction 0.2 | 100 | 88.5 | 92.3 | 2.5 | 3.5 | 1.7 |
| arm stiffness x0.5 | 49.0 | 5.5 | 8.0 | 62.5 | 21.5 | 8.0 |
| arm stiffness x0.25 | 0 | 0 | 0 | 28.5 | 68.3 | 3.2 |
| arm stiffness x2 | 99.0 | 59.0 | 68.8 | 27.8 | 2.3 | 1.0 |
| arm damping x0.25 | 97.5 | 83.0 | 89.8 | 4.3 | 3.8 | 2.0 |
| arm damping x4 | 82.0 | 61.5 | 60.5 | 12.5 | 20.5 | 6.5 |

The cube mass is 0.216 kg. Friction 0.5 is the default and reproduces the nominal row (`results/nonvisual.csv`).

The teacher sorts these into three kinds:

- **Teacher fails too: control and dynamics.** Command latency, a softer arm, a much heavier cube. 20 ms of command delay halves the teacher, 40 ms breaks it. Visual DR is irrelevant here (all ≈ no DR). The fix belongs in the teacher: train it with latency and gain randomization, then distill.
- **Only the students fail, pixels late: timing.** Image delay doesn't touch the teacher by construction. The students fail the way they do under visual shifts (never lift), and visual DR doesn't help either, since every frame is in distribution, just old.
- **Only the students fail, nothing visual changed: proprioceptive shift.** With a 2x stiffer arm the teacher stays at 99% and the students drop to 59-69%, mostly lifting the cube and missing the goal.

For the last case a teacher-driven pass measures student vs teacher action on the same states (`results/nonvisual_rmse.csv`). The error is 0.04 at nominal and 0.11-0.13 with the stiff arm, so the students are already wrong per step on the states the teacher visits, not only drifting in closed loop. The image is the same kind of image; what changes is the proprioceptive input (joint velocities, tracking error, last action). The likely reason is that the students were distilled only on states the nominal arm visits, while the PPO teacher saw a much wider spread during training; that is not tested further here.

Two things follow. Failure buckets alone don't separate perception from control (command delay, image delay and the visual shifts all end mostly in "no lift"); the privileged-state teacher does. And the student inherits the teacher's dynamics blind spots on top of its own, so dynamics randomization has to go into both stages.

Teacher (state, 4096 envs, 1500 iterations): 100% on the training scene.

## Case study: a miscalibrated camera

Camera DR draws a new offset with a random sign every episode. A badly mounted real camera is the other case: one offset, always the same. `scripts/eval_cambias.py` fixes the camera off its nominal pose for a whole evaluation, in two ways: **shift** moves eye and look-at point together (the mount slid sideways), **aim** moves only the look-at point (the mount turned; 6 cm at the table is about 4°). Per episode it records the failure bucket, where the gripper closes relative to the cube, and the **carry offset**: cube minus goal in the robot frame, averaged over the steps after 3 s where the cube is lifted and in hand. 3 seeds, 200 episodes each:

![](media/cambias.png)

| camera | no DR success | no DR carry offset y | camera DR success | camera DR carry offset y | all groups success |
|---|---|---|---|---|---|
| nominal | 94.5 ± 2.6 | -0.0 ± 0.1 cm | 95.7 ± 0.3 | -0.1 ± 0.1 cm | 93.2 ± 2.4 |
| shift -10 cm | 27.8 ± 18.9 | **-5.1 ± 0.9 cm** | 89.3 ± 6.3 | -0.7 ± 0.3 cm | 55.2 ± 26.2 |
| shift -5 cm | 89.3 ± 2.0 | **-2.8 ± 0.2 cm** | 93.0 ± 4.1 | -0.2 ± 0.2 cm | 88.5 ± 7.4 |
| shift +5 cm | 88.3 ± 5.3 | **+2.9 ± 0.2 cm** | 94.7 ± 3.2 | +0.1 ± 0.2 cm | 91.0 ± 2.0 |
| shift +10 cm | 23.0 ± 6.7 | **+5.2 ± 0.6 cm** | 86.7 ± 5.6 | +0.4 ± 0.7 cm | 75.0 ± 10.8 |
| aim -6 cm | 75.0 ± 5.3 | **-3.5 ± 0.0 cm** | 90.8 ± 5.8 | -0.5 ± 0.2 cm | 88.2 ± 11.5 |
| aim -3 cm | 88.8 ± 4.0 | -1.7 ± 0.2 cm | 94.5 ± 1.3 | -0.2 ± 0.1 cm | 93.5 ± 2.6 |
| aim +3 cm | 88.0 ± 4.3 | +1.8 ± 0.2 cm | 94.8 ± 2.3 | +0.0 ± 0.0 cm | 91.5 ± 0.9 |
| aim +6 cm | 73.8 ± 4.4 | **+3.6 ± 0.3 cm** | 92.5 ± 2.6 | +0.2 ± 0.2 cm | 90.3 ± 4.6 |

(`results/cambias.csv`.) What it shows:

- **Without camera DR the error is a signed offset, not noise.** The cube ends up beside the goal on the side the camera moved, about half the shift, the same for all three seeds (std ≤ 0.9 cm). Under ±10 cm the no-DR students lift the cube and miss the goal in ~60% of episodes; no lift stays at 10-13%.
- **It happens in the carry, not the grasp.** Where the gripper closes moves by under 0.7 cm sideways for every bias. One reading, not tested: reaching the cube is relative (hand and cube are in the same shifted image), while the goal is an absolute position, so a student that reads the image as fixed to the robot places the cube with the camera's offset.
- **Success rate hides it.** At ±5 cm success drops 5-6 points, while every carry is ~2.8 cm off to the same side, inside the 5 cm success radius. Only the signed error shows a calibration problem.
- **Camera DR removes it**, within 0.7 cm even at ±10 cm, which is past the 8 cm per-axis training range. The all-group student has no carry offset either, but under ±10 cm it fails to lift (27% no lift) with the grasp ~2.4 cm short in depth.

**Correcting it without retraining.** While the cube is in the hand, forward kinematics gives its position with no camera involved, so the carry residual can be measured on the robot itself. `scripts/eval_selfcal.py`: run 20 episodes with the nominal camera once (commissioning) and 20 with the deployed camera, take the difference of the mean hand-minus-goal residuals as the bias, and subtract it from the goal the student is given. Calibration episodes use a different seed from the 200 evaluation episodes. No-DR students, 3 seeds (`results/selfcal.csv`):

| camera | success before | after 1 round | carry offset y before | after | carry distance before | after |
|---|---|---|---|---|---|---|
| shift -10 cm | 28.3 ± 17.9 | 76.3 ± 8.6 | -5.0 cm | +0.9 cm | 7.5 cm | 4.8 cm |
| shift -5 cm | 89.0 ± 5.2 | 89.0 ± 4.4 | -2.9 cm | +0.3 cm | 4.0 cm | 2.3 cm |
| shift +5 cm | 89.5 ± 3.5 | 89.7 ± 3.0 | +2.8 cm | -0.4 cm | 4.0 cm | 2.7 cm |
| shift +10 cm | 20.3 ± 3.0 | 74.7 ± 2.8 | +5.6 cm | -2.8 cm | 8.0 cm | 7.0 cm |
| aim -6 cm | 75.5 ± 4.0 | 79.2 ± 3.7 | -3.6 cm | -0.1 cm | 4.7 cm | 3.4 cm |
| aim +6 cm | 75.0 ± 5.6 | 79.0 ± 4.6 | +3.6 cm | -0.8 cm | 5.0 cm | 3.9 cm |

The nominal carry distance is 1.4 cm.

- **One round of 20 episodes does most of it.** Under ±10 cm success goes from 20-28% to ~75%. Under ±5 cm success doesn't move, but the placement error nearly halves, which success can't show.
- **More rounds don't help.** The student doesn't follow a goal shift 1:1 (in a first test a 6 cm goal shift moved the cube ~8 cm), so the script iterates with half-steps. Rounds 2 and 3 move the estimate within its noise and don't raise success; at -10 cm round 3 is worse (62 ± 26%).
- **What it can't fix.** The remaining failures under ±10 cm are grasps, which the goal input doesn't touch. And per-episode spread grows after correction (carry y std 3.2 → 8.6 cm at +10 cm). A likely cause, not tested: training goals span y ±25 cm and z 25-50 cm, and a 5-6 cm correction pushes some goals outside that, where the student was never trained.

A camera DR student needs none of this. For a student without it, a signed residual that is consistent across episodes is the sign of a calibration problem, and proprioception can measure it with no calibration target.

## Case study: identifying the shoulder

The dynamics table above shows the teacher is fragile to a soft arm. This study asks whether identifying the plant beats randomizing over it. The "real robot" is the same sim with hidden shoulder (`panda_joint2`) parameters: realized stiffness 36 instead of 80 (a torque-constant or gearbox error), viscous friction 4, armature 0.4 instead of 0.1, Coulomb friction 0.3. The identifier never reads them. `envs/shoulder.py` writes these per env into PhysX.

Probing one parameter at a time (`scripts/shoulder_probe.py`), the teacher shrugs off friction, viscous friction up to 5 and armature up to 0.5 (≥ 99%). Shoulder stiffness is what matters: 40 → 86%, 24 → 0%, nearly all "missed goal", since the arm sags under gravity.

**Identification** (`scripts/shoulder_sysid.py`).
- The real robot plays one fixed 4 s open-loop target trajectory (shoulder steps, then a chirp, elbow sine), and its shoulder encoder is recorded with 2 mrad noise.
- CEM then searches stiffness, viscous, armature and friction over a box (stiffness 20-160, armature 0.02-2 on log scales).
- Each of 2048 parallel envs is one candidate replaying the same trajectory, so one CEM iteration is one 4 s rollout.
- 12 iterations, 3 restarts:

![](media/sysid.png)

| | stiffness | viscous | armature | friction | fit RMS |
|---|---|---|---|---|---|
| true (hidden) | 36 | 4 | 0.4 | 0.3 | 4.6 mrad |
| identified | 36.01 | 3.98 | 0.398 | 0.317 | 4.6 mrad |
| nominal model | 80 | 0 | 0.1 | 0 | 432 mrad |

All three restarts land within 0.01 of each other on stiffness and armature. Friction is the weakest, still drifting toward 0.3 when CEM stopped. The fit sits at the noise floor, the same as the true parameters. The left panel shows why the nominal model is so far off. With the real stiffness the arm sags ~0.3 rad off every target under gravity. The nominal model tracks the target and rings.

PD damping is left out of the search on purpose. With a zero velocity target, damping and viscous friction apply the same torque, so only their sum is observable. A check with the real damping raised from 4 to 7 confirms it: the identifier returns viscous 6.98 (4 + 3) at the same fit error (`results/sysid_alias.csv`). For control it doesn't matter which knob holds the value.

**Does it pay off?** Teachers evaluated on the real robot and on three other shoulders, 512 episodes per cell (`results/shoulder_eval.csv`).
- The fine-tuned ones start from the same 1500-iteration nominal checkpoint and add PPO iterations at 4096 envs.
- The shoulder DR teachers draw each env's shoulder once from the sysid box.
- One seed each, except the noise-reset DR fine-tune and DR from scratch (2 seeds each).

| teacher | nominal | real (hidden) | stiffness 24 | stiffness 60, armature 1 | stiffness 120, viscous 8 |
|---|---|---|---|---|---|
| original | 100 | 25.6 | 0 | 97.9 | 97.5 |
| +300 it, nominal | 99.8 | 71.5 | 0 | 95.7 | 97.3 |
| +300 it, identified | 94.3 | **100** | 92.4 | 98.2 | 98.4 |
| +300 it, shoulder DR | 53.9 | 67.6 | 71.9 | 58.8 | 61.5 |
| +1500 it, shoulder DR | 52.0 | 50.4 | 55.1 | 59.0 | 46.3 |
| +300 it, shoulder DR, noise reset to 1, seed 0 / 1 | 99.6 / 98.6 | **100 / 100** | 100 / 99.8 | 99.2 / 99.2 | 100 / 100 |
| shoulder DR from scratch, 1500 it, seed 0 / 1 | 99.2 / 97.7 | **100 / 99.6** | 99.8 / 98.8 | 99.6 / 98.2 | 100 / 99.0 |

- **The identified teacher solves the real robot** (25.6 → 100%). It costs 6 points on the nominal arm, and transfers to an even softer shoulder (stiffness 24: 92%). Likely it learned to command past the target to cancel the sag, which also helps a softer arm; the actions weren't inspected.
- **Extra training alone explains part of the gap.** The equal-compute control, more iterations on the nominal arm, also goes from 25.6 to 71.5% on the real robot without ever seeing it. Without that control, the identified teacher's gain would look three times larger than what identification itself adds.
- **Shoulder DR trained from scratch needs no identification.** Both seeds reach 98-100% on every shoulder, the real one included, with no history in the input. It matches the identified teacher on the real robot and beats it elsewhere.
- **The same DR as a plain fine-tune gets stuck, because it stops exploring.** From the converged nominal teacher, 300 DR iterations give 54-72% and 1500 give 46-59%, nearly all "missed goal", so training length is not the problem. The fine-tune inherits the nominal policy's action noise (std 0.2-0.3), while the from-scratch run explores at std ~1-1.9 for its first few hundred iterations. Resetting the noise to 1 before the fine-tune (`train_teacher.py --reset_std 1`) fixes it: 300 iterations reach 98.6-100% on every shoulder, for both seeds, and 1500 iterations change nothing.

On this evidence, identification isn't what gets a working teacher here. A 300-iteration DR fine-tune with the noise reset covers the real robot as well as the identified fine-tune, with no measurement, and does better on the nominal arm (99 vs 94%). That holds because the DR box was chosen to contain the real robot. What identification adds is the check on that choice: it says where the real robot sits, so the box can be confirmed or recentered.

**Carrying it to the RGB student.** The deployed policy is the student, not the teacher. Three student groups, 3 seeds each, no visual DR (the shoulder is the only variable), evaluated on the source visuals (`scripts/eval_nonvisual.py --dynamics shoulder=...`, `results/shoulder_students.csv`). The DR teacher is the from-scratch seed-0 teacher; shoulder DR in the distillation env draws from the same box (`distill.py --shoulder_dr`).

| student | teacher | arm during distillation | nominal | real (hidden) | stiffness 24 |
|---|---|---|---|---|---|
| A | nominal | nominal | 92.5 ± 3.0 | 9.5 ± 0.5 | 0 |
| B | shoulder DR | shoulder DR | 83.7 ± 7.8 | **94.5 ± 5.2** | 91.0 ± 5.3 |
| C | shoulder DR | nominal | 70.0 ± 9.4 | 91.0 ± 8.3 | 81.3 ± 2.3 |

Per-step action error against the teacher on the teacher's own states:

| student | nominal | real | stiffness 24 |
|---|---|---|---|
| A | 0.036 | 0.148 | 0.210 |
| B | 0.079 | 0.040 | 0.043 |
| C | 0.077 | 0.088 | 0.153 |

- **The teacher decides most of it.** The nominal-teacher students fall below their teacher on the real shoulder (9.5% vs 25%), almost all "missed goal". Students of the DR teacher reach 91-95%.
- **DR in the distillation env matters more the further out the shoulder is.** On the real shoulder B and C overlap (94.5 vs 91). At stiffness 24 B leads by 10 points, and its per-step error stays at 0.04 where C's rises to 0.15. This is the ② result again: a student only matches its teacher on the states it was distilled on.
- **Both DR-teacher students lose on the nominal arm.** B drops 9 points vs A and C drops 22, although C was distilled on exactly that arm. Their per-step error there is twice A's (0.08 vs 0.04), while the DR teacher itself scores 98.5% on the nominal arm. So the DR teacher's nominal-arm actions are harder to imitate from pixels than the nominal teacher's. Why is not established.

The real robot here belongs to the same model class the identifier searches. A real arm won't: unmodeled backlash, cable forces and temperature drift would leave a fit floor above the encoder noise. What carries over is the method: one excitation, parallel candidates in sim, a control that matches compute, and a DR baseline that is given the exploration to use its range.

## Notes

- At 1024 camera envs an iteration took ~335 s vs ~4.7 s at 512 on a 16 GB card; experiments use 512.
- The dome light lives at `/World/light`, outside the per-env namespace, so it is shared by all envs; lighting DR uses a per-env sphere light instead, with the dome kept dim.
- RTX adds a uniform ambient term by default (`/rtx/sceneDb/ambientLightIntensity = 1`), which washes out light randomization; it is set to 0.
- Under the largest held-out camera offsets the top of the arm can leave the frame; the cube on the table stays in view.
