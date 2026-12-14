# G1 staged synthetic-data generation: approach a table, then manipulate (design)

Date: 2026-11-25. Status: design agreed with the user; milestone M1 starts next.
Context: [synthetic-data SOTA report and Arena testbed](2026-10-30-synthetic-manipulation-data-sota.md) (steps 1-3:
Arena 0.3.1, `g1_sonic` embodiment, handover scene). Code so far: `examples/g1_dex3_training/arena_sonic/`.

## Goal and decisions

Generate simulated training data for the Unitree G1 + Dex3, whose real controller is SONIC v1.1: ego-view RGB,
whole-body joint state and the SONIC tokens actually executed (plus Dex3 targets), in the LeRobot `sonic78` layout.
Reference: NVlabs GRAIL (arXiv 2606.05160).

User decisions (2026-11-25):

- Generate data from scene + motion generation (MimicGen family, option A), not from rollouts of trained policies;
  focus on the generation method, not on policy validation.
- MoMaGen is the backbone. The SONIC planner mode is only how the robot executes locomotion commands (as on the real
  robot); it is not the data-generation method. Motion models (Kimodo-G1, ARDY-G1) are alternatives for the approach.
- No manipulation while walking. Two stages:
  1. **Stop pose**: choose where to stop, approach it, check that the task is feasible from there.
  2. **Manipulation** at the stop pose (scene generator, IK solver).
- Stage 1 executor first: SONIC planner mode (locomotion commands from a source point to the sampled stop pose).
- Stage 2 hand motion: transform our real teleop demos (MimicGen style).
- Scenes are fully rendered (a still-photo background is wrong once the head moves); 3D reconstruction of the room
  waits for a team decision.

Platform decision (2026-11-26): MoMaGen is used as an algorithm in Arena, not run in OmniGibson (its source demos weld
the object to the hand, OmniGibson has no G1, BEHAVIOR assets cannot leave OmniGibson). Manipulation generation uses
NVIDIA AutoData (DexMimicGen, G1 example) with a SONIC adapter and physical Dex3 grasps; MoMaGen's base-pose sampling
is ported for Stage 1. Details: [master plan](../superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan.md).

Why GRAIL's data does not cover this: in its `pickup_table` set (2,991 motions; 300 measured) the robot starts 0.5-0.9 m
from the table centre and the root moves only 0.21 m (median; > 0.3 m in 25 %) before the first contact; every table is
the same 2.0 x 0.6 m slab, only its height varies (0.30-0.74 m). It also ships no SONIC tokens and no robot ego view.

## Pipeline

### Stage 1: stop pose, approach, feasibility

1. **Scene**: a table (parametric: size, shape, height, material) and a target object on it; a source robot pose
   (x, y, yaw) sampled in free floor space.
2. **Stop-pose candidates** (MoMaGen): (x, y, yaw) on a band in front of the table edge near the object: edge distance,
   lateral offset, yaw toward the object +- a spread; feet outside the table footprint.
3. **Geometric feasibility, before simulating** (fast; MoMaGen's hard constraints for a humanoid):
   - reach: upper-body IK with the SONIC standing posture fixed (pelvis ~0.787 m, torso pitch ~6 deg as measured in
     Arena) reaches the pre-grasp and grasp hand poses with joint-limit margin;
   - visibility: the object projects inside the calibrated head-camera image with a margin and is not occluded;
   - collision: robot body vs table at the stance and along the reach;
   - low tables: candidate planner `squat` heights (0.4-0.8 m) as part of the stance.
4. **Approach in physics through SONIC planner mode**: closed loop on the root error: `movement_direction` = goal -
   root, `facing_direction` toward the object, `walk`/`slowWalk` with reduced speed inside ~0.3 m, `idle` at the goal.
5. **Feasibility at the reached pose**: stop error (position, yaw) within tolerance, then step 3 again with the real
   posture. Pass = a feasible stop.
6. **Record** (50 Hz): ego RGB, 29 body + 14 hand joint states, projected gravity, executed token, planner command
   (mode, movement, facing, speed, height), as `gear_sonic/data/features_sonic_vla.py` does.

### Stage 2: manipulation at the stop pose (no walking)

1. **Scene generator**: tables and objects varied (Infinigen tables, object assets, object pose on the table);
   start states drawn from Stage 1's reached poses.
2. **Hand motion from real teleop demos** (MimicGen): segment source episodes (free-space reach, contact-rich
   grasp/lift); free-space part by IK interpolation to the transformed pre-grasp; contact part replays the source hand
   trajectory transformed by (new object pose) x (source object pose)^-1.
3. **IK -> SONIC**: upper-body IK (arms, waist; legs at the standing pose) -> 29-D joint targets -> SONIC encoder (g1
   mode) -> token -> decoder; Dex3 from the source episode's hand joints, time-aligned.
4. **Filter** with the judge (lift, hold, no knock-over); keep successes only.

## Execution layer: SONIC planner mode in Arena

The `g1_sonic` action term today takes tokens. Planner mode adds, as in `g1_deploy_onnx_ref` (verified in
`gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp` and `docs/source/references/planner_onnx.md`):

- `planner/target_vel/V2/planner_sonic.onnx` (27 modes; inputs `context_mujoco_qpos [1,4,36]`, `target_vel`, `mode`,
  `movement_direction`, `facing_direction`, `height`, plus advanced inputs; output `mujoco_qpos [1,N,36]` at 30 Hz,
  `num_pred_frames` valid), run at 10 Hz;
- context: 4 frames sampled at 30 Hz from the current _planner motion_ (not the robot state), starting 2 control frames
  ahead; initialization: idle from the standing pose;
- replan on mode / facing / height change; in non-static modes also on speed or direction change and on a 1 s timer
  when moving;
- output resampled 30 -> 50 Hz (linear, slerp for quaternions; velocities by finite difference) and cross-faded over 8
  frames into the playing motion;
- encoder g1 mode (`observation_config.yaml`): `encoder_mode_4`, `motion_joint_positions_10frame_step5`,
  `motion_joint_velocities_10frame_step5`, `motion_anchor_orientation_heading_10frame_step5` = 6-D (first two columns)
  of conj(robot heading) x (delta_heading x reference root quaternion), delta_heading aligning the reference's initial
  heading to the robot's (`ComputeApplyDeltaHeading`). Our offline encoder inputs hold that orientation at identity,
  which is only right for standing in place.

## Milestones and gates

| #   | Milestone                                                                                                | Gate                                                                                                                                                                                                                              |
| --- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| M1  | Planner mode in `g1_sonic` (planner ONNX, context, replan, resample, blend, encoder with anchor heading) | Same command script (walk 1.5 m, turn 90 deg, stop) in NVIDIA's MuJoCo sim2sim with the C++ deploy and in Arena: tokens and root path agree (root path within a few cm; token error vs C++ run-to-run spread, as the step-2 gate) |
| M2  | Feasibility checker (IK reach, camera visibility, collision) + stop-pose sampler                         | Labels agree with physics: candidates it accepts are graspable in M4 replays above a set rate                                                                                                                                     |
| M3  | Stage 1 generator: tables (parametric), source/goal sampling, closed-loop approach, re-check, recording  | Stop error distribution; feasible-stop yield; ego videos look right; LeRobot export loads in GR00T                                                                                                                                |
| M4  | Stage 2 generator: demo segmentation, transform, IK, encoder, judge                                      | Generated grasp success rate; replays of the source demo itself succeed                                                                                                                                                           |
| M5  | Visual domain randomization (HDRI light, floor/table materials, camera extrinsics jitter, per frame)     | Image statistics vs real head frames; later co-training with real data                                                                                                                                                            |

## Tools and assets to reuse

- IK: Arena's G1 Pink IK (`isaaclab_arena_g1`, used by `g1_wbc_pink`); Arena's cuRobo reachability gate
  (`isaaclab_arena_curobo/ik_reachability_validator.py`, Franka/DROID only, needs a G1 config) for collision-aware
  checks.
- Encoder/decoder: `sonic_targets.SonicEncoder`, `sonic_roundtrip_audit.Decoder`; `arena_sonic/g1_sonic.py`.
- Tables: Infinigen table/desk factories (BSD-3; dining table width 0.91-1.16 m, length 1.4-2.8 m, height 0.65-0.85 m;
  Isaac Sim 6.1 Infinigen tutorial); MolmoSpaces assets (Apache-2.0 code, per-asset licences, `commercial_safe` filter).
- Source demos: real G1 Dex3 handover/pick episodes (`G1_WBT_GR00T`), earlier GRAIL work (`~/work/GRAIL`, teacher
  labels and ego renders under `<data root>/grail`).
- Export: write LeRobot frames directly in the generator (GR00T `unitree_g1_sonic` keys).

## AutoData coupling (WS0 result, 2026-11-27)

AutoData 415b9fd (its Arena submodule = our Arena clone, c7edf3a9d5) runs in our `isaaclab_arena:latest` image as is:
`AUTODATA_SRC=<checkout> arena_run.sh` mounts it read-only at `/autodata`. `autodata_core`, `autodata_interfaces`,
`autodata_examples`, `isaaclab_mimic`, `pink`, `pinocchio` and `h5py` import; no derived image is needed.

What Stage 2 must provide for `g1_ik_abs.yaml` (env `IsaacContrib-PickPlace-Locomanipulation-G1-Abs`, Isaac Lab
contrib `locomanip_pick_place`):

- Observations `left_eef_pos` / `right_eef_pos`: `{side}_wrist_yaw_link` position, world minus env origin;
  `left_eef_quat` / `right_eef_quat`: that link's world quaternion, (w, x, y, z), no origin term (corrected
  2026-12-04 from the sample file: the observations and `states/*/root_pose` use wxyz; the action poses use xyzw).
- Action, 32-D: `[0:7]` left wrist pose (position, quaternion xyzw), `[7:14]` right, `[14:28]` 14 hand joints in the
  interleaved order of the env's `hand_joint_names` (l_index_0, l_middle_0, l_thumb_0, r_index_0, r_middle_0,
  r_thumb_0, l_index_1, l_middle_1, l_thumb_1, r_index_1, r_middle_1, r_thumb_1, l_thumb_2, r_thumb_2; our
  `stream_encoder.AUTODATA_HAND_ORDER`), `[28:32]` body command (vel x, vel y, yaw rate, hip height), copied from the
  source demo per step. Poses are absolute and tracked by the env's Pink IK.
- Subtask signal `idle_right`: one bool per step in the source demos (`obs/datagen_info/subtask_term_signals`), written
  by annotation, not computed live (demo_0: first true at step 124 of 255). It splits the right arm into
  grasp / place; the left arm is one subtask.
- Success term the generator and the replay call: `task_done_pick_place(task_link_name="right_wrist_yaw_link")`,
  env-origin frame: object x in (0.40, 0.85) m, y in (0.35, 0.60) m, z < 1.10 m, right wrist x < 0.26 m, every
  object velocity component < 0.20 m/s.
- Step rate: physics 200 Hz, decimation 4, so 50 Hz env steps (our SONIC control rate); episode limit 20 s.

Run (workstation GPU 1, `--device cpu --num_envs 2`, 10 requested trials):

| Attempts | Successful at generation | Structure-valid (`validate_dataset.py`) | Successful on replay |
| -------- | ------------------------ | --------------------------------------- | -------------------- |
| 12       | 10                       | 10                                      | 9 (demo 0 failed)    |

- Wall time 652 s, of which 536 s was the first scene build with a cold asset cache (8 s on the next start);
  about 12 s of generation per successful demo. Peak GPU memory 181 MiB (CPU physics, camera dropped, no rendering).
- The example has no layout randomization: the object starts at (-0.35, 0.45, 0.70) m in every demo
  (`start_layout_spread` 0 mm) and the episodes have only three lengths (220, 224, 259 steps). It proves the
  wiring, not diversity; NVIDIA's 74.3 % (500/673, 100 envs) is context, not a pass mark.
- Replay needs `--viz none --external_callback arena_sonic.replay_no_camera.patch`: `replay_demos.py` keeps the
  task's preview camera (the generator drops it) and always builds a keyboard device; headless, both fail (render
  graph error; no app window). The first replay without the patch hung for 3 days during scene build.

## WS1.1 result: joint targets with the SONIC encoder in the loop (2026-12-01)

Code: `arena_sonic/stream_encoder.py` (streaming encoder input, look-ahead 46 ticks, moving-heading anchor),
`g1_sonic.py` (`SonicJointTargetAction`, embodiment `g1_sonic_joint`), `joint_gate.py` (gates), `joint_smoke.py`
(two-env checks). References: episodes 27 and 35 of `handover_bottle_joint28ref_261002` (measured arm + hand joints,
50 Hz, legs and waist at the nominal pose).

| Gate                                                              | ep27                     | ep35                     |
| ----------------------------------------------------------------- | ------------------------ | ------------------------ |
| G1 encoder input = offline input (anchor aside); anchor = formula | max err 0.0              | max err 0.0              |
| G2a decoded token / applied hands vs sent label, per tick         | 0 rows off               | 0 rows off               |
| G2b token replay of the recorded labels vs the joint run          | palm 0.0 cm, shift 0     | palm 0.0 cm, shift 0     |
| G3 identity-anchor re-encode = offline tokens                     | max err 0.0              | max err 0.0              |
| G3 (reported) palm vs the offline token run, shift 46             | p95 1.37 cm, max 1.56 cm | p95 1.30 cm, max 1.53 cm |
| G5 spawn yaw 90 vs 0                                              | palm p95 0.12 cm         | palm p95 0.17 cm         |

G4 (10 deg yaw kick while holding the nominal pose): the anchor's yaw changes by -10.000 deg on the kick tick and the
robot stays up (pelvis within 2.2 cm of 0.787 m); the heading feedback turns it back from 10.8 to about 5 deg.
Two-env checks: per-env queues exact (0 rows off) and an env reset alone carries no pre-reset target.

- The joint path and the offline token conversion differ only through the anchor: in the loop it follows the robot's
  yaw drift (up to 2.3-2.5 deg on these episodes), offline it stays identity. That changes 70-90 % of the tokens and
  moves the palm 1.3 cm p95. The plan's 1.0 cm limit assumed a smaller effect; the gate now checks the exact
  identity-anchor parity and reports the palm gap.
- Standing height depends on the token: the deploy's planner rest token stands at 0.787 m, the nominal pose through
  the encoder at 0.767 m, the episodes' first frames at 0.757-0.764 m. The 11-25 token replay reproduces on the
  rebuilt image (0.7868 vs 0.7870 m, palm p95 0.15 cm), so this is not a regression. Stage 2 IK (WS1.3) must use
  the pelvis pose measured on the joint path, not 0.787 m.

## WS1.2-1.4 results: grasp detection, IK through SONIC, Dex3 contact settings (2026-12-01)

**Grasp detection (WS1.2).** A contact sensor on the bottle reports the force from each Dex3 link. There is one column
per finger link and one per palm (`wrist_yaw_link`, which holds the merged palm), then the case. Each link is given by
its full prim path, because Isaac Sim 6.1 nests the links and a physics glob spans one path segment.

- PhysX contact separations give the penetration depth. A bottle resting on the case reads 0.000 mm. A bottle spawned 5
  mm into the case reads −5.000 mm on the first substep.
- The hold detector: `touching` = a thumb link and an index/middle link each push above 0.5 N for 10 ticks. `grasped` =
  touching, and the bottle's lowest point is 2 cm or more above its start.
- On the 8 grid replays the detector matches the answer key:
  - on the 6 lifted spots, `touching` comes 30–44 ticks before the lift, and `grasped` covers 98–99 % of the ticks up to
    the handover release;
  - on the 2 knocked-over spots, `grasped` is never true;
  - with the bottle 10 cm sideways (miss), `touching` is never true;
  - with a 5 kg bottle, `touching` is true and `grasped` is never true.
- The references open the hand inside the episode, at the handover release. After that, the bottle rests on the open
  palm and carries its full weight there (4.9 N).

**IK through SONIC (WS1.3), gate failed (issue caisarl76/lerobot#62).** Palm-down targets on a grid (x 0.30–0.50 m, |y| ≤ 0.30 m, z pelvis +
0–0.20 m), robot spawned at yaw 30°. The IK converges on 173/175 targets per hand. Tracked (palm ≤ 3 cm and wrist ≤ 10°
in the env frame). The gate is ≥ 90 % of all 175 targets per hand; the first version counted converged targets only.
The first three runs predate the review fix "keep a correction only if it solves"; they are rescored with the current
gate. (The other fix of that review, wait 96 ticks before measuring, is in `ws1_accept.py` only. `ik_gate.py` already
waits 100 ticks before the first measurement and 150 after each correction, longer than SONIC's 46-tick look-ahead;
whether the hand and pelvis have stopped moving by then is not checked.) The last row is the c3 setting rerun on the
fixed code. The totals are nearly the same (left 121 → 122), but 12 targets changed values (right 7, left 5) and one
verdict flipped (left (0.45, 0.10, 0.20), miss → tracked). By reach x 0.30/0.35/0.40/0.45/0.50 m: right
30/28/31/19/15, left 30/27/27/24/14 of 35. Every target falls in one row:

| Final result (fixed-code c3)                 | Right | Left |
| -------------------------------------------- | ----- | ---- |
| Tracked (a correction solve failed in 1 / 3) | 123   | 122  |
| First IK did not converge                    | 2     | 2    |
| A correction solve failed, missed            | 26    | 17   |
| Every solve converged, missed                | 24    | 34   |

In the last row, 54 miss on the palm only, 3 on palm and wrist, 1 on the wrist only; 19 (right) and 31 (left) end at
3–4.5 cm with the wrist in limit. Recovering only one group is not enough for 158/175: all near misses give 142/153,
all failed-correction targets give 149/139.

| Run                                        | Right   | Left    | Palm p50 / p95 (R) |
| ------------------------------------------ | ------- | ------- | ------------------ |
| Open loop                                  | 13/175  | 20/175  | 4.8 / 7.1 cm       |
| 2 corrections, gain 1.0                    | 98/175  | 86/175  | 2.7 / 7.8 cm       |
| 3 corrections, gain 0.7                    | 123/175 | 121/175 | 2.0 / 6.9 cm       |
| Same, rerun on the fixed code (2026-12-02) | 123/175 | 122/175 | 2.0 / 7.0 cm       |
| Same + `--corr_at_pel0` (2026-12-03)       | 156/175 | 162/175 | 1.3 / 4.9 cm       |

- In the open-loop run the command is the first solution. Against that solution placed at the current pelvis (base
  motion taken out), the palm error is 2.35 cm p50 (right) and 2.60 cm (left); in the env frame it is 4.8 cm (right).
  These are medians of vector errors, so subtracting them does not split the error into base motion and joint
  tracking. The sim elbow is 0.2 rad more bent than the IK solution. In the corrected runs `palm_cm_pelvis_now` still
  uses the first solution, not the corrected command, so it is not a tracking error.
- The URDF and the sim model agree: the IK URDF's FK of the measured joints, at the measured pelvis, matches Isaac's
  palm within 0.0005 mm and wrist within 0.03° (ep27 joint replay, 672 ticks; Task 8 run 4, 17,390 ticks).
- The front target (0.50, 0, 0.15), unsolved for both hands, has a solution: offline, with the pelvis level, 18 of 20
  random starts converge in 200 iterations. From the DEFAULT start the solve stops at 70 mm (also with 1000
  iterations). The sim pelvis pose is not level, and whether the DEFAULT start stops at a true local minimum is not
  checked.
- 32 of the 34 targets whose first correction solve failed also failed the next two. Each retry is solved from a new
  measurement, so the inputs differ; the solve residual was not logged before 2026-12-03.
- Near the reach limit (x 0.45–0.50 m), many corrected targets cannot be solved.
- With 3 corrections the error still falls on each correction (left p50 4.7 → 3.5 → 2.6 → 2.1 cm). For x ≤ 0.40 m, 89/105
  (right) and 84/105 (left) are tracked; most misses are 3.0–4.5 cm. The gate is recorded as failed, and Task 8 decides
  whether the tracking is good enough for grasps.

**Near-target misses: correction overshoot (2026-12-03).** The status above stays FAIL; this is a diagnosis on a
selected sample, not a gate result.

- Correction law: each correction adds `gain × (goal − measured palm)` in the env frame to a running offset, then
  re-solves the IK at the _current_ pelvis. The env-frame error already contains the pelvis motion since the first
  solve, and re-solving at the current pelvis takes that motion out a second time, so the command overshoots.
  `ik_gate.py --corr_at_pel0` solves every correction at the solve-time pelvis (`pel0`, measured after the 50-tick
  settle) instead, so the offset becomes a plain integral of the env-frame error.
- Sample: 50 targets with x ≤ 0.40 m, 37 that missed in the fixed-code c3 run plus 13 random tracked ones (seed 0),
  run with `--only` (`eval/ik_gate_trace*/`). Same settings otherwise (3 corrections, gain 0.7, hold 150, 25 envs,
  `--device cpu`, workstation GPU 1).

| Same 50 targets                                 | Tracked |
| ----------------------------------------------- | ------- |
| Fixed-code c3, full 350-target run (2026-12-02) | 13/50   |
| 50-target rerun, current-pelvis correction      | 35/50   |
| 50-target rerun, `--corr_at_pel0`               | 49/50   |

- 35 → 49 is the correction law: the two 50-target runs have the same target order, and the palm error before the
  first correction is identical on all 50 targets. With `--corr_at_pel0` all 15 misses become tracked and 1 tracked
  target misses: right (0.30, 0, 0.15) at 3.08 cm, wrist 4.17°. Palm p50 per measurement: 3.85 → 1.84 → 1.54 → 1.02
  cm (median only; the error falls at all three corrections on 13/50 targets). No correction solve failed.
- 13 → 35 happened without any change to the law: regrouped into new batches, all 50 targets ran in other env slots,
  and the palm error before the first correction already differs on all 50 (median 0.13 cm, max 0.70 cm). Slot,
  batch makeup and settling are not separated. The sample was also chosen from the misses of that run.
- Commanded vs intended shift, per correction (n = 134 per run, corrections with error ≥ 1 cm that changed the
  command): intended = −0.7 × (palm − goal) in the env frame at the correction tick; commanded = FK palm of the new
  command minus FK palm of the old command, both at the same pelvis pose. Median |commanded| / |intended|: 1.85
  (current pelvis), 1.01 (`pel0`). These are command shifts, not measured hand shifts; the measured palm moves 1.14
  (current pelvis) and 1.47 (`pel0`) times the commanded shift (median).
- Ruled out as the main cause on these targets: palm sway at the measurement (range ≤ 0.2 cm over the last 50 ticks,
  typical), URDF vs sim (0.001 cm), IK residual at the palm (median 0.14 cm), and SONIC under-tracking waist yaw
  (correlation with the final error 0.05; locking the IK waist yaw gave 35/50, unchanged).

**Full gate with `--corr_at_pel0` (2026-12-03): FAIL, right 156/175, left 162/175 (gate ≥ 158).** Same setup as the
fixed-code run: h100 GPU 7, same container, `--device cpu`, 25 envs, original grid order and batches, no `--only`,
3 corrections, gain 0.7, hold 150 (`eval/ik_gate_c3_pel0`). The palm error before the first correction is identical to
the fixed-code run on all 346 converged targets, so that run is the matched control.

| Hand  | Reach           | Fixed-code c3 | `pel0` | Miss → tracked | Tracked → miss |
| ----- | --------------- | ------------- | ------ | -------------- | -------------- |
| Right | near (x ≤ 0.40) | 89/105        | 104    | 16             | 1              |
| Right | far (x ≥ 0.45)  | 34/70         | 52     | 20             | 2              |
| Left  | near (x ≤ 0.40) | 84/105        | 104    | 21             | 1              |
| Left  | far (x ≥ 0.45)  | 38/70         | 58     | 21             | 1              |

- By reach x 0.30/0.35/0.40/0.45/0.50 m: right 34/35/35/31/21, left 35/35/34/32/26 of 35.
- Palm p50 per measurement: right 4.80 → 2.03 → 1.41 → 1.29 cm, left 4.73 → 2.47 → 1.53 → 1.16 cm.
- Misses: right 19 = 2 first IK not converged + 12 with a failed correction solve + 5 with every solve converged;
  left 13 = 2 + 8 + 3. The failed correction solves are at the far edge: right x 0.40/0.45/0.50 = 1/2/12, left 1/3/8.
  Near misses left: right (0.30, 0, 0.10) at 4.0 cm, left (0.40, 0.30, 0.15) at 3.1 cm.
- The right hand is 2 targets short. What remains is reach at x = 0.50 m (correction solves failing there), not the
  correction law.

**Dex3 contact settings (WS1.4).** The hold test replays the 6 lifted grid spots. At a lift of 9 cm, it freezes the
command for 100 ticks. Each trial log alone recomputes the lift tick, the closed hand command and the palm-frame slip.
The bottle's contact offset is 2 mm, rest offset 0, solver iterations 16/4; friction is static = dynamic, on the fingers
and the bottle.

| Friction                  | Lift shortfall | Contact every window tick | Max slip (cm) | Max penetration (mm) |
| ------------------------- | -------------- | ------------------------- | ------------- | -------------------- |
| default 0.5 (no material) | 0/6            | 6/6                       | 0.04          | 0.01                 |
| 0.05 (knob check, 1 spot) | 0/1            | 1/1                       | 0.00          | 0.01                 |
| **0.6 (chosen)**          | 1/6            | 5/5                       | 0.04          | 0.01                 |
| 0.8                       | 0/6            | 6/6                       | 0.15          | 0.04                 |
| 1.0                       | 1/6            | 3/5                       | 0.44          | 0.27                 |
| 1.2                       | 0/6            | 5/6                       | 0.29          | 0.02                 |
| 1.5                       | 1/6            | 4/5                       | 0.60          | 0.02                 |

- No trial dropped the bottle.
- 0.6 is the lowest friction where every non-shortfall trial kept contact.
- The closed Dex3 holds this bottle by shape. At 0.05, read back from PhysX on all 4 bottle colliders and the 14 finger
  shapes, it still held with no slip. So the sweep says little about friction itself.
- The shortfalls and contact flicker come from grasp acquisition, which is sensitive to small changes in the run. The
  Task 8 acceptance test on held-out placements decides whether this matters.

## WS1 acceptance (Task 8): IK -> joint path -> Dex3 grasp -> lift and shake (2026-12-02)

`arena_sonic/ws1_accept.py`. Ten seeded bottle spots in the grid region, each at least 1 cm from every grid spot. Each
trial uses the grasp of the nearest lifted grid replay: the right palm point and wrist rotation relative to the bottle,
and the closed hand command at the first `grasped` tick. Every target goes through `g1_sonic_joint`. The right arm uses
G1IK at the current pelvis pose.

Sequence: pre-grasp 8 cm back along the source approach, then 3 closed-loop corrections there, then 1.5 s to the grasp,
then 2 corrections at the grasp pose, then close the hand over 0.5 s, then lift the palm 10 cm over 1 s, then ±2 cm
sideways twice (peak 12.6 cm/s), then a 2 s hold. Commands reach the robot 46 ticks after they are sent, so the lift
deadline (1.5 s) counts from the first lift tick sent + 46. Gate per trial, recomputed from the log: the bottle 10 ± 1
cm above the case within the deadline; then contact on every tick to the end of the hold, palm-frame slip ≤ 1 cm,
penetration ≤ 2 mm. Pass: 9/10.

| Run                                                        | Pass     | Failures                                                                |
| ---------------------------------------------------------- | -------- | ----------------------------------------------------------------------- |
| 1: pre-grasp sideways (along the palm normal)              | 7/10     | 3 × the open thumb hit the bottle at the pre-grasp                      |
| 2: pre-grasp from above (source approach)                  | 2/10     | 7 × lift short, 1 × tracking                                            |
| 3: run 2 + 2 corrections at the grasp pose                 | 7/10     | 3 × lift short (8.0, 8.7, 8.7 cm at the deadline)                       |
| 4: run 3 + review fixes, same placements                   | 7/10     | 2 × lift short, 1 × the hand hit the bottle on its way to the pre-grasp |
| 4: run 3 + review fixes, new placements (seed 1, held out) | **8/10** | 2 × lift short (5.7, 8.2 cm)                                            |
| 5: run 4 + `--corr_at_pel0`, seed 1 (2026-12-03)           | 6/10     | 4 × lift short (7.1, 7.6, 7.7, 8.6 cm)                                  |

**Result: FAIL.** Runs 1-3 used the same 10 placements, and the protocol was changed between them, so their best score
is not a held-out result. The checkpoint review fixes (wait 96 ticks before each correction's measurement, keep a
correction only if it solves, report the hold height) were then run once on new placements: **8/10**. Both failures
missed the height at the deadline. The gate skips contact and slip when the lift is short; over the same window (lift
command to window end) trial 9 kept contact on every tick (slip 0.02 cm), but trial 0 lost contact on 22 % of the ticks
(first at 22 ticks after the lift command) and slipped 1.46 cm. So trial 0 is not only a height miss; which came first
is not known. In run 3 the grasp itself held in all 10 trials: contact on every tick from the lift-command start to the
window end, penetration ≤ 0.04 mm, palm-frame slip ≤ 0.17 cm from the end of the lift ramp (≤ 0.36 cm from the
lift-command start). The run 3 failures are the arm's height under load. The 3 short trials reached 9 cm 5–80 ticks after
the deadline and then sagged by 0.5–1.8 cm. This is the tracking error of #62.

- In the source replays the palm comes down from 8–9 cm above the bottle. A sideways pre-grasp puts the open thumb
  against the bottle.
- The bottle's lowest height during the 2 s hold drops below the lift height in many passing trials (run 4 held out:
  6.5-10.0 cm). The gate checks only that the bottle reaches 9 cm. WS3 transport must check the height while carrying.
- The tracking bias depends on the pose. A correction made 8 cm above the grasp leaves the palm about 1.5 cm high at
  the grasp. A correction at the grasp pose removes it.
- The recorded `label78` of run 3 trial 0, replayed in token mode (`g1_sonic`), gives the same `grasped` result and the
  same bottle height on every tick (difference 0.0 cm over 1647 ticks).
- Two head-camera videos (run 3, trials 0 and 1) were reviewed by eye (2026-12-02): the motion does not jitter.
- All 10 run 4 (seed 1) logs replayed in token mode (`replay --video_trials 1 --enable_cameras`): same `grasped`
  result in 10/10, bottle height difference ≤ 0.16 cm at the window end and ≤ 0.20 cm on any tick. Their head videos
  (`replay_NNN/replay_head.mp4`) were reviewed by eye: the jitter is very minor; trial 4 sways a little. Usable as data.
- Run 5 (2026-12-03, `eval/ws1_accept_v5_pel0_s1`, workstation GPU 1) is run 4 seed 1 with `--corr_at_pel0`: the
  pelvis is read once per trial after the case and bottle are placed, and every solve that uses the shared correction
  (pre-grasp, grasp, lift, shake, hold) uses that pelvis. The option scored below run 4 and was removed from
  `ws1_accept.py` afterwards (2026-12-04, never committed); run 4 stays the reference. Against run 4, per trial:
  - Palm error before closing: median 1.25 → 1.20 cm, max 2.21 → 1.39 cm.
  - Trial 0 passes (5.7 → 10.1 cm at the deadline; contact lost on 22 % → 0 % of the ticks from the lift command to
    the window end, slip 1.46 → 0.04 cm). Trial 9 stays short (8.2 → 8.6 cm).
  - Trials 5, 6, 7 newly fail (9.3 / 10.4 / 9.7 → 7.7 / 7.6 / 7.1 cm). Lowest bottle height in the hold, median 8.8 →
    8.3 cm.
  - Not the command and not the pelvis: the commanded palm rise over the lift ramp (FK, pelvis frame) is 9.9–10.7 cm
    in every run 5 trial, and the pelvis moves ≤ 0.9 cm and ≤ 1.4° from placement to the deadline in both runs. On
    trials 5–7 the palm rises 7.2–7.8 cm under load for a 10 cm command (run 4: 9.7–10.5 cm). The lift height varies
    by 2–3 cm from trial to trial at the same command; a smaller approach error did not make the lift reliable. Only
    10 trials per run, so 8/10 vs 6/10 alone does not rank the two options.
- For WS3: correct the height after the lift (closed loop) and wait for `physical_success`; do not use the time from
  the command alone. 46 ticks is the time until a sent target reaches the centre frame (the body token is decoded 1
  tick later); it is not the time the lift physically completes.
- For WS3, hand order: a recorded `label78` goes into `env.step()` as is (the `replay` path above, no reordering).
  `--dex3_right_order swap` applies only where `Sim.step()` maps the comm-slot order; do not add it to a direct replay.
- For WS3, streams: keep grasp → lift → carry in one stream and call `finish()` only at the episode end. Resetting the
  env between subtasks would drop the held bottle.

## WS2 result: source demos from the teleop episodes, assisted grasp (2026-12-04)

Plan: `docs/superpowers/plans/2026-12-04-g1-ws2-source-demos.md`. **Grasp mode: assisted** (user decision,
2026-12-04), as MoMaGen's `"grasping_mode": "assisted"`. The physical grasp is deferred to caisarl76/lerobot#66.
Code: `arena_sonic/assisted_grasp.py`, `teleop_ref.py`, `ws2_sources.py`, `source_demo.py`,
`autodata_tasks/g1_sonic_bottle_right.yaml`. Data: `eval/ws2_*` on the workstation, demo file
`eval/ws2_record/bottle_right.hdf5`.

**Assisted grasp.** The weld attaches when the hand's `HoldDetector` reports `touching` (a thumb link and an
index/middle link each push above 0.5 N for 10 ticks): two-finger contact, never proximity alone. The hand must also
be closing: its sent index/middle closure is above 0 and at least 50 % of that hand's maximum so far in the trial
(review 3, 2026-12-09; contact with an open hand does not attach). It releases when
the sent index/middle closure falls 3 % below its peak since the attach (the handover release). The weld is
kinematic: after every control step the bottle's pose is written as the wrist pose times the wrist-to-bottle
transform at the attach.

- Isaac Sim's SurfaceGripper was not used. On attach it moves the object along its ray by the hit distance (here
  about 2.3 cm, from the palm point to the bottle surface), and its ray can latch onto a finger link.
- Cost: the weld is written once per control step, so the bottle loads the arm only through finger contact in the 4
  physics substeps between writes. A 5 kg bottle attaches but lifts only 3.1 cm: the arm sags under 49 N.
- On the grid replays, all 6 lifted spots attach before the lift and stay attached until the release. The bottle
  does not move in the palm frame (0.0 cm). The 10 cm miss never attaches. Physical mode (the default) is
  bit-identical to the commit before the change.

**Pipeline.** The 43 episodes of `handover_bottle_sonic78_50hz_261002` (teleop, sent `sonic78` at 50 Hz) are
replayed open loop in token mode in `g1_sonic_handover`, after a 250-tick planner-token prefix.

1. `locate`: replay with the bottle parked. The grasping hand is the one whose sent index/middle closure rises most.
   The close tick is at 50 % of that rise. The bottle is estimated as the palm point at the close tick minus a fixed
   palm-to-bottle offset in the pelvis-yaw frame.
   - The offset is the median over the 6 lifted grid spots, using the bottle at placement: by the close tick the
     fingers have already pushed it.
   - The grid replays play the same commands with the bottle moved, so their offsets (spread about 4 cm) span the
     window in which one motion lifts the bottle. The median sits in its middle.
2. `record`: replay with the assisted grasp and the bottle at the estimate. If that fails, try the 8 neighbours at
   ±1.5 cm. A try is `ok` when:
   - the bottle is attached and its lowest point is ≥ 5 cm above the case top before the release;
   - the palm point is ≤ 6 cm from the bottle centre at the attach;
   - the bottle tilt is ≤ 15° at the attach (signed, so an upside-down bottle counts as 180°);
   - the weld releases before the end (`no_release` if not) and never attaches again after the release (`reattach`).
3. The successful replays are written in the layout of AutoData's `dataset_g1_annotated.hdf5`:
   - 32-D actions with xyzw poses, `obs/datagen_info` with `target_eef_pose = eef_pose` (a token replay has no
     commanded wrist pose), and the signal `grasp_right`, true from the lift;
   - our additions: `obs/sonic78` (the label as sent) and `obs/attached`.

| Step     | Episodes | Result                                                                                      |
| -------- | -------- | ------------------------------------------------------------------------------------------- |
| `locate` | 43       | 37 kept; 5 off the case (estimated centre < 1 cm inside its edge), 1 no grasp; walking 0    |
| `record` | 37       | **23 `ok`** (18 on the first spot, 5 on later spots); 14 never `ok` (episode 19: `reattach`) |
| Writer   | 23       | `bottle_right.hdf5`: 23 demos, 264-575 ticks, all right-handed (no left-hand grasp in data) |

- Pelvis drift during an episode: 2.0–5.9 cm, so no episode walks. The kept bottle spots span x 0.297–0.395 m and
  y −0.113 to +0.133 m (reference world). Peak lift 12.1–21.5 cm, tilt at the attach ≤ 10.2°.
- The 13 failures are almost all `far_attach`: the first two-finger contact happens with the palm point 6.0–10.9 cm
  from the bottle centre (`ok` tries: 5.7–6.0 cm). The distances are continuous, so 6 cm is a judgement line taken
  from the physical grid grasps (5.5–5.8 cm). With the weld, 86 of those 115 tries still lifted the bottle ≥ 5 cm.
  A looser line would raise the yield, but with grasps less like the physical ones.
- Hand order: teleop hands are in dataset order, which `handover_trials.term_hands` maps unchanged with
  `--dex3_right_order swap`; `dataset` would swap the right index and middle. The first run used `dataset`
  (corrected after the final review). In this dataset the right index and middle commands are identical (max
  difference 0.0), so the rerun with `swap` gave the same demos.
- The weld re-attaches a hand only after its touching has ended (final-review fix). Every demo's release is the
  operator's open command (closure to 0 in one tick). In episode 19 the hand closes again 2 ticks later, the weld
  re-attaches 12 ticks later, and the real handover release comes about 100 ticks after that. A demo cut at the first
  release ends welded, so `record` now rejects a try with any weld after its release (`reattach`, second final review,
  2026-12-09). In the 2026-12-09 rerun episode 19 fails on all 9 spots (5 `reattach`, 4 `far_attach`). Over the 14
  failed episodes the 126 tries are 107 `far_attach`, 13 `no_attach`, 5 `reattach` and 1 `no_lift`.

**Gate (PASS: ≥ 10 demos pass both).**

Full rerun on 2026-12-09 with the review-3 code (commit 29c03cea7): grid, `record`, writer and both gates. The grid
check gives the same numbers as before (the attach closure rule changes nothing: the teleop closure is at its peak at
every attach). `record` keeps the same 23 episodes.

- Load gate: AutoData's own `DataGenInfoPool.from_hdf5` (the WS0 core, `g1_ik_abs.yaml` embodiment) loads the file,
  and each demo is checked: the right arm has 2 contiguous subtasks (grasp and lift ends at tick 177–404), the left
  arm 1, both from 0 to the demo length, and the loaded demo count equals the file's. **23/23 pass**
  (`bottle_right_load_gate.json`).
- Replay gate: each demo's stored `obs/sonic78` is replayed and must be `ok` with the bottle within 1 cm of its
  stored path on every tick. **18/23 pass.** 21 are `ok`; episodes 9, 21 and 26 drift 1.3–1.5 cm; episodes 28 and
  37 move past the 6 cm attach line and become `far_attach` (37 was `ok` at 0.0 cm in the previous run).
- Verdict: **PASS**, 18 demos pass both gates (≥ 10 needed). `ws2_sources.py verdict` writes the counts.
- Replay initial condition (ruling, 2026-12-09): the replay repeats the `record` procedure. It runs a fresh settle,
  then places the bottle at the stored `bottle_xy_ref` relative to the settled robot. It does not restore the stored
  `initial_state` world state. So the 1 cm line measures how well the same procedure repeats, not an exact replay of
  the stored world state.
- Episode 20's previous replay (1.375 cm) was hit by a stale weld, not by the simulator: episode 19's replay ended
  welded, and `run_trial` released the weld only after placing the bottle, so the parked bottle rode on the wrist
  through episode 20's settle and moved its stance. `Sim.park` now releases the weld; in the rerun episode 20 replays
  within 0.16 cm. No `record` try was hit (no parked bottle came within 10 cm of a palm in any settle).
- Cause of the other drift: state carried across trials in one Isaac process (`env.reset` does not clear it). When
  the trial history matches, a replay first differs from its recording between 28 ticks before and 12 ticks after
  the attach (first contact). A fresh-process replay of demo 6 differs from the second tick (≤ 1.1 cm at the end).
  The stored labels are exact; the spread is the simulator's. Episodes 20–38 changed by up to 2.8 cm between the two
  full runs because the trial history before them changed.

**For WS3.**

- Assisted-mode yield is not a physical grasp rate (#66).
- The source demos are right-handed only, and the carry subtask is robot-relative (object_ref null).
- `target_eef_pose` is the measured wrist pose, so AutoData's transformed targets inherit SONIC's tracking error
  from the source.
- Expect 1–3 cm of run-to-run spread at contact when comparing runs; it can move a grasp across the 6 cm attach line.

## WS3 result: generated grasps at new bottle positions, D0 and D1 (2026-12-11)

**Setup.**

- Sources: the 23 WS2 demos (right hand, assisted grasp).
- AutoData 415b9fd transforms the source grasp into the new bottle frame and selects the source by nearest
  neighbour (k 3). Plan parity with AutoData: 23/23 (`ws3_core.py check_plans`).
- Our executor runs the plan through `g1_sonic_joint`. It stops before the grasp with the hand open, measures the palm,
  and corrects it until it is within 1.5 cm and 10 deg. Then it closes the hand. Lift gate: the bottle must rise 5 cm
  before the carry starts.
- All IK solves use the pelvis frame at the placement tick. Re-solving at the current pelvis fed the sway back into
  commands that act 46 ticks later, and the palm never settled.
- One trial per Isaac process (user, 2026-12-11), so every trial is independent and replays exactly. Seed 0, 50
  trials per mode, workstation GPU 1, 80 min for the 100 trials.
- D0: bottle within ±15 cm and ±15 deg of the source spot. D1: anywhere on the table top (x 0.32–0.75 m forward of the
  robot's reference root).

**Result.** The primary metric is the fixed 6 cm attach line of the WS2 verdict: the palm must be within 6 cm of the
bottle when the weld starts. The unrestricted assisted rate (same verdict without the line) is reported next to it
(user, 2026-12-11 and 2026-12-14). `ws3_summary.json` holds both (`ok`, `ok_no_line`); each `trials.jsonl` row
holds both verdicts (`verdict`, `verdict_no_line`). A rerun appends rows; the summary counts only the last row per
trial.

| mode | ok (6 cm line) | ok without the 6 cm line | MoMaGen D0 |
|---|---|---|---|
| D0 | 27/50 (54 %) | 47/50 (94 %) | 63 % |
| D1 | 16/50 (32 %) | 32/50 (64 %) | – |

The conditions differ from MoMaGen's: another robot, an assisted grasp, another scene, and 50 trials (1 trial = 2
percentage points).

**Causes.**

| mode | ok | grasp (far_attach) | grasp (no_attach) | tracking | ik | lift_shortfall |
|---|---|---|---|---|---|---|
| D0 | 27 | 20 | 2 | 1 | 0 | 0 |
| D1 | 16 | 16 | 0 | 5 | 11 | 2 |

- **far_attach is a line effect, not a missed grasp.** Every far_attach trial lifted and released the bottle; with
  the line removed, all 36 become ok. Attach distance p10/p50/p90: D0 5.71/5.92/6.48 cm (47 trials), D1
  5.71/6.01/6.45 cm (34). The 23 sources attach at 5.68–6.00 cm (median 5.89 cm), so the line sits at
  the sources' maximum. D0's median is 0.03 cm above the sources', and 1–3 cm of run-to-run spread at contact (WS2)
  moves a grasp across the line.
- The far_attach demos are kept (`ws3_d0`, `ws3_d1` npz files) for later data-quality experiments; they are not
  training data under the primary metric.
- **ik (D1, 11):** all at x > 0.65 m. The arm cannot reach there from the fixed stance. This is WS4's job (stance).
- **tracking (D0 1, D1 5):** 4 of the 6 at x 0.54–0.58 m, near the reach edge; the palm stayed 1.5–3.4 cm off after the
  last correction stop.
- **lift_shortfall (D1, 2):** the bottle rose less than 5 cm in the lift gate.

Success by distance (ok / trials, then ok without the line):

| mode | x ≤ 0.40 m | 0.40–0.55 m | 0.55–0.65 m | > 0.65 m |
|---|---|---|---|---|
| D0 | 18/32, 30 | 9/18, 17 | – | – |
| D1 | 5/13, 11 | 7/16, 14 | 4/9, 6 | 0/12, 1 |

**Corrections and holds.**

- Palm error at the first pre-grasp stop, median: D0 1.8 cm, D1 2.9 cm. Measurements per pre-grasp stop: 1–4 (D0
  17/22/7/4 trials, D1 9/17/10/7).
- At the close stop: first error median 1.05 cm (D0) and 1.09 cm (D1); final 0.87 and 0.94 cm.
- Lift-gate corrections were needed in 29 of 47 finished D0 trials and 21 of 32 D1 trials. The gate is marginal: most
  lifts reach 5 cm only after a height correction.
- Hold ticks (stopped while the stream runs) p50/p90: D0 448/562, D1 438/583 (9–12 s at 50 Hz). This is a WS7
  training-data quality issue: a policy trained on these demos learns long pauses before the grasp. The hold frames
  stay in the demos until removing them is validated against SONIC's temporal alignment (the stored tokens and hands
  lag the sent commands by 46 ticks, so a cut moves label rows relative to the observations). No IK misses in D0;
  81 in D1, all in the 11 `ik` trials.
- Largest joint step per tick: median 0.08 rad over the trials, at most 0.22 rad (limit 0.25).
- `case_clear_min_cm` (closest palm to the case top, diagnostic only) p5/p50: D0 2.6/5.9 cm, D1 2.8/6.4 cm. The closest
  approach in any trial was 2.1 cm.

**Replay** (3 ok D0 trials, each in a fresh process, token mode): trials 1, 2 and 4 all
pass. The labels the term received and the weld ticks are identical to the generation run, and the bottle height
differs by 0.0 cm. With one trial per process, a stored demo replays exactly (needed for WS7).

**Caveats.**

- Assisted grasp (#66): the weld holds the bottle once the palm is close and the hand is closed. The yield is not a
  physical grasp rate.
- The rate without the 6 cm line is an upper bound: it accepts welds up to 6.9 cm from the bottle.
- `target_eef_pose` in the sources is the measured wrist, so the transformed targets carry the source's SONIC tracking
  error; the correction stops remove most of it.

**For WS4 and the tolerances.**

- Stance: keep the bottle within x ≈ 0.55 m of the stance root. Beyond 0.65 m nothing succeeds; 0.55–0.65 m is the
  tracking edge.
- Attach line: the open question for the user is whether to keep 6 cm or judge the attach relative to the source's
  own attach distance.
- Lift gate: 5 cm is reached mostly after a correction; the gate works as designed but costs one extra stop.

<details><summary>Every failure (mode, trial, bottle position, source, cause)</summary>

| mode | trial | x m | y m | yaw deg | source | cause | verdict | attach cm |
|---|---|---|---|---|---|---|---|---|
| D0 | 0 | 0.463 | 0.145 | 4.1 | demo_15 | grasp | far_attach | 6.50 |
| D0 | 3 | 0.416 | -0.063 | 11.8 | demo_3 | grasp | far_attach | 6.42 |
| D0 | 5 | 0.326 | -0.068 | -3.5 | demo_18 | grasp | far_attach | 6.16 |
| D0 | 6 | 0.400 | -0.002 | -2.6 | demo_7 | grasp | far_attach | 6.43 |
| D0 | 7 | 0.412 | -0.007 | -13.8 | demo_3 | grasp | far_attach | 6.24 |
| D0 | 9 | 0.398 | 0.150 | 2.0 | demo_0 | grasp | no_attach |  |
| D0 | 12 | 0.429 | 0.042 | -2.3 | demo_1 | grasp | far_attach | 6.90 |
| D0 | 14 | 0.451 | -0.060 | 1.6 | demo_3 | grasp | far_attach | 6.75 |
| D0 | 15 | 0.394 | -0.041 | 3.7 | demo_6 | grasp | far_attach | 6.47 |
| D0 | 16 | 0.388 | 0.130 | 8.4 | demo_0 | grasp | far_attach | 6.22 |
| D0 | 18 | 0.336 | -0.095 | 12.0 | demo_9 | grasp | far_attach | 6.36 |
| D0 | 19 | 0.410 | 0.017 | -10.7 | demo_1 | grasp | far_attach | 6.05 |
| D0 | 21 | 0.308 | -0.046 | -2.8 | demo_18 | grasp | far_attach | 6.22 |
| D0 | 26 | 0.448 | 0.021 | 14.3 | demo_14 | tracking | no_attach |  |
| D0 | 32 | 0.537 | 0.024 | -10.9 | demo_14 | grasp | far_attach | 6.28 |
| D0 | 37 | 0.350 | -0.094 | -1.6 | demo_10 | grasp | far_attach | 6.03 |
| D0 | 39 | 0.400 | 0.051 | 7.5 | demo_12 | grasp | far_attach | 6.35 |
| D0 | 40 | 0.327 | -0.013 | 4.1 | demo_22 | grasp | no_attach |  |
| D0 | 41 | 0.378 | -0.108 | -7.3 | demo_10 | grasp | far_attach | 6.02 |
| D0 | 43 | 0.302 | 0.069 | 3.5 | demo_20 | grasp | far_attach | 6.50 |
| D0 | 44 | 0.320 | -0.032 | 9.2 | demo_22 | grasp | far_attach | 6.04 |
| D0 | 47 | 0.443 | -0.092 | 2.5 | demo_9 | grasp | far_attach | 6.11 |
| D0 | 48 | 0.329 | 0.083 | 12.2 | demo_17 | grasp | far_attach | 6.59 |
| D1 | 0 | 0.423 | -0.161 | 4.1 | demo_11 | grasp | far_attach | 6.05 |
| D1 | 1 | 0.553 | 0.090 | 11.7 | demo_2 | tracking | no_attach |  |
| D1 | 2 | 0.483 | 0.024 | -12.6 | demo_1 | grasp | far_attach | 6.19 |
| D1 | 3 | 0.692 | -0.068 | 11.8 | demo_16 | ik | no_attach |  |
| D1 | 4 | 0.404 | -0.038 | 11.5 | demo_3 | grasp | far_attach | 6.09 |
| D1 | 5 | 0.549 | -0.038 | -3.5 | demo_3 | grasp | far_attach | 6.45 |
| D1 | 6 | 0.397 | 0.067 | -2.6 | demo_2 | grasp | far_attach | 6.15 |
| D1 | 7 | 0.654 | 0.090 | -13.8 | demo_3 | ik | no_attach |  |
| D1 | 8 | 0.653 | -0.124 | 7.8 | demo_11 | ik | no_attach |  |
| D1 | 9 | 0.748 | -0.096 | 2.0 | demo_11 | ik | no_attach |  |
| D1 | 11 | 0.381 | -0.051 | 0.6 | demo_7 | lift_shortfall | no_lift | 5.65 |
| D1 | 13 | 0.351 | -0.034 | 2.3 | demo_19 | tracking | no_attach |  |
| D1 | 14 | 0.373 | 0.106 | 1.6 | demo_0 | grasp | far_attach | 6.08 |
| D1 | 16 | 0.560 | 0.064 | 8.4 | demo_3 | tracking | no_attach |  |
| D1 | 17 | 0.699 | 0.092 | -4.2 | demo_0 | ik | no_attach |  |
| D1 | 18 | 0.391 | -0.028 | 12.0 | demo_3 | grasp | far_attach | 6.05 |
| D1 | 21 | 0.730 | -0.127 | -2.8 | demo_11 | ik | no_attach |  |
| D1 | 25 | 0.456 | 0.118 | -4.9 | demo_8 | grasp | far_attach | 6.13 |
| D1 | 26 | 0.682 | 0.078 | 14.3 | demo_14 | ik | no_attach |  |
| D1 | 27 | 0.543 | -0.108 | 8.2 | demo_16 | grasp | far_attach | 6.44 |
| D1 | 28 | 0.749 | -0.123 | 14.8 | demo_11 | ik | no_attach |  |
| D1 | 29 | 0.519 | -0.114 | -14.9 | demo_11 | grasp | far_attach | 6.04 |
| D1 | 30 | 0.655 | -0.060 | -11.0 | demo_3 | grasp | far_attach | 6.92 |
| D1 | 32 | 0.733 | 0.147 | -10.9 | demo_14 | ik | no_attach |  |
| D1 | 33 | 0.562 | -0.006 | -1.8 | demo_14 | grasp | far_attach | 6.02 |
| D1 | 37 | 0.375 | -0.031 | -1.6 | demo_19 | grasp | far_attach | 6.05 |
| D1 | 38 | 0.315 | 0.002 | -14.4 | demo_18 | grasp | far_attach | 6.87 |
| D1 | 41 | 0.674 | 0.052 | -7.3 | demo_3 | ik | no_attach |  |
| D1 | 42 | 0.332 | 0.116 | 12.8 | demo_21 | grasp | far_attach | 6.27 |
| D1 | 43 | 0.703 | -0.008 | 3.5 | demo_14 | ik | no_attach |  |
| D1 | 44 | 0.612 | -0.022 | 9.2 | demo_11 | grasp | far_attach | 6.77 |
| D1 | 46 | 0.540 | 0.062 | 13.0 | demo_2 | tracking | no_attach |  |
| D1 | 48 | 0.504 | -0.126 | 12.2 | demo_11 | lift_shortfall | far_attach | 6.25 |
| D1 | 49 | 0.580 | 0.132 | -0.9 | demo_12 | tracking | no_attach |  |

</details>

## WS4 result: stance sampling on WS3's 50 D1 placements (2026-12-14)

**Setup.** Plan `docs/superpowers/plans/2026-12-14-g1-ws4-stance-sampling.md` (Tasks 1–4, amendments 3b–3d).

- **Same placements:** WS3's 50 D1 bottle placements (seed 0). The bottle xy and yaw match WS3 for all 50 trials.
- **Stance search:** for each placement, `ws4_stance.py` draws 64 stances in front of the near edge.
  - It keeps the stances whose foot box clears the case. The box front sits at the toe spheres, 0.124 m ahead of the
    pelvis.
  - It ranks them by how close the bottle, as seen from the stance, is to a source demo's bottle.
  - It tries the 8 best: IK reach of the WS3 plan, then camera FOV inclusion of the bottle centre and top at the
    pre-grasp IK pose (occlusion is not checked), then IK reach again at stride 1.
- **Teleport:** the robot settles where it does in WS3. The case and the bottle are placed relative to the stance
  (`Sim.stance`). In Isaac, the bottle pose relative to the robot matched the checker at 0.0 cm / 0.0 deg.
- **No stance:** a placement without a stance is a failure (cause `no_stance`), so all 50 stay in the denominator.
- **Combined effect:** the run uses the source the checker verified. 20 of the 21 accepted placements use a different
  source than WS3, so the comparison measures stance and source selection together.

**Close stances are blocked by the arm motion (amendments 3b–3c).** The first stance space allowed a torso gap of
5–20 cm. Three findings followed:

1. **Spawn hit.** In the settle pose the fingertips are 0.233 m ahead of the pelvis, below the case top. A case
   placed at a gap under about 15 cm appeared on the hands. In smoke trial 49 the first tick ran at 9 rad/s, the
   pelvis was pushed 4 cm, and a foot stepped 10 cm.
2. **Approach hit.** Tucked arms (all arm points 0.10 m ahead of the pelvis at most) fixed the spawn hit. But the
   replayed source approach moves the hand low in front of the body and then up over the table edge. At a close
   stance it scraped the edge: the pelvis moved 12 cm and a foot stepped 8 cm.
3. **Torso lean.** An approach waypoint over the edge fixed the scrape. But from tucked arms the stream IK reaches
   with the waist (pitch at its 29.8 deg limit, yaw 15 deg), so the head camera lost the bottle: coverage fell to
   1/50. An upright-waist IK cost gave 21/50, but 14 of the failures then hit the case.

Close stances need collision-aware arm motion with a posture limit. That work is deferred to a planner, and the code
for these attempts stays in git history (5bc838492).

**Narrow WS4 (user, 2026-12-14).** WS4 keeps WS3's arms and plan. The torso gap is 20–25 cm (WS3: 20 cm), with lateral
and yaw freedom. A stance is also rejected if the settle-pose arm points come within 3 cm of the case.

**Gate** (thresholds fixed before the run):

| measure | threshold | result |
|---|---|---|
| stance coverage | ≥ 40/50 | **failed**: 21/50 narrow (37/50 in the first, 5–20 cm space, before the hits were known) |
| `ik` among accepted stances | ≤ 1 | 0 |
| `ik` + `tracking` among accepted stances | ≤ 3 | 0 |
| `ok_no_line` among accepted stances | ≥ 80 % | 21/21 (100 %) |
| `ok` (6 cm line) over all 50 | next to WS3 16/50 | 10/50 (20 %) |
| `ok_no_line` over all 50 | next to WS3 32/50 | 21/50 (42 %) |

- **Placements without a stance:** 21 fail the camera FOV check (all at x_ref ≥ 0.48 m) and 8 fail reach (all at
  x_ref ≥ 0.65 m). At 20–25 cm the reaching IK leans the torso, and the bottle top leaves the image. The reason
  recorded is the best-ranked candidate's; the search covered 64 candidates and 8 reach tries per placement.
- **Accepted stances:** gap 20.0–23.8 cm (median 20.6), lateral offset −9 to +3 cm (p5/p95), yaw −2 to +16 deg.

**Paired comparison** (same placement in both runs; two-sided exact McNemar):

| metric | both ok | WS4 only | WS3 only | neither | p |
|---|---|---|---|---|---|
| `ok` (6 cm line) | 3 | 7 | 13 | 27 | 0.26 |
| `ok_no_line` | 19 | 2 | 13 | 16 | 0.007 |

- **WS3 `ik` placements recovered:** 0 of 11. All 11 are `no_stance`.
- **WS3 `ok` lost:** 13 of 16. 6 became `no_stance` (FOV), and 7 attached just past the 6 cm line (WS4 attach median
  6.03 cm, against 6.00 cm for WS3 on the same placements).
- **On the 21 accepted placements:** WS3 had 10 `ok`, and WS4 has 10 `ok`, but a different set. Without the line,
  WS3 had 19/21 and WS4 has 21/21.

**Camera view during execution** (bottle centre and top in the image at the end of the pre-grasp hold, from the
measured pelvis and joints):

| run | in view |
|---|---|
| WS3 `ok` | 6/16 |
| WS3 `ok_no_line` | 13/32 (none past x_ref 0.45 m) |
| WS4 `ok` | 9/10 |
| WS4 accepted | 19/21 |

So most of WS3's successes are demos in which the head camera does not see the bottle at the grasp. This matters for
WS7's visual policy data.

**What it means.**

- Narrow WS4 does not raise yield: 10/50 and 21/50, against WS3's 16/50 and 32/50.
- Its value is selection. The checker predicts manipulability exactly: no `ik` or `tracking` failure among accepted
  stances, and 21/21 without the line.
- It keeps the bottle in the camera view, which WS3's fixed stance does not for most far placements.
- The far third of D1 (x_ref ≥ 0.48 m) cannot be grasped in view from a standing stance at ≥ 20 cm. It needs either
  close stances (a planner for the arm motion) or a torso-posture limit in the IK.
- The 6 cm line decides 7 of WS4's 11 failures. The attach distance sits at the line in both runs.

**Next step:** decided with the user. Options: a collision-aware approach planner (cuRobo G1 config) for close stances;
a torso-pitch limit in the stream IK; or use WS4's in-view filter as the WS7 data selection.

<details><summary>Every placement (stance, sources, outcomes)</summary>

| trial | x m | y m | stance (gap cm, yaw deg) or reason | WS3 source | WS3 cause | WS4 source | WS4 cause |
|---|---|---|---|---|---|---|---|
| 0 | 0.423 | -0.161 | 20.6, 15.6 | demo_11 | grasp | demo_3 | grasp |
| 1 | 0.553 | 0.090 | not_in_fov | demo_2 | tracking | – | no_stance |
| 2 | 0.483 | 0.024 | not_in_fov | demo_1 | grasp | – | no_stance |
| 3 | 0.692 | -0.068 | not_in_fov | demo_16 | ik | – | no_stance |
| 4 | 0.404 | -0.038 | 20.1, 13.3 | demo_3 | grasp | demo_7 | ok |
| 5 | 0.549 | -0.038 | not_in_fov | demo_3 | grasp | – | no_stance |
| 6 | 0.397 | 0.067 | 21.4, 0.9 | demo_2 | grasp | demo_7 | grasp |
| 7 | 0.654 | 0.090 | not_in_fov | demo_3 | ik | – | no_stance |
| 8 | 0.653 | -0.124 | no_reach | demo_11 | ik | – | no_stance |
| 9 | 0.748 | -0.096 | no_reach | demo_11 | ik | – | no_stance |
| 10 | 0.393 | 0.030 | 20.0, 12.3 | demo_14 | ok | demo_3 | grasp |
| 11 | 0.381 | -0.051 | 20.4, 16.5 | demo_7 | lift_shortfall | demo_7 | ok |
| 12 | 0.587 | -0.079 | not_in_fov | demo_11 | ok | – | no_stance |
| 13 | 0.351 | -0.034 | 20.6, 14.3 | demo_19 | tracking | demo_4 | ok |
| 14 | 0.373 | 0.106 | 20.6, 4.8 | demo_0 | grasp | demo_6 | ok |
| 15 | 0.432 | 0.082 | 21.3, 1.3 | demo_2 | ok | demo_7 | ok |
| 16 | 0.560 | 0.064 | not_in_fov | demo_3 | tracking | – | no_stance |
| 17 | 0.699 | 0.092 | no_reach | demo_0 | ik | – | no_stance |
| 18 | 0.391 | -0.028 | 20.5, -2.1 | demo_3 | grasp | demo_7 | ok |
| 19 | 0.570 | -0.116 | not_in_fov | demo_5 | ok | – | no_stance |
| 20 | 0.368 | -0.126 | 20.4, 13.7 | demo_10 | ok | demo_19 | grasp |
| 21 | 0.730 | -0.127 | no_reach | demo_11 | ik | – | no_stance |
| 22 | 0.345 | -0.077 | 20.7, 7.7 | demo_22 | ok | demo_19 | grasp |
| 23 | 0.449 | -0.153 | 20.4, 9.2 | demo_10 | ok | demo_3 | grasp |
| 24 | 0.369 | -0.044 | 20.6, 0.8 | demo_6 | ok | demo_7 | ok |
| 25 | 0.456 | 0.118 | 21.1, 4.7 | demo_8 | grasp | demo_3 | ok |
| 26 | 0.682 | 0.078 | no_reach | demo_14 | ik | – | no_stance |
| 27 | 0.543 | -0.108 | not_in_fov | demo_16 | grasp | – | no_stance |
| 28 | 0.749 | -0.123 | no_reach | demo_11 | ik | – | no_stance |
| 29 | 0.519 | -0.114 | not_in_fov | demo_11 | grasp | – | no_stance |
| 30 | 0.655 | -0.060 | not_in_fov | demo_3 | grasp | – | no_stance |
| 31 | 0.448 | 0.048 | 21.5, 6.3 | demo_14 | ok | demo_3 | grasp |
| 32 | 0.733 | 0.147 | no_reach | demo_14 | ik | – | no_stance |
| 33 | 0.562 | -0.006 | not_in_fov | demo_14 | grasp | – | no_stance |
| 34 | 0.467 | -0.068 | 20.2, 4.2 | demo_16 | ok | demo_3 | grasp |
| 35 | 0.562 | 0.030 | not_in_fov | demo_16 | ok | – | no_stance |
| 36 | 0.542 | -0.145 | not_in_fov | demo_9 | ok | – | no_stance |
| 37 | 0.375 | -0.031 | 21.2, 0.7 | demo_19 | grasp | demo_4 | grasp |
| 38 | 0.315 | 0.002 | 20.3, 0.3 | demo_18 | grasp | demo_13 | ok |
| 39 | 0.446 | 0.044 | 20.3, 1.9 | demo_2 | ok | demo_3 | grasp |
| 40 | 0.569 | -0.158 | not_in_fov | demo_5 | ok | – | no_stance |
| 41 | 0.674 | 0.052 | not_in_fov | demo_3 | ik | – | no_stance |
| 42 | 0.332 | 0.116 | 23.8, -8.7 | demo_21 | grasp | demo_1 | grasp |
| 43 | 0.703 | -0.008 | no_reach | demo_14 | ik | – | no_stance |
| 44 | 0.612 | -0.022 | not_in_fov | demo_11 | grasp | – | no_stance |
| 45 | 0.348 | -0.156 | 22.3, 11.4 | demo_5 | ok | demo_16 | ok |
| 46 | 0.540 | 0.062 | not_in_fov | demo_2 | tracking | – | no_stance |
| 47 | 0.496 | 0.147 | not_in_fov | demo_8 | ok | – | no_stance |
| 48 | 0.504 | -0.126 | not_in_fov | demo_11 | lift_shortfall | – | no_stance |
| 49 | 0.580 | 0.132 | not_in_fov | demo_12 | tracking | – | no_stance |

</details>

## Survey (2026-11-25, four parallel searches; claims spot-checked where marked)

Approach / stop-pose generation:

- MoMaGen (ICLR 2026, https://arxiv.org/abs/2510.18316, https://github.com/ChengshuLi/MoMaGen, MIT): one source demo ->
  1-2k demos; base pose sampled in a ring around the target with hard constraints (IK reach, head-camera visibility,
  collision), cuRobo planning, retract before moving, contact segments replayed in the object frame; 63 % generation
  success at D0; OmniGibson, Galaxea R1.
- Isaac Lab locomanipulation SDG (Isaac Lab 2.3): occupancy-map path planner + path follower + locomotion policy, pick
  -> navigate -> place; the structural match for planner-mode execution.
- Kimodo-G1 (NVIDIA, https://github.com/nv-tlabs/kimodo, model `nvidia/Kimodo-G1-RP-v1` checked on the Hub): text +
  root waypoints + full-body keyframes -> G1 kinematic motion; code Apache-2.0, model NVIDIA Open Model licence.
- ARDY (NVIDIA, local clone `~/work/ardy`, Apache-2.0; `nvidia/ARDY-G1-RP-25FPS-*`): autoregressive diffusion, G1 25 fps,
  text + root paths/waypoints + keyframes + end-effector constraints, real time; text encoder needs gated Llama-3-8B.
- VLK (https://arxiv.org/abs/2606.30645, code not released): samples walk-to / pick / place spots from 3DGS scene
  geometry, diffusion motion, tracker, ego rendering; 48k trajectories; closest recipe.
- N2M (https://arxiv.org/abs/2509.18671), MoMa-Kitchen: learn or label stop poses from grasp outcomes (later step).
- DemoHLM (https://github.com/BeingBeyond/DemoHLM, MIT): one teleop demo -> thousands; locomotion stage then
  pre-manipulation on a G1.

Scenes and sim-to-real:

- Infinigen tables (BSD-3), MolmoSpaces (Apache-2.0), NVIDIA SimReady (CC-BY-4.0), TRELLIS.2 (MIT). Hunyuan3D-2.1's
  licence excludes South Korea, the EU and the UK (reported by the survey; GRAIL's asset generator uses it).
- VIRAL (G1, https://arxiv.org/abs/2511.15200): without domain randomization 0.649 of full performance; HDRI dome
  light, floor textures, robot materials, table size, camera extrinsics +-2-5 cm, colour jitter.
- Jin et al. 2026 (https://arxiv.org/html/2603.22876v2, > 10k real trials): real success no randomization 7.2 %,
  table height 26.6 %, all factors 37.8 %; per-frame beats per-episode for camera pose.
- Sim-and-real co-training (https://arxiv.org/abs/2503.24361): +38 %.

SONIC as data infrastructure (GR00T-WholeBodyControl `origin/main`, 2026-11-02):

- Paper arXiv 2511.07820. Encoders g1 / teleop (3-point) / smpl; FSQ 64-D token.
- Data collection logs `action.motion_token` = the token fed to the decoder, plus planner commands
  (`features_sonic_vla.py`, checked); GR00T N1.7 `unitree_g1_sonic` uses token + hand joints, 40-step chunks.
- Planner modes 27 (idle, slowWalk, walk, run, squat 0.4-0.8 m, kneel, crouch, ...; checked in `planner_onnx.md`);
  upper body can be overridden in planner mode (17 DoF) or driven by the teleop encoder (VR_3PT).
- GRAIL's public code has no token logging or student distillation; its HF dataset has no tokens or ego view.
