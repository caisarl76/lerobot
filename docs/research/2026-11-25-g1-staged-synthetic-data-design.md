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
  `left_eef_quat` / `right_eef_quat`: that link's world quaternion, (x, y, z, w), no origin term.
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
All three runs predate the correction fixes of the Tasks 5-8 review (wait 96 ticks before measuring, keep a correction
only if it solves): they are rescored with the current gate. The last row is the c3 setting rerun on the fixed code; the result is the same (by reach x 0.30/0.35/0.40/0.45/0.50 m: right 30/28/31/19/15, left 30/27/27/24/14 of 35). Of the misses, half (right 26/52, left 17/53) had a corrected solve fail, and most others end 3-4.5 cm off.

| Run                                        | Right   | Left    | Palm p50 / p95 (R) |
| ------------------------------------------ | ------- | ------- | ------------------ |
| Open loop                                  | 13/175  | 20/175  | 4.8 / 7.1 cm       |
| 2 corrections, gain 1.0                    | 98/175  | 86/175  | 2.7 / 7.8 cm       |
| 3 corrections, gain 0.7                    | 123/175 | 121/175 | 2.0 / 6.9 cm       |
| Same, rerun on the fixed code (2026-12-02) | 123/175 | 122/175 | 2.0 / 7.0 cm       |

- In the open-loop run, about half the error is base sway and half is arm tracking. In the current pelvis frame the palm
  error is 2.4 cm p50, and the sim elbow is 0.2 rad more bent than the IK solution.
- Near the reach limit (x 0.45–0.50 m), many corrected targets cannot be solved.
- With 3 corrections the error still falls on each correction (left p50 4.7 → 3.5 → 2.6 → 2.1 cm). For x ≤ 0.40 m, 89/105
  (right) and 84/105 (left) are tracked; most misses are 3.0–4.5 cm. The gate is recorded as failed, and Task 8 decides
  whether the tracking is good enough for grasps.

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
- For WS3: correct the height after the lift (closed loop) and wait for `physical_success`; do not use the time from
  the command alone. 46 ticks is the time until a sent target reaches the centre frame (the body token is decoded 1
  tick later); it is not the time the lift physically completes.
- For WS3, hand order: a recorded `label78` goes into `env.step()` as is (the `replay` path above, no reordering).
  `--dex3_right_order swap` applies only where `Sim.step()` maps the comm-slot order; do not add it to a direct replay.
- For WS3, streams: keep grasp → lift → carry in one stream and call `finish()` only at the episode end. Resetting the
  env between subtasks would drop the held bottle.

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
