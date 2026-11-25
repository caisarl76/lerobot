# G1 + Dex3 MoMaGen data generation with HALO-style approach motions — Master Plan

> **For agentic workers:** this is the master plan (workstreams, interfaces, gates). Each workstream gets its own
> task-level plan (`docs/superpowers/plans/2026-11-2x-g1-<workstream>.md`) before implementation; use
> superpowers:subagent-driven-development or superpowers:executing-plans on those. Checkboxes track workstreams here.

**Goal:** Generate simulated G1 + Dex3 training episodes (ego-view RGB, whole-body joint state, executed SONIC tokens,
Dex3 targets) for "approach a table, stop at a feasible pose, then manipulate", by porting MoMaGen to the G1 and adding
HALO-style approach-motion generation (Kimodo / ARDY) executed through SONIC.

**Architecture:** MoMaGen's robot-independent core (task spec, source-demo parsing, subtask selection, object-frame
transforms, base-pose sampling with hard constraints) drives a G1 + Dex3 robot layer in Isaac Lab-Arena (`g1_sonic`,
SONIC v1.1 in the loop). Per task phase: Stage 1 samples a stance, generates the approach (Kimodo/ARDY kinematic motion
or SONIC planner commands), executes it through SONIC in physics and re-checks feasibility at the reached pose; Stage 2
plans the arm to the transformed pre-grasp, replays the source demo's hand trajectory in the object frame through
IK -> SONIC encoder, replays Dex3 joints, checks the hold, retracts. Successes are written as LeRobot episodes.

**Tech Stack:** Isaac Lab-Arena 0.3.1 (Isaac Sim 6.1, Isaac Lab 3.0), SONIC v1.1 ONNX (encoder, decoder, planner),
MoMaGen core (`momagen/`, MIT + NVIDIA non-commercial licence), cuRobo or Pink IK, Kimodo-G1 / ARDY-G1 (NVIDIA Open Model
licence; Llama-3-8B text encoder, gated), HALO datagen pieces (Apple sample-code licence), LeRobot datasets.

**Spec:** [docs/research/2026-11-25-g1-staged-synthetic-data-design.md](../../research/2026-11-25-g1-staged-synthetic-data-design.md)
(staged design, user decisions, survey). Prior work: [Arena testbed steps 1-3](../../research/2026-10-30-synthetic-manipulation-data-sota.md).

## Global Constraints

- Robot: Unitree `g1_29dof_with_hand_rev_1_0.urdf` (29 body + 14 Dex3 joints), the model the real robot and `g1_sonic`
  use; controller SONIC v1.1 (decoder `34bae857…`, encoder `fb97de22…`), decoder at 50 Hz with `token_delay_ticks=1`.
- Action label = the token actually fed to the decoder + the 14 Dex3 targets (`sonic78`), 50 Hz; Dex3 bypasses SONIC.
- No manipulation while walking: approach (Stage 1) and manipulation (Stage 2) are separate phases; legs hold the
  SONIC standing pose during Stage 2.
- Scenes are fully rendered (no still-photo composite); no 3D room reconstruction until the team decides.
- Non-commercial use (user, 2026-11-16): MoMaGen's NVIDIA licence and GRAIL/HALO terms are acceptable; Hunyuan3D-2.1 is
  not usable in South Korea.
- Isaac rendering needs RTX GPUs (workstation RTX 3060 x2 now, RTX 5080 in December); H100s only for model inference
  (Kimodo text encoder) and training. On shared H100 hosts run everything in containers.
- Public repo: no personal paths, hosts or credentials in committed files.

## Corrections and additions to the stated context

1. **Robot in MoMaGen:** the code uses Galaxea **R1** (`omnigibson.robots.r1.R1`) and **Tiago**, not R1 Pro. Robot
   specifics sit in `momagen/utils/robot_config.py`, robot branches in `datagen/data_generator.py` and
   `datagen/waypoint.py`, the task interface in `env_interfaces/omnigibson.py`, and — the larger part — inside the
   BEHAVIOR-1K submodule (branch `proj/momagen`): the OmniGibson robot class, its controllers
   (`HolonomicBaseJointController`, arm `JointController`, `MultiFingerGripperController`), the cuRobo robot config and
   the action primitives (`env.primitive`: reachability + visibility check, cuRobo motion generation for base and arm).
2. **Swapping the robot is not a URDF swap.** MoMaGen moves a holonomic base with velocity joints and position-controlled
   arms. The G1 walks under SONIC, and its arms are tracked by SONIC, not position-controlled: palm error ~2-3 cm p95
   (audit) and SONIC chooses its own elbow swivel. Grasp replay needs either closed-loop correction or tolerance in the
   success filter. Decision D1 below picks the platform.
3. **"Run the G1 from its URDF in sim" is partly done** in Arena: `g1_sonic` loads that URDF, runs the SONIC decoder
   in-process and matches the C++ deploy (palm p95 0.29-0.63 cm). Missing for this plan: the **encoder in the loop**
   (joint targets -> token, with the moving-heading anchor term), Dex3 grasp detection, end-effector frames, IK.
4. **Source demos are required and missing.** MoMaGen needs >= 1 annotated source demo per task, recorded _with this
   robot in this simulator_ (JoyLo in the paper). For the G1 we can turn real teleop episodes into sim source demos
   (replay through SONIC with the object placed where the real grasp happened; the 8/8 grid-replay agreement shows this
   works) or teleoperate the G1 in sim (SONIC VR mode).
5. **Kimodo/ARDY output is kinematic.** HALO renders it without physics and trains its own tracker. We must execute it
   through SONIC (encoder g1 mode) in physics to get real tokens and a real arrival pose; arrival is checked on the
   simulated robot, not on the generated motion. ARDY (autoregressive, real time) can re-plan from the actual pose;
   Kimodo generates whole clips (HALO: best-of-16, 77.3 % gate pass).
6. **Frame rates:** Kimodo 30 fps, ARDY-G1 25 fps, planner 30 Hz -> resampled to 50 Hz before the encoder (10 future
   frames x 5 ticks = 1 s look-ahead).
7. **Scene layer:** MoMaGen uses BEHAVIOR scenes and BDDL task instances; HALO uses Infinigen rooms + an occupancy
   analysis for placement. In Arena we need tables/rooms, objects, an occupancy map for path planning, and object
   poses for the transforms.

## Decision D1 (needed before task-level plans): platform

|            | A. Port MoMaGen's core to Arena (recommended)                                                                                    | B. Add the G1 to OmniGibson                                                                                        |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Controller | SONIC in the loop, validated against the C++ deploy                                                                              | No SONIC; G1 base would be a virtual holonomic joint, arms position-controlled: data the real robot cannot execute |
| Work       | Re-implement the env interface + primitives (reach/visibility check, MP, replay) on Arena; reuse ~1,500 lines of robot-free core | New OmniGibson robot class, controllers, cuRobo config; still need SONIC execution afterwards                      |
| Simulator  | Isaac Sim 6.1 (our testbed, handover scene, cameras calibrated)                                                                  | Isaac Sim 4.5 (OmniGibson); second stack                                                                           |
| Scenes     | Arena + Infinigen/HALO tables and rooms                                                                                          | BEHAVIOR scenes and BDDL tasks for free                                                                            |

## Interfaces between workstreams (Python, `examples/g1_dex3_training/arena_sonic/`)

- `G1Robot` (WS1): `eef_pose(side) -> (pos[3], quat_wxyz[4])` (palm frame), `joint_state() -> q[43]`,
  `holding(side, obj) -> bool`, `reset_standing(root_xy_yaw)`.
- `JointTargetExecutor` (WS1): `play(q29[T,29] @50Hz, hands14[T,14], anchor_heading) -> Rollout`; logs executed tokens.
- `G1IK` (WS1): `solve(targets: {side: pose}, q_init, fixed="legs") -> q29 | None`, `collision_free(q, scene) -> bool`.
- `SourceDemo` (WS2): hdf5 + annotation json in MoMaGen's format (phases, subtasks, `object_ref`, `attached_obj`,
  `MP_end_step`, `subtask_term_step`) with G1 eef poses, object poses, Dex3 joints, joint state.
- `StanceSampler` (WS4): `sample(scene, target_obj, eef_targets) -> [Stance(x, y, yaw, squat_height)]` with reach,
  visibility and collision verdicts.
- `ApproachGenerator` (WS5): `generate(start: Stance, goal: Stance, scene) -> KinematicClip(q36[T] @fps)`;
  `ApproachExecutor`: `execute(clip | planner_goal) -> Arrival(error_xy, error_yaw, upright, rollout)`.
- `EpisodeWriter` (WS7): `add_frame(ego_rgb, q43, gravity, token64, hands14, phase)`, `finish(success, meta)`.

## Workstreams

- [ ] **WS0. Platform decision and MoMaGen core extraction.** After D1: vendor MoMaGen's robot-free modules
      (`configs/task_spec.py`, `datagen/selection_strategy.py`, `utils/pose_utils.py`, `datagen/datagen_info.py`,
      source-demo parsing) behind an Arena env interface; strip OmniGibson imports. Gate: MoMaGen's own unit-level checks of
      subtask selection and object-frame transforms pass on a synthetic demo.

- [ ] **WS1. G1 + Dex3 robot layer in Arena.**
  1. Joint-target executor: SONIC encoder (g1 mode: future joint pos/vel 10x5, `motion_anchor_orientation_heading`
     with the delta-heading term) -> decoder. Gate: the clean C++ parity runs (`WBC_I28` ep27/35, joint28 through the
     encoder) reproduced by feeding their joint references through our encoder: tokens and palm path within the step-2
     tolerance (palm p95 <= 1 cm).
  2. End-effector frames (palm point = mean of `*_hand_index_0_link`/`*_hand_middle_0_link`, as the judge) and Dex3
     grasp detection (finger-object contact sensors).
  3. Upper-body IK with legs fixed at the standing pose (Pink from `isaaclab_arena_g1`, or a cuRobo G1 config with
     collision spheres for collision-aware planning). Gate: IK solutions executed through SONIC land the palm within
     3 cm of the target over a grid of table-top targets.

- [ ] **WS2. G1 source demos in sim.** Convert real teleop episodes (bottle pick / handover) into sim demos: replay
      through `g1_sonic` with the object at the position that makes the replay succeed; record eef poses, object poses,
      Dex3 joints, joint state; annotate phases (`MP_end_step` = pre-grasp, `subtask_term_step` = lifted). Gate: the
      stored demo replays to success; annotations load in the WS0 core.

- [ ] **WS3. Stage 2 manipulation generator (MoMaGen manipulation phase on the G1).** Transform the source subtask into
      the new object frame; IK/MP from the current pose to the transformed pre-grasp; replay the contact-rich segment
      (IK per frame -> `JointTargetExecutor`), Dex3 from the source; check `holding`; retract to a tucked pose; judge.
      Closed-loop palm correction if WS1.3 shows SONIC tracking error breaks grasps. Gate: generation success at
      D0 (+-15 cm, +-15 deg, same table) and D1 (anywhere on the table), reported with failure causes (IK, tracking, grasp,
      sim instability), compared with MoMaGen's 63 % at D0.

- [ ] **WS4. Stage 1 stance sampling and feasibility (MoMaGen base sampling for a humanoid).** Ring/band sampling in
      front of the table near the object; hard checks: IK reach of the pre-grasp and grasp poses (WS1.3), head-camera
      visibility (calibrated D435i), body-table collision; squat heights for low tables. Gate: of the stances it accepts,

  > = a set rate lead to WS3 success when the robot is placed there directly (teleport), so the checker predicts
  > manipulation feasibility.

- [ ] **WS5. Approach motion generation and arrival check (parallel track).**
  1. Root path: occupancy map of the scene, A\* corridor + acceleration-limited unicycle path (HALO `unicycle.py`,
     `common/placement.py`), start sampled 1.5-3.0 m away (HALO's sit spec as the template).
  2. Kimodo-G1 staged generation: walk -> turn -> stand keyframe at the stance (SONIC standing pose), best-of-N with
     HALO's `motion_check` gate (task thresholds re-calibrated for "stand at table"); ARDY-G1 as the alternative.
  3. Execution through SONIC (`JointTargetExecutor`, resampled to 50 Hz, anchor heading from the clip's root).
     SONIC planner-mode executor as the second option, same `ApproachExecutor` interface.
  4. Arrival check on the simulated robot: stance error (xy, yaw) within tolerance, upright, then WS4's checks again at
     the reached pose; on failure, re-plan the last metre (ARDY from the actual pose, or planner commands).
     Gate: arrival success rate and stop-error distribution per generator; feasibility-at-arrival rate.

- [ ] **WS6. Scenes and assets.** Parametric tables (Infinigen table/desk factories, BSD-3: size, shape, height
      0.60-0.85 m, material) exported to USD with convex-decomposition collision; object assets on tables; later rooms
      (HALO scene_gen + bake) and SE(2) placement of the whole episode into free space. Gate: N tables load in Arena with
      stable physics; occupancy maps match the rendered geometry.

- [ ] **WS7. Recording, export, visual DR.** Per frame: ego RGB (calibrated head camera), 43-D joint state, projected
      gravity, executed token, Dex3 targets, phase and subtask labels; per episode: stance, scene and source-demo ids.
      LeRobot export with GR00T `unitree_g1_sonic` keys. Visual DR: HALO `cam_fx` sensor effects + Isaac lighting /
      material / camera-extrinsics jitter (VIRAL ranges). Gate: dataset loads in GR00T's loader; videos reviewed.

- [ ] **WS8. Integration and scale.** Full episodes (approach + manipulation), sharding, throughput on RTX 3060 / 5080,
      dataset statistics; then the co-training experiment with real teleop data.

Order: WS0 -> WS1 -> (WS2, WS4, WS6 in parallel) -> WS3; WS5 starts after WS1.1 (it needs the encoder path) and runs
in parallel with WS2-WS4; WS7 after WS3 and WS5 produce rollouts; WS8 last.

## Review Focus

- A table too low or high for a standing reach: the stance sampler must return squat candidates or no stance, never a
  stance that fails only at manipulation time (WS4 gate counts these).
- An approach that arrives with yaw error but small xy error: the arrival check re-runs reach and visibility at the
  reached pose rather than trusting the xy tolerance (WS5.4 test with a 10-15 deg yaw offset).
- Source demos whose grasp is left-handed or bimanual: the subtask/arm roles in the annotation must drive which hand IK
  and Dex3 replay use (WS2/WS3 test with a left-hand demo).
- SONIC elbow swivel differing from IK: success must be judged on the simulated palm and object, never on IK targets
  (WS3 test: a target reachable by IK but not tracked within 3 cm is reported as a tracking failure).
- Kimodo clips whose kinematic end pose is fine but which SONIC executes with foot slip or a fall: physics arrival
  decides, and falls are labelled, not dropped silently (WS5 gate reports them).

## Resources and risks

- GPUs: Arena rendering + physics on the workstation RTX 3060s (RTX 5080 from December); Kimodo/ARDY with the
  Llama-3-8B text encoder (~16 GB) in an H100 container (allowed GPUs, ask first); cuRobo needs a CUDA GPU.
- Risks: SONIC tracking error at grasp scale (WS1.3, WS3); the planner and Kimodo motions may not stop within a few cm
  (WS5.4 re-plan); sim-to-real gap of a rendered scene (WS7 DR, later co-training); MoMaGen's OmniGibson coupling is
  larger than the robot files (WS0 effort).

## Next

1. User decides D1.
2. Write the task-level plan for WS0 + WS1 (first deliverable: encoder-in-the-loop executor with its parity gate).
