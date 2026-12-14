# G1 + Dex3 MoMaGen data generation with HALO-style approach motions — Master Plan

> **For agentic workers:** this is the master plan (workstreams, interfaces, gates). Each workstream gets its own
> task-level plan (`docs/superpowers/plans/2026-11-2x-g1-<workstream>.md`) before implementation; use
> superpowers:subagent-driven-development or superpowers:executing-plans on those. Checkboxes track workstreams here.

**Goal:** Generate simulated G1 + Dex3 training episodes (ego-view RGB, whole-body joint state, executed SONIC tokens,
Dex3 targets) for "approach a table, stop at a feasible pose, then manipulate", by porting MoMaGen to the G1 and adding
HALO-style approach-motion generation (Kimodo / ARDY) executed through SONIC.

**Architecture:** Everything runs in Isaac Lab-Arena (`g1_sonic`, SONIC v1.1 in the loop). The manipulation generator
is NVIDIA AutoData (DexMimicGen, which ships a G1 two-arm pick-and-place example) with a SONIC embodiment adapter
(end-effector poses -> IK -> joint targets -> SONIC encoder -> token). MoMaGen is used as an algorithm, not as a
platform: its base-pose sampling with hard constraints (reach, visibility, collision) is ported as the stance sampler.
Per task phase: Stage 1 samples a stance, generates the approach (Kimodo/ARDY kinematic motion or SONIC planner
commands), executes it through SONIC in physics and re-checks feasibility at the reached pose; Stage 2 lets AutoData
transform the source subtask into the new object frame, executes it through the adapter, replays Dex3 joints, grasps
by physical contact (no weld), checks the hold, retracts. Successes are written as LeRobot episodes.

**Tech Stack:** Isaac Lab-Arena 0.3.1 (Isaac Sim 6.1, Isaac Lab 3.0), AutoData v0.1.0 (MimicGen / DexMimicGen /
SkillGen; https://isaac-sim.github.io/AutoData/main/index.html), SONIC v1.1 ONNX (encoder, decoder, planner), MoMaGen
base-pose sampling (`momagen/`, MIT + NVIDIA non-commercial licence, ported), cuRobo or Pink IK, Kimodo-G1 / ARDY-G1 (NVIDIA Open Model
licence; Llama-3-8B text encoder, gated), HALO datagen pieces (Apple sample-code licence), LeRobot datasets.

**Spec:** [docs/research/2026-11-25-g1-staged-synthetic-data-design.md](../../research/2026-11-25-g1-staged-synthetic-data-design.md)
(staged design, user decisions, survey). Prior work: [Arena testbed steps 1-3](../../research/2026-10-30-synthetic-manipulation-data-sota.md).

## Global Constraints

- Robot: Unitree `g1_29dof_with_hand_rev_1_0.urdf` (29 body + 14 Dex3 joints), the model the real robot and `g1_sonic`
  use; controller SONIC v1.1 (decoder `34bae857…`, encoder `fb97de22…`), decoder at 50 Hz with `token_delay_ticks=1`.
- Action label = the token sent at tick k + the 14 Dex3 targets sent at tick k (`sonic78`, 50 Hz), as in the real
  teleop recordings: the deploy decodes the token at k+1 and applies the hands at once. The token the decoder used
  (k-1) is logged for diagnosis only, never as the label. Dex3 bypasses SONIC.
- No manipulation while walking: approach (Stage 1) and manipulation (Stage 2) are separate phases; legs hold the
  SONIC standing pose during Stage 2.
- Scenes are fully rendered (no still-photo composite); no 3D room reconstruction until the team decides.
- Non-commercial use (user, 2026-11-16): MoMaGen's NVIDIA licence and GRAIL/HALO terms are acceptable; Hunyuan3D-2.1 is
  not usable in South Korea.
- Isaac rendering needs RTX GPUs (workstation RTX 3060 x2 now, RTX 5080 in December); H100s only for model inference
  (Kimodo text encoder) and training. On shared H100 hosts run everything in containers.
- Public repo: no personal paths, hosts or credentials in committed files.
- Grasps: **assisted first** (user, 2026-12-04): WS2 and WS3 weld the object to the palm while the hand holds it, as
  MoMaGen's `"grasping_mode": "assisted"`. The physical grasp (finger-object contact and friction, no weld) is deferred to
  caisarl76/lerobot#66. Until then, assisted-mode yield is not a physical grasp rate. WS2 task plan:
  `2026-12-04-g1-ws2-source-demos.md`.
- AutoData needs an RTX GPU with RT cores and >= 16 GB VRAM: RTX 5080 (16 GB) meets it, the RTX 3060 (12 GB) does not.
  Until December, AutoData runs on the 3060 are best-effort (one env, small scenes); a run that fails for memory waits
  for the 5080.
- BEHAVIOR-1K assets are not used: their EULA allows non-commercial academic research only and use only inside
  OmniGibson (encrypted, no extraction).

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

## Decision D1: platform — decided A (user, 2026-11-26)

Reasons (research of 2026-11-25/26): all five MoMaGen source demos use `"grasping_mode": "assisted"` (object welded to
the hand when two fingers touch), so its generation success does not mean a physical grasp; OmniGibson has no G1, no
humanoid and no dexterous mobile robot; MoMaGen's branch pins Isaac Sim 4.5 / OmniGibson 3.7.1 and breaks on
OmniGibson main; BEHAVIOR assets cannot leave OmniGibson. RoboLab is an evaluation benchmark, not a generator; the
generator on the Isaac side is AutoData. Kept from MoMaGen: the algorithm (stance sampling, retract before moving,
object-frame replay).

|            | A. Port MoMaGen's core to Arena (chosen)                                                                                         | B. Add the G1 to OmniGibson                                                                                        |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Controller | SONIC in the loop, validated against the C++ deploy                                                                              | No SONIC; G1 base would be a virtual holonomic joint, arms position-controlled: data the real robot cannot execute |
| Work       | Re-implement the env interface + primitives (reach/visibility check, MP, replay) on Arena; reuse ~1,500 lines of robot-free core | New OmniGibson robot class, controllers, cuRobo config; still need SONIC execution afterwards                      |
| Simulator  | Isaac Sim 6.1 (our testbed, handover scene, cameras calibrated)                                                                  | Isaac Sim 4.5 (OmniGibson); second stack                                                                           |
| Scenes     | Arena + Infinigen/HALO tables and rooms                                                                                          | BEHAVIOR scenes and BDDL tasks for free                                                                            |

## Interfaces between workstreams (Python, `examples/g1_dex3_training/arena_sonic/`)

- `G1Robot` (WS1): `eef_pose(side) -> (pos[3], quat_wxyz[4])` (palm frame), `joint_state() -> q[43]`,
  `holding(side, obj) -> bool`, `reset_standing(root_xy_yaw)`.
- `JointTargetExecutor` (WS1): `play(q29[T,29] @50Hz, hands14[T,14], anchor_heading) -> Rollout`; logs sent `sonic78` labels and decoded tokens.
- `G1IK` (WS1): `solve(targets: {side: pose}, q_init, fixed="legs") -> q29 | None`, `collision_free(q, scene) -> bool`.
- `SonicEmbodimentAdapter` (WS3): AutoData's action for the G1 (two absolute palm poses + 14 Dex3 joints) ->
  `G1IK.solve` -> `JointTargetExecutor`; reports IK failure and palm tracking error per step.
- `SourceDemo` (WS2): AutoData's annotated dataset format (subtask boundaries, object references) with G1 palm poses,
  object poses, Dex3 joints, joint state; plus the stance at record time (for WS4).
- `StanceSampler` (WS4): `sample(scene, target_obj, eef_targets) -> [Stance(x, y, yaw, squat_height)]` with reach,
  visibility and collision verdicts.
- `ApproachGenerator` (WS5): `generate(start: Stance, goal: Stance, scene) -> KinematicClip(q36[T] @fps)`;
  `ApproachExecutor`: `execute(clip | planner_goal) -> Arrival(error_xy, error_yaw, upright, rollout)`.
- `EpisodeWriter` (WS7): `add_frame(ego_rgb, q43, gravity, token64, hands14, phase)`, `finish(success, meta)`.

## Workstreams

- [ ] **WS0. AutoData in our Arena container.** Install AutoData v0.1.0 against our Arena checkout (release/0.3.1,
      `c7edf3a9d5`, the commit AutoData pins; verify) in the `isaaclab_arena` image. Run its G1 DexMimicGen
      pick-and-place example unchanged (its own robot and actions), then note which parts our robot layer must replace
      (action space, embodiment, success term). Subtask selection and object-frame transforms come from AutoData, so
      MoMaGen's matching modules are not vendored. Gate: the example generates >= 10 successful demos (on the 3060 if
      memory allows, else on the 5080) and they replay.

- [ ] **WS1. G1 + Dex3 robot layer in Arena.**

  1. Joint-target executor: SONIC encoder (g1 mode: future joint pos/vel 10x5, `motion_anchor_orientation_heading`
     with the delta-heading term) -> decoder. Gate: the joint path (encoder in the
     loop) reproduces the offline token path on the same joint references, palm p95 <= 1 cm (the C++ deploy only ran
     tokens, `WBC_I28` replays teleop tokens; the offline token path is what step 2 matched to it), and a 90-deg spawn
     yaw gives the same pelvis-frame palm path (anchor heading). Task plan:
     `2026-11-27-g1-ws0-ws1-autodata-and-robot-layer.md`.
  2. End-effector frames (palm point = mean of `*_hand_index_0_link`/`*_hand_middle_0_link`, as the judge) and Dex3
     grasp detection (finger-object contact sensors).
  3. Upper-body IK with legs fixed at the standing pose (Pink from `isaaclab_arena_g1`, or a cuRobo G1 config with
     collision spheres for collision-aware planning). Gate: IK solutions executed through SONIC land the palm within
     3 cm and the wrist within 10 deg of the target over a grid of table-top targets (robot at a non-zero yaw; counted
     over all targets: IK converged and tracked reported separately).
  4. Dex3 physical grasp quality (no weld). Contact settings for fingers and objects (friction, contact/rest offsets,
     solver iterations, object mass and inertia) and the Dex3 gains (kp 1.5 / kd 0.1 as on the real hand) are set
     once and kept. Tuned on the step-3 grid replays (closed-hand hold 10 cm above the case); gated on held-out
     placements by the WS1 acceptance test: IK -> joint path -> the source grasp -> lift 10 cm, a +-10 cm/s sideways
     move, hold 2 s. Gate: hold in >= 9/10 placements, object slip <= 1 cm during the hold, no interpenetration or
     jitter (finger-object penetration <= 2 mm). Grasps that only hold with unreal friction (> 1.5) do not pass.

- [x] **WS2. G1 source demos in sim.** (2026-12-04; 2026-12-09 full rerun after review 3: PASS, 23 assisted-grasp demos, 23/23 load, 18/23 replay within 1 cm; design doc "WS2 result") Convert real teleop episodes (bottle pick / handover) into sim demos: replay
      through `g1_sonic` with the object at the position that makes the replay succeed; record eef poses, object poses,
      Dex3 joints, joint state; annotate phases (`MP_end_step` = pre-grasp, `subtask_term_step` = lifted). Gate: the
      stored demo replays to success; annotations load in the WS0 core.

- [x] **WS3. Stage 2 manipulation generator (AutoData DexMimicGen on the G1 through SONIC).** (2026-12-11: reported; D0 27/50 ok, 47/50 without the 6 cm attach line; D1 16/50, 32/50; D1 fails past x 0.65 m on IK (stance, WS4); design doc "WS3 result") G1 + Dex3 embodiment
      for AutoData (our `g1_sonic` instead of its G1 example's robot) with `SonicEmbodimentAdapter`; AutoData transforms
      the source subtask into the new object frame and interpolates to the transformed pre-grasp; the adapter runs IK
      per frame -> `JointTargetExecutor`; Dex3 from the source; success only on physical `holding` (WS1.4 settings);
      retract to a tucked pose before the next subtask (MoMaGen); judge. Collision-free arm motion: SkillGen needs a G1
      cuRobo config (two arms + waist, Dex3 collision spheres; it ships only Franka), so start with DexMimicGen
      interpolation and add the cuRobo config only if collisions with the table show up in the failure causes.
      Closed-loop palm correction if WS1.3 shows SONIC tracking error breaks grasps. Gate: generation success at
      D0 (+-15 cm, +-15 deg, same table) and D1 (anywhere on the table), reported with failure causes (IK, tracking, grasp,
      sim instability), compared with MoMaGen's 63 % at D0.

- [ ] **WS4. Stage 1 stance sampling and feasibility (port of MoMaGen's base-pose sampling).** (2026-12-14: reported, coverage gate failed 21/50 (37/50 before the arm-case hits); accepted stances 21/21 ok without the 6 cm line, 0 ik/tracking; over 50: 10/50 and 21/50 vs WS3 16/50 and 32/50; close stances need an arm-motion planner; design doc "WS4 result") This is the part
      neither AutoData nor Isaac Lab's locomanipulation SDG has (the SDG copies the stop pose from the source demo).
      Port the algorithm from `momagen/datagen/data_generator.py` / `waypoint.py` and the BEHAVIOR primitives
      (reachability + visibility check), rewritten on Arena with `G1IK` and the head camera. Ring/band sampling in
      front of the table near the object; hard checks: IK reach of the pre-grasp and grasp poses (WS1.3), head-camera
      visibility (calibrated D435i), body-table collision; squat heights for low tables. Gate: of the stances it accepts,
      at least a set rate lead to WS3 success when the robot is placed there directly (teleport), so the checker
      predicts manipulation feasibility.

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
      gravity, sent token and sent Dex3 targets (the `sonic78` label, not the decoded token), phase and subtask labels; per episode: stance, scene and source-demo ids.
      LeRobot export with GR00T `unitree_g1_sonic` keys. Visual DR: HALO `cam_fx` sensor effects + Isaac lighting /
      material / camera-extrinsics jitter (VIRAL ranges). Gate: dataset loads in GR00T's loader; videos reviewed.
      Open data-quality issue (from WS3, 2026-12-11): WS3 demos hold still for 9–12 s while the palm is corrected.
      Keep the hold frames until a cut is validated against SONIC's temporal alignment (the stored labels lag the
      sent commands by 46 ticks). far_attach demos are kept for data-quality experiments, outside the primary set.

- [ ] **WS8. Integration and scale.** Full episodes (approach + manipulation), sharding, throughput on RTX 3060 / 5080,
      dataset statistics; then the co-training experiment with real teleop data.

Order: WS0 and WS1 in parallel -> (WS2, WS4, WS6 in parallel) -> WS3; WS5 starts after WS1.1 (it needs the encoder path) and runs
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
- A grasp that AutoData's own success term accepts while the object rests on the fingers without a stable hold (or is
  pushed along the table): only the physical hold check counts (WS3 test: an object pushed but not lifted is a failure,
  labelled "grasp").
- Kimodo clips whose kinematic end pose is fine but which SONIC executes with foot slip or a fall: physics arrival
  decides, and falls are labelled, not dropped silently (WS5 gate reports them).

## Resources and risks

- GPUs: Arena rendering + physics on the workstation RTX 3060s (RTX 5080 from December); AutoData's stated minimum is
  16 GB VRAM, so large generation runs wait for the 5080; Kimodo/ARDY with the
  Llama-3-8B text encoder (~16 GB) in an H100 container (allowed GPUs, ask first); cuRobo needs a CUDA GPU.
- Risks: SONIC tracking error at grasp scale (WS1.3, WS3); Dex3 physical grasps less reliable than a weld, so lower
  generation yield than MoMaGen's 63 % (WS1.4, WS3); AutoData 0.1.0 is new and its G1 path uses pose actions, not
  SONIC (WS0 finds the coupling); the planner and Kimodo motions may not stop within a few cm
  (WS5.4 re-plan); sim-to-real gap of a rendered scene (WS7 DR, later co-training); MoMaGen's OmniGibson coupling is
  larger than the robot files (WS4 port effort).

## Next

1. D1 decided (A, 2026-11-26).
2. Write the task-level plan for WS0 + WS1 (first deliverables: AutoData's G1 example running in our container, and the
   encoder-in-the-loop executor with its parity gate).
