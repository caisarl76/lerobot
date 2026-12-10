# Synthetic manipulation data: state of the art and a plan for the G1 (2026-10-30)

Survey of methods and pipelines that generate manipulation training data in simulation (or with generative models)
instead of, or on top of, teleoperation; what the evidence says about real-world gains; and how it maps onto our
G1 + Dex3 (Inspire later) stack: SONIC tokens, Isaac Lab 2.3.2 closed-loop harness, HE/Unitree pretraining.
Main humanoid focus, with arm and mobile-manipulator work where it transfers.

Numbers marked _(secondary)_ come from summaries, not from the paper text; check them before quoting.

## Summary

- **The pattern that reliably works in the real world is co-training: a small real set plus a large generated set.**
  Sim data improved real success by 38 % on average across an arm and a humanoid (Maddukuri et al., RSS 2025);
  HumanoidMimicGen on a real G1 went from 0.51 (real only) to 0.71 with 30-50 real + 500-1000 generated demos per task;
  MoMaGen deploys mobile bimanual policies from one source demo + 40 real demos. Sim-only zero-shot works for narrow
  skills (grasping, box transport) and needs heavy domain randomization or RL at scale.
- **Synthetic data can also be a pretraining corpus.** InternData-A1 (630k sim trajectories, 4 embodiments) pretrains a
  pi0-architecture model to parity with the closed pi-dataset on 49 sim + 9 real tasks. This is the same question as
  our main goal (pretrain, then fine-tune with few own episodes), with sim in place of HE.
- **Closest to us:** HumanoidMimicGen (NVIDIA, 2026-05; G1, MimicGen + whole-body planning, GR00T N1.6), Isaac Lab
  Mimic's G1 loco-manipulation demo, VIRAL (G1, RL teacher -> RGB student, zero-shot), VLK (G1, Gaussian-splat
  scenes), `unitree_sim_isaaclab` (G1 Dex3/Inspire tasks with replay + regenerate).
- **Recommendation:** turn our Isaac handover harness into a MimicGen-style generator (source = our real handover
  episodes, executed through the unchanged SONIC deploy, kept only when the judge passes) and run a
  data-efficiency study: real N in {10, 20, 41} with and without M generated episodes. The harness already has the
  scene fitted to the robot, placement randomization, the verdict judge and real-background compositing, so most
  of the generator exists. LLM task generation, RL experts and world-model data come after this proves out.
- **The single handover scene is not enough beyond phase 1.** Section 4 plans an indoor testbed (rooms, furniture,
  object libraries, task templates, held-out evaluation split, a digital twin of the real evaluation room).

## 1. Method families

### A. Demonstration multiplication in simulation (MimicGen family)

Take a few human demos, split them into object-centric segments, re-target each segment's end-effector path to new
object poses, execute in sim, keep the successes. Physically valid by construction; inherits human motion style.

| Method                              | Robot                                                                   | Source -> generated                                                     | Real-world evidence                                                                                                          | Code              |
| ----------------------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| MimicGen (2023)                     | single arm                                                              | ~10 -> 50k                                                              | co-training gains on Franka                                                                                                  | yes               |
| DexMimicGen (ICRA 2025)             | GR-1 + 2x Inspire 6-DoF                                                 | 60 -> 21k                                                               | real2sim2real can sorting on GR-1                                                                                            | yes               |
| SkillGen (in Isaac Lab Mimic 2.3)   | arm / GR-1                                                              | adds motion planning between skill segments                             | -                                                                                                                            | Isaac Lab         |
| **HumanoidMimicGen** (2605.27724)   | **G1**, legs via HOMIE RL controller, upper body joint space, cuRobo IK | **1 VR demo -> 1000 per task**, 9-task G1 benchmark (robosuite/MuJoCo)  | sim 0.89 vs 0.48 for 100 human demos; **real G1 0.51 -> 0.71** with co-training (4 tasks, 20 trials each), GR00T N1.6 policy | project page only |
| MoMaGen (ICLR 2026)                 | bimanual mobile (base + torso + head cam)                               | 1 -> many; hard (reachability) and soft (camera visibility) constraints | real deploy after fine-tuning on 40 real demos                                                                               | project page      |
| Isaac Lab Mimic, G1 loco-manip demo | G1                                                                      | MimicGen/SkillGen + `mobility_gen` navigation                           | GR00T N1.6 G1 checkpoint evaluated in Isaac Lab-Arena                                                                        | yes               |

Lessons: object-centric segmentation and a planner between segments are the whole method; the effort is in the
scene (assets, physics) and the success check. HumanoidMimicGen's whole-body planning (base pose, then IK, then arm
motion) is what makes it work for a legged robot, and its policy is GR00T N1.6 — close to ours.

### B. Programmatic / LLM-generated tasks with planners (no human demo)

Experts are code: grasp synthesis + motion planning, or LLM-written task programs checked in sim.

| Method                              | Scope                                                             | Notes                                                                                                                                                                                  |
| ----------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| RoboTwin 2.0 (2506.18088)           | 50 bimanual tasks, 5 embodiments, 100k+ trajectories, 731 objects | MLLM writes task code, sim feedback repairs it; DR over clutter, light, background, table height, language. +367 % over a 10-real-demo baseline with synthetic + 10 real _(secondary)_ |
| HumanoidGen (NeurIPS 2025)          | H1-2 + **Inspire** hands, SAPIEN, 20 tasks                        | LLM emits spatial constraints, trajectory optimizer solves arm/hand motion, MCTS for long horizon. Sim only, no real test                                                              |
| GraspVLA / SynGrasp-1B (2505.03233) | billion-frame grasping, Galbot                                    | BODex grasps + cuRobo plans + ray-traced renders + DR; zero-shot sim-to-real grasping ~90 % _(secondary)_                                                                              |
| InternData-A1 (CVPR 2026)           | 630k traj, 7,433 h, 4 embodiments, 70 tasks                       | sim-only pretraining ≈ pi-dataset; zero-shot sim-to-real > 50 % on 10 tasks; open pipeline                                                                                             |
| Genie Sim 3.0 (AgiBot, 2026-01)     | Isaac Sim, LLM scene generation, video -> asset                   | 10,000+ h synthetic data claimed; open source (`AgibotTech/genie_sim`)                                                                                                                 |
| RoboCasa365 (2603.04356)            | 365 kitchen tasks, 2,500 scenes                                   | 600 h human + 1,600 h generated demos (mobile manipulator)                                                                                                                             |

Lessons: scale and diversity come cheaply once the expert is code, but dexterous expert code is hard (grasp
synthesis for Dex3/Inspire, contact-rich handover). For us this is phase 2, after a task-specific generator.

### C. RL experts in simulation, distilled to a vision policy

Train a privileged-state RL teacher per task, distill to an RGB/depth student (DAgger + BC), randomize everything.

| Method                             | Robot                                                   | Result                                                                                                                                                                             |
| ---------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Lin et al., CoRL 2025 (2502.20396) | humanoid with two dexterous hands                       | grasp-and-reach, box lift, **bimanual handover** zero-shot; automated real-to-sim tuning of the hand; hybrid sparse-keypoint + depth input                                         |
| **VIRAL** (2511.15200, CVPR 2026)  | **G1**                                                  | RL teacher -> RGB student with online DAgger + BC; wide visual DR and real-matched hands/cameras; 54 walk-pick-place loops with no real data. Reliable only when scaled to 64 GPUs |
| OmniRetarget (2509.26633)          | **G1** whole body                                       | interaction-preserving retargeting turns one human demo into many object/terrain variants; RL tracking, zero-shot on the robot                                                     |
| Choi et al. (2603.18532)           | VLA RL fine-tuning in generated 3D worlds (EmbodiedGen) | real success 21.7 % -> 75 % via sim RL + DR                                                                                                                                        |

Lessons: the only family with zero-shot dexterous results, but compute-heavy and per-task reward work. Our
handover is the same task class as Lin et al.; worth revisiting if co-training saturates.

### D. Real-to-sim-to-real (reconstruct the real scene, generate in it)

| Method                           | How                                                                                                                      | Result                                                                                                                          |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| RoboSplat (RSS 2025)             | 3D Gaussian scene from multi-view images, edit object poses/types, views, lighting, embodiment; one demo                 | real 87.8 % one-shot vs 57.2 % for hundreds of real demos + 2D augmentation                                                     |
| Re3Sim, RoboGSim, RoboSimGS      | 3DGS appearance + mesh physics in Isaac/other engines, privileged-expert demos                                           | zero-shot transfer reported                                                                                                     |
| DemoGen (RSS 2025)               | edits segmented point clouds + MimicGen-style trajectory adaptation, no simulator                                        | ~0.01 s per generated demo; needs point-cloud policies                                                                          |
| **VLK** (2606.30645, Amazon FAR) | iPhone LiDAR scan -> 3DGS scene, diffusion-generated G1 motions (OmniRetarget-retargeted), rendered in Isaac Sim with DR | **real G1**: walk/put 18-20/20, pick floor 16-18/20, pick from surface 11-13/20; lighting DR alone 41 % -> 87 % walking success |
| DEXTERA (2609.21045)             | single image -> deployable dexterous manipulation                                                                        | details not checked                                                                                                             |

Lessons: closes the visual gap without hand-built assets. Our compositing of the real s03 background
(`COMPOSITE_BG`) is a cheap 2D form of this; a 3DGS scan of the lab is the full form.

### E. Generative world models as data sources

| Method                               | What it produces                                                                                            | Caveat                                                                                          |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| DreamGen / GR00T-Dreams (2505.12705) | fine-tuned video model (Cosmos Predict 2) dreams new tasks, an inverse dynamics model labels pseudo-actions | log-linear gains up to 333x the demos in RoboCasa; used for GR00T N1.5 data                     |
| Ctrl-World (ICLR 2026)               | action-conditioned multi-view world model on DROID                                                          | ranks policies without real rollouts; fine-tuning on imagined successes +44.7 % for pi0.5-DROID |
| Cosmos Transfer 2.5                  | re-renders sim (or real) video from depth/segmentation/edges                                                | photoreal augmentation of sim renders; little published policy-level evidence                   |

Lessons: cheap visual and task diversity, but the actions are inferred. For us an IDM would have to predict SONIC
tokens + Dex3 joints from video, which is unvalidated; contact physics is not guaranteed. Best used for visual
augmentation of physically generated data and for policy evaluation, not as the action source.

### F. Training recipes

- **Co-training** (Maddukuri et al.): sim and real need not match closely in scene or objects; camera placement and
  object placement alignment matter most. Mix ratios are tuned per task.
- **Data-efficiency evidence:** HumanoidMimicGen 30-50 real per task; MoMaGen 40 real; RoboTwin 2.0 10 real.
- **What drives dexterous sim-to-real for VLAs** is the subject of Jin et al. (2603.22876, ECCV 2026: DR levels,
  photorealism, physics realism, RL; 10k+ real trials). Worth reading in full before choosing DR settings.

## 2. Arm and mobile-manipulator takeaways

- Arms: MimicGen/SkillGen + RoboCasa or RoboTwin 2.0 is the mature path; GraspVLA shows sim alone suffices for
  grasping when rendering is ray-traced and DR is wide.
- Mobile: MoMaGen's constraints (base reachability, keep the object in the head camera's view) are exactly the
  problem G1 locomotion adds; RoboCasa365 and BEHAVIOR-1K are the large mobile benchmarks; VLK and VIRAL show
  G1 walking-manipulation from sim.

## 3. Fit to our stack

### What we already have

- Isaac Lab 2.3.2 scene fitted to the real handover: measured case and tapered bottle, Dex3 hands, head camera within
  ~1.6 deg, SONIC C++ deploy unchanged behind DDS, automatic verdicts, per-trial seeded placement randomization over
  the real range ([Isaac eval](./2026-10-17-g1-isaac-handover-eval.md), [sim-real gap](./2026-10-20-g1-isaac-sim-real-gap-handover.md)).
- Established: the sim reproduces the real grasp and the outcome turns on cm-level placement; replayed real tokens
  track with ~2 deg rms; rendered frames delay GR00T by ~0.3 s versus real frames, compositing the real background
  removes it.
- Action format: SONIC encoder mode 0 takes 29-D absolute joint targets (10 future frames) -> 64-D token; Dex3 finger
  joints bypass SONIC ([SONIC audit](./2026-09-23-sonic-roundtrip-audit.md)). So a generator only has to produce
  joint-target trajectories; encoding and physically valid execution reuse the existing deploy.

### Proposed phase 1: HandoverMimicGen on the existing harness

1. **Sources:** our real handover episodes (pick the cleanest 10-20 from the 261014/261015 sets).
2. **Segment** each into reach-and-grasp (relative to the bottle) and lift-and-hand-over (relative to the handover
   zone); the gripper-closing frame from Dex3 joints marks the boundary.
3. **Transform:** for a new bottle pose, apply the bottle-pose delta to the grasp segment's wrist poses (FK of the
   recorded 29-D joint targets, or measured joints if targets were not kept), interpolate from the current wrist,
   solve arm IK, keep legs/waist from the source, copy finger trajectories.
4. **Execute** the joint targets through the SONIC encoder and the C++ deploy in Isaac; record head renders, 46-D/78-D
   state and the tokens actually sent, in the existing `sonic78` / `state46` LeRobot format.
5. **Keep** only judge-passed episodes (lift + handover, no knock-over).
6. **Randomize:** bottle placement over and beyond the real range, bottle shapes/colours, case height (+-5 cm), lights,
   textures, camera extrinsics (+-2 deg), distractors; half the episodes with composited real backgrounds.

Throughput: one stack per trial at real time, ~20 s per attempt -> roughly 150 attempts per stack-hour; 1,000 kept
episodes is an overnight run per stack at a 50 % keep rate. Check Isaac Lab Mimic's annotation/generation code first;
it may fit if we expose an end-effector action space, but our DDS + SONIC loop is the part it does not cover.

### Phase 1 experiment (answers the main goal directly)

| Arm          | Real episodes | Generated episodes     | Init      |
| ------------ | ------------- | ---------------------- | --------- |
| baseline     | 10 / 20 / 41  | 0                      | HE        |
| co-train     | 10 / 20 / 41  | 250 / 1,000            | HE        |
| sim-pretrain | 10 / 20       | 1,000 (pretrain stage) | HE -> sim |

Evaluate on the 20 fixed Isaac placements (already scripted) and a robot session per promising cell. The claim to
test: with generated data, 10 real episodes match the 41-episode result. Generated episodes must be held out from the
Isaac evaluation placements, or the sim score just measures memorization.

### Phase 2 and later

- **More tasks:** LLM task programs + generated assets (RoboTwin 2.0 / HumanoidGen / EmbodiedGen style) for a G1
  synthetic pretraining corpus, compared against HE pretraining (InternData-A1's question on our embodiment).
- **Loco-manipulation:** HumanoidMimicGen-style whole-body planning with SONIC planner mode for walking; MoMaGen's
  visibility constraint for the head camera.
- **Visual realism:** 3DGS scan of the lab (VLK / RoboSplat) and/or Cosmos Transfer on renders, measured against the
  composited-background result we already have.
- **Contact-rich failures:** RL teacher in Isaac with real-to-sim hand tuning (Lin et al.) if MimicGen data does not
  fix grasp robustness.
- **Inspire hands:** `unitree_sim_isaaclab` ships G1 Inspire tasks; DexMimicGen, HumanoidGen and EgoVLA all used
  Inspire hands (GR-1 / H1), so assets and retargeting exist. Its 6 actuated DoF (12 coupled joints) make grasp
  synthesis simpler than Dex3's 7-DoF fingers.

## 4. Indoor manipulation testbed in simulation

The phase 1 scene (one case, one bottle) is enough to prove the generator, but not enough for the main goal.
Generated data from one scene teaches one scene, and an evaluation in one scene cannot measure generalization. We
need a testbed: many rooms, furniture at different heights, many objects (rigid and articulated), and task
definitions with automatic success checks. The same testbed serves two uses: data generation, and a held-out
benchmark whose scores we check against robot sessions.

### Layers

| Layer       | What it holds                                                                         | Candidate sources                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ----------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Rooms       | floor plan, walls, lighting, walkable area                                            | own lab scan (3DGS + collision meshes, as in VLK), Infinigen Indoors (procedural, BSD, exports to Isaac Sim), InternScenes (~40k sim-ready scenes, 1.96M objects), GRScenes (99 USD home/commercial scenes, InternUtopia), BEHAVIOR-1K (50 scenes, 9k+ objects, OmniGibson on Isaac Sim), SceneSmith (ICML 2026, VLM agents build sim-ready rooms with clutter and articulated objects), Genie Sim 3.0 (LLM scene generation on Isaac Sim) |
| Furniture   | support surfaces (table, counter, shelf, cabinet), articulated parts (drawers, doors) | the room sources above; Infinigen-Sim articulated generators (18 categories); ArtVIP; PartNet-Mobility                                                                                                                                                                                                                                                                                                                                     |
| Objects     | task objects + distractors with mass and friction                                     | scans of our real task objects (bottle, case, laptop); Objaverse-class libraries; generated assets (EmbodiedGen-style); RoboTwin-OD (731 annotated objects)                                                                                                                                                                                                                                                                                |
| Tasks       | task template + success predicate + language                                          | ours: handover, laptop close, pick-and-place to a surface, drawer open/close, put into a bin                                                                                                                                                                                                                                                                                                                                               |
| Composition | build `room x furniture x objects x robot x task` without per-variant code            | Isaac Lab-Arena (Scene / Embodiment / Task, G1 supported, GR00T server-client evaluation like ours) or our harness with a scene loader                                                                                                                                                                                                                                                                                                     |

### Randomization axes (generation split)

Room and support surface (height 0.7-1.0 m, the G1 reach band), object instance and pose, distractors, lighting,
materials, camera extrinsics (+-2 deg), and the robot's start stance relative to the furniture. When the stance
changes, the generator must place the base first: reachability plus keeping the object in the head camera's view,
as in MoMaGen and HumanoidMimicGen.

### Evaluation split

- Keep rooms and object instances that never appear in generated data.
- Use a fixed set of seeded placements per task (as the 20-placement handover protocol does now).
- Keep one digital twin of the real evaluation room. Check that sim scores rank the policies in the same order as
  robot sessions before trusting the other rooms. The handover gap work showed this check is necessary.

### Milestones

1. **Lab twin:** scan the real evaluation room; rebuild the handover case plus 2-3 other furniture pieces with
   measured heights; reuse the existing calibration (camera, case, bottle).
2. **Scene library:** 10-20 rooms (Infinigen first, because its licence is clear; then InternScenes / GRScenes after a
   licence check), each with annotated support surfaces and walkable area, loaded into our Isaac Lab 2.3.2 / Isaac Sim
   5.1 stack.
3. **Task layer:** 5-8 task templates with success predicates and object sets; first the tasks we already have on the
   robot (handover, laptop close) so that sim scores can be compared with robot scores.
4. **Generation and benchmark:** run the phase 1 generator across rooms; freeze the held-out evaluation split.

### Decisions (user, 2026-11-16)

- **Licences:** this work is not commercial use, so GRScenes (CC BY-NC-SA 4.0) and BEHAVIOR's data licence are
  acceptable. Infinigen is BSD.
- **Versions:** follow the version each SOTA tool is released for. The pipeline core follows Isaac Lab-Arena 0.3.1
  (Isaac Sim 6.0.1, Isaac Lab 3.0.0). Each other tool keeps its own version in its own container (table below).
- **GPUs:** build on the current workstation (2x RTX 3060 12 GB, driver 580.178, 62 GB RAM, 16 cores). An RTX 5080
  (16 GB, Isaac Sim's "good" tier) arrives in December; the pipeline must be working before then. The H100 hosts
  have no RT cores, so they cannot render; they stay for policy servers and training.

| Tool                                 | Version it targets                          | Use here                                                |
| ------------------------------------ | ------------------------------------------- | ------------------------------------------------------- |
| Isaac Lab-Arena 0.3.1                | Isaac Sim 6.0.1, Isaac Lab 3.0.0 (docker)   | pipeline core: scenes, tasks, Mimic, evaluation         |
| Isaac Lab Mimic / SkillGen           | inside Isaac Lab 3.0.0                      | demo generation                                         |
| LeRobot EnvHub Arena integration     | Arena 0.1.1, Isaac Sim 5.1, Isaac Lab 2.3.0 | reference only (older)                                  |
| Our SONIC handover harness           | Isaac Sim 5.1, Isaac Lab 2.3.2              | reference evaluation until the port passes its gates    |
| `unitree_sim_isaaclab`               | Isaac Sim 4.5 / 5.0 / 5.1                   | G1 Dex3/Inspire assets and tasks                        |
| InternUtopia / GRScenes, BEHAVIOR-1K | Isaac Sim 4.5                               | room sources, converted once to USD that loads in 6.0.1 |
| Infinigen Indoors / Infinigen-Sim    | Blender export, tested with Isaac Sim       | procedural rooms and articulated assets                 |

### Constraints still open

- **RTX 3060 and Isaac Sim 6.0.1:** NVIDIA lists 16 GB (RTX 4080) as the minimum for 5.1 and 6.0. Our 5.1 harness
  runs on the 12 GB RTX 3060, but 6.0.1 on it is not yet tested. This is the first check.
- **Articulation:** Infinigen's whole-scene USD export has no articulation; articulated assets come separately.
- **Speed:** measure the trial rate per room on the 3060 before planning data volumes.

## 5. Arena vs SONIC

These are not the same kind of thing. Isaac Lab-Arena is an environment framework (scene x embodiment x task, Mimic,
evaluation) that ships its own G1 whole-body controller (WBC). SONIC is the whole-body controller our robot runs; our
harness puts it in one hand-built Isaac scene. So the choice is about two parts: who builds the environments, and
which controller moves the simulated robot.

|                                   | Arena with its G1 WBC                                                                                                                                                                     | Our SONIC harness                                                                                                                                                                                                                                                                                                                                                         |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Controller                        | lower body: AGILE (one end-to-end velocity RL policy) or HOMIE (stand + walk pair); upper body: joint targets, Pink IK from end-effector targets during teleop and Mimic                  | SONIC v1.1: encoder (29-D joint targets, 10 future frames) -> 64-D token -> decoder at 50 Hz -> PD setpoints; NVIDIA's C++ deploy over DDS                                                                                                                                                                                                                                |
| Policy action                     | 43 joint targets (legs, waist, arms, Dex3) + 14-D end-effector poses + base height (1) + navigate command (vx, vy, yaw) + torso rpy (3), 50 Hz (`nvidia/Arena-G1-Loco-Manipulation-Task`) | `sonic78` = 64-D token + 14 Dex3 joints (or 28-D / 46-D joint variants through the encoder); 50 Hz for our handover and multitask data and models, 30 Hz for the HE / Unitree pretraining sets and every HE pretrain except one (the GR00T HE pretrain on `sonic78_nolimit_sonicstate46_50hz`, HE resampled to 50 Hz with 30 fps video, used by the multitask GR00T runs) |
| Rates                             | physics 200 Hz, control 50 Hz (decimation 4), dataset and head camera 50 fps                                                                                                              | physics 200 Hz (dt 0.005, CPU PhysX); SONIC decoder 50 Hz; token stream 50 Hz ticks; policy 50 Hz (`POLICY_FPS=50`, replan 0.4 s; 30 Hz HE policies are interpolated to 50 Hz); recording 50 Hz; head camera 30 Hz, 15 Hz with `COMPOSITE_BG`, 7.5 Hz in the later composite sessions                                                                                     |
| Hands                             | Dex3, 7 joints per hand                                                                                                                                                                   | Dex3, fingers bypass SONIC                                                                                                                                                                                                                                                                                                                                                |
| Real robot                        | not our deploy stack                                                                                                                                                                      | the controller our G1 runs today                                                                                                                                                                                                                                                                                                                                          |
| Tracking (our MuJoCo test, 10-02) | decoupled WBC (GR00T-WholeBodyControl, HOMIE family): palm p95 9.6-11.0 cm, 4.5-7.3 cm with gravity compensation, 5-10x more table contact. AGILE not tested by us                        | palm p95 2.7-3.5 cm                                                                                                                                                                                                                                                                                                                                                       |
| Walking                           | navigate command, native                                                                                                                                                                  | planner mode (`--start planner`), used for HE policies                                                                                                                                                                                                                                                                                                                    |
| Parallel environments             | yes, GPU-parallel (2,390 env-steps/s with 1,024 envs, no cameras, RTX 5880)                                                                                                               | no: one C++ deploy + DDS per trial, real time (CPU physics 1.37x real time on the 3060)                                                                                                                                                                                                                                                                                   |
| Demo generation                   | Isaac Lab Mimic built in (G1 example: 5 teleop demos -> 50 generated)                                                                                                                     | none yet                                                                                                                                                                                                                                                                                                                                                                  |
| Scenes                            | composable scene library, any USD room                                                                                                                                                    | one case + one bottle, calibrated to the real room (camera within ~1.6 deg, measured case, tapered bottle)                                                                                                                                                                                                                                                                |
| Reuse of our models and data      | HE / Unitree / handover data are `sonic78`; a policy trained on Arena actions needs another action head and cannot start from our HE pretrains as they are                                | same format as all our datasets and pretrains                                                                                                                                                                                                                                                                                                                             |
| Versions                          | Isaac Sim 6.0.1, Isaac Lab 3.0.0                                                                                                                                                          | Isaac Sim 5.1, Isaac Lab 2.3.2                                                                                                                                                                                                                                                                                                                                            |

### Options

- **A. Arena with its own WBC.** Fastest start: scenes, Mimic and evaluation work out of the box. But the data comes
  in another action space from another controller. Our robot runs SONIC, so these policies do not deploy on our
  stack, and the controller we tested from that family tracked the palm 3-4x worse.
- **B. Our SONIC harness, extended.** Matches the robot. But we must build the scene loader, the task layer and the
  generator ourselves, and one real-time stack per trial limits the data volume on two RTX 3060s.
- **C. Arena + SONIC embodiment (recommended).** Arena builds the scenes, tasks, Mimic generation and evaluation. A
  new Arena embodiment `g1_sonic` runs the SONIC encoder and decoder inside the Isaac process as its action term.
  Our offline SONIC harness already reproduces the official C++ deploy within 0.2-0.8 cm, so this is a port, not new
  research. Mimic's end-effector targets go through IK to 29-D joint targets, then through the encoder; the dataset
  records the tokens actually sent plus Dex3 joints, in `sonic78` / `state46` format. Our models, HE pretrains and the
  real robot stay on one controller.

Risks of C: the in-process SONIC must match the C++ deploy in closed loop, not only in replay; the deploy's
watchdog and startup ramp must be reproduced or the data will contain motions the real deploy rejects; walking
needs the SONIC planner model in the same action term (later, for loco-manipulation).

### Build order for option C (current GPUs, before December)

1. **Arena smoke test on the 3060:** run Arena 0.3.1's released G1 loco-manipulation evaluation (GR00T N1.6
   checkpoint, policy server on the second 3060 or an H100 host). Gate: it runs on 12 GB; record the trial rate.
2. **`g1_sonic` embodiment:** port the offline SONIC harness into an Arena action term. Gate: replay the 9 held-out
   handover episodes; the palm path matches the C++ deploy harness within 1 cm.
3. **Handover scene in Arena:** port the case, tapered bottle and head-camera calibration. Gate: the 20 fixed
   placements give GR00T he and Pi0.5 he scores inside the confidence intervals of the 5.1 harness (8/20, 14/20).
4. **Mimic on handover:** generate from real source episodes, then run the phase 1 data-efficiency study.
5. **Scene library and task templates** (section 4), then the held-out benchmark.

The RTX 5080 in December adds rendering capacity; the 3060s keep running generation.

### Step 1 result: Arena smoke test on the RTX 3060 (2026-11-24, passed)

Setup: Arena branch `release/0.3.1` (commit c7edf3a9d5). Its Dockerfile builds on **Isaac Sim 6.1.0**, not the
6.0.1 on its install page (the release notes cite 6.1 fixes). Image `isaaclab_arena:latest` (dev target, 60 GB on
disk). Isaac Sim on workstation GPU 0 (also the display), GR00T N1.6 server (Isaac-GR00T e29d8fc, checkpoint
`nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation` revision `gn1_6`) on GPU 1. Task `galileo_g1_locomanip_pick_and_place`,
object `brown_box`, embodiment `g1_wbc_joint`, cameras on, headless.

| Run                            | Physics | Result                                                                  | Speed (50 Hz control steps)                       | GPU 0 peak (incl. ~1.6 GB display) | GPU 1 peak (server) |
| ------------------------------ | ------- | ----------------------------------------------------------------------- | ------------------------------------------------- | ---------------------------------- | ------------------- |
| zero action, 1 env, 300 steps  | CPU     | loads and runs                                                          | 12-16 steps/s (0.24-0.32x real time)              | 4.85 GB                            | -                   |
| GR00T N1.6, 1 env, 1500 steps  | CPU     | success 1/1 (NVIDIA's reference: 1/1)                                   | 13.0 steps/s (0.26x)                              | 4.95 GB                            | 6.8 GB              |
| GR00T N1.6, 5 envs, 1200 steps | GPU     | 1 episode finished, success 1/1; the other 4 were still running at 24 s | 4.44 steps/s x 5 = 22 env-steps/s (0.09x per env) | 8.58 GB                            | 7.06 GB             |

- Memory gate passed: 5 envs with cameras leave ~3.5 GB free on the 12 GB card.
- Speed: one env runs at about a quarter of real time; 5 envs give 1.7x the throughput of one. A 30 s episode
  takes ~2 min with one env.
- Startup: ~11 min without caches; 105 s with the Kit shader cache, the downloaded S3 assets (`/tmp/https`) and the
  OptiX cache mounted from disk.
- Local fix: Arena 0.3.1 loads its own assets from NVIDIA's staging bucket, which has no `Isaac/6.1` copy (404);
  the production bucket has them, so our clone sets `ARENA_NUCLEUS_DIR` to the production root
  (`isaaclab_arena/assets/nucleus.py`; Arena's code carries a TODO to do the same).
- The 5-env run used GPU physics as in the docs, though the policy was trained on CPU-physics data; the docs note this.

### Step 2 result: `g1_sonic` embodiment (2026-11-25, passed)

Code: `examples/g1_dex3_training/arena_sonic/g1_sonic.py` (embodiment `g1_sonic`, action term `SonicTokenAction`,
environment `g1_sonic_replay`, policy `SonicReplayPolicy`), gate script `arena_sonic/gate.py`, Docker launcher
`arena_sonic/arena_run.sh`.

- Action: 78-D `sonic78` (64-D token + 14 Dex3 targets). Each 50 Hz control step the v1.1 decoder (the offline
  harness's `Decoder`, onnxruntime CPU) turns the token and the robot state (joints, pelvis quaternion and gyro) into
  29 PD setpoints; each 200 Hz physics step the term applies tau = kp (q\* - q) - kd dq, clipped to gear_sonic's
  effort limits, in effort mode (Dex3 kp 1.5, kd 0.1). Robot: the same Unitree URDF and actuator settings as the
  Isaac 5.1 harness. The token is decoded one control tick after it arrives, as in the C++ deploy
  (`token_delay_ticks=1`).
- Reference: the clean C++ deploy runs in the Isaac 5.1 harness (parity runs of episodes 27 and 35, three each, and
  the ep30 replay). The other 8 replays of 10-20 lagged 0.2-1.6 s behind the deploy's clock, so they were not used.
- Result: palm path difference (pelvis frame, every episode tick) Arena vs C++ p50 0.13-0.18 cm, **p95 0.29-0.63 cm**,
  max 0.45-2.11 cm, at zero tick shift on 6 of 7 runs. The C++ deploy against itself (same tokens, different runs):
  p95 0.38-0.99 cm. Arena is inside the deploy's own run-to-run spread. Gate (p95 <= 1 cm on every run): **pass**.
- Speed: 89 control steps/s with one env, no camera, CPU physics (1.8x real time); startup ~40 s.
- Not ported yet: the deploy's token watchdog and startup ramp, the planner (walking), the head camera, foot contact
  sensing, the case and bottle (step 3).

### Step 3 result: handover scene in Arena (2026-11-25, passed)

Code: `arena_sonic/handover.py` (environment `g1_sonic_handover`: the measured flight case, the PET bottle with its
four colliders, floor look, dome light, robot looks, foot contact sensor; reuses `isaac_scene.py`'s constants) and
`arena_sonic/handover_trials.py` (trial runner, judged by `handover_success.Judge` as `sim_trials.py`).

- **Lockstep, not real time.** With the head camera on, Arena runs one env at 0.71x real time, so the unchanged streamer
  cannot drive it over ZMQ as it drove the C++ deploy. `handover_trials.py --mode policy` runs the streamer's episode
  logic in sim time instead: `--start planner` take-over, 1.5 s rest, first chunk, 1 s blend in, replan every 0.4 s,
  0.3 s cross-fade (the streamer's own `ChunkResampler`), 0.05 token slew limit, arm watchdog, 30 s limit, the finish
  sequence; robot session s07's settings. The policy server (`sonic_policy_server.py`, unchanged) is called through
  the streamer's `RemotePolicy`; inference costs no sim time and a fixed 0.19 s latency models it (5.1 runs: median
  0.17-0.20 s). The policy sees the 28-D g1_debug state and the composited head frame, JPEG'd as the camera server does.
- **Startup.** A cold start on the floor settles the robot deterministically at x +4.2 cm, y -0.7 cm, yaw 1.5 deg
  (5.1 harness, band start + NVIDIA's planner: x +1.0, y -0.9, yaw 1.5); case and bottle are placed in the same pose
  relative to the robot as in the 5.1 world (`REF_ROOT`). A band start with a constant planner token was worse
  (6 cm, 9 deg), so the planner itself is still needed for walking (later).
- **Isaac Sim 6.1 import differences** fixed on the way: link prims are nested along the kinematic chain under
  `Robot/Geometry` (the head camera must sit under `.../torso_link`; `Robot/torso_link` is a new prim under the static
  Robot Xform: 4.4 cm below the D435 mount at the spawn pose, in front of the neck so the chest shell fills the lower
  half of the view, and it never follows the torso: 7 cm and 7.6 deg off during a reach); link geometry is instanced (the robot looks are bound on each link's instance children); stage
  edits after the physics start invalidate the physics view (looks are bound in a prestartup event).

| Check                                                                                                  | 5.1 harness                                           | Arena                                                                                                                                                                                                                                             | Result    |
| ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| Contact physics: real s03 commands replayed, bottle at 8 grid spots (each with its run's settled pose) | lifted at 6, knocked over at 2 (0.332, -0.07 / -0.09) | same 6 / same 2; lift heights within 0.2 cm                                                                                                                                                                                                       | pass      |
| Head frame at the standing pose, composite s03 background, same bottle spot                            | -                                                     | mean pixel difference 2.2 (bottle box only; 6.1 renders the glass differently, so the bottle is an opaque look fitted to the 5.1 colours); over the 20 first frames the bottle sits 12 px higher on average (about 1 deg), same lean within 5 deg | pass      |
| GR00T he (`groot_wbt50_he_full`), 20 seeded placements                                                 | 8/20 (95% CI 22-61%); left 6/9, right-centre 2/11     | **9/20**; left 6/9, right-centre 3/11; 11 knocked over                                                                                                                                                                                            | inside CI |
| Pi0.5 he (`pi05_wbt50_he_full`, EMA), same placements                                                  | 14/20 (48-85%); left 8/9, right-centre 6/11           | **12/20**; left 7/9, right-centre 5/11; 6 knocked over, 2 dropped                                                                                                                                                                                 | inside CI |

Same verdict on 15/20 (GR00T) and 16/20 (Pi0.5) placements; Arena still ranks Pi0.5 above GR00T he. Policy servers ran
on h100_174 GPU 4; a trial takes 22-26 s of wall time on the workstation's RTX 3060 (startup ~1 min per session).

**Full render (2026-11-25, user decision).** The composite pastes the rendered robot and bottle over one still photo
of the real room, case included: when the head moves (the torso turned 16 deg and straightened 7 deg before the
grasp in GR00T trial 0), the bottle slides over a fixed case, unlike the real view. So the evaluation moves to a fully
rendered scene (case, floor, dome light; head camera at 30 fps); a 3D reconstruction of the real room waits for a
team decision (cost). Same 20 placements and settings:

| Policy   | Composite (still photo) | Full render       | Full-render failures            |
| -------- | ----------------------- | ----------------- | ------------------------------- |
| GR00T he | 9/20 (26-66%)           | **2/20** (3-30%)  | 17 knocked over, 1 grasp missed |
| Pi0.5 he | 12/20 (39-78%)          | **8/20** (22-61%) | 12 knocked over                 |

The plain render (uniform floor, a matte box for the case, no room) costs GR00T most, as the 5.1 render tests
suggested; Pi0.5 keeps the higher rank. The scene's look is now the main gap to close before data generation.

### Risks

- **Physics gap at contact:** friction, bottle mass distribution and arm stiffness against contact are still open
  in the gap doc; generated grasps that only succeed in sim teach the wrong margins. Tune these before generating.
- **Visual gap:** renders change GR00T's timing; without compositing or stronger DR, co-training can teach
  render-specific cues.
- **Motion diversity:** MimicGen copies the human's approach style; multi-cycle or stalled source episodes (261019)
  must be excluded.
- **Not first:** world-model action data (pseudo-actions in token space unvalidated) and large-scale RL (VIRAL
  needed 64 GPUs; we have shared H100 GPUs and a 2x3060 workstation).

## Sources

- MimicGen family: [DexMimicGen](https://arxiv.org/abs/2410.24185), [HumanoidMimicGen](https://arxiv.org/html/2605.27724v1) ([project](https://humanoidmimicgen.github.io/)), [MoMaGen](https://arxiv.org/html/2510.18316v4), [Isaac Lab humanoid imitation / Mimic](https://isaac-sim.github.io/IsaacLab/main/source/features/imitation-learning/humanoids_imitation.html), [Isaac Lab 2.3 blog](https://developer.nvidia.com/blog/?p=106540), [Isaac Lab-Arena evaluation](https://isaac-sim.github.io/IsaacLab-Arena/main/pages/example_workflows/locomanipulation/step_4_evaluation.html), [unitree_sim_isaaclab](https://github.com/unitreerobotics/unitree_sim_isaaclab)
- Programmatic / LLM: [RoboTwin 2.0](https://robotwin-platform.github.io), [HumanoidGen](https://arxiv.org/abs/2507.00833v1), [GraspVLA](https://arxiv.org/abs/2505.03233), [InternData-A1](https://arxiv.org/abs/2511.16651v1), [Genie Sim 3.0](https://www.therobotreport.com/agibot-launches-genie-sim-3-0-robot-simulation-platform/), [RoboCasa365](https://arxiv.org/pdf/2603.04356), [BEHAVIOR-1K](https://arxiv.org/pdf/2403.09227)
- RL / distillation: [Lin et al. 2025](https://arxiv.org/abs/2502.20396v2), [VIRAL](https://arxiv.org/abs/2511.15200), [OmniRetarget](https://arxiv.org/abs/2509.26633v2), [Sim-to-real VLA RL with generative 3D worlds](https://arxiv.org/abs/2603.18532)
- Real2sim: [RoboSplat](https://arxiv.org/abs/2504.13175v1), [Re3Sim](https://arxiv.deeppaper.ai/papers/2502.08645v3), [RoboGSim](https://arxiv.org/html/2411.11839v2), [RoboSimGS](https://arxiv.org/html/2510.10637v1), [DemoGen](https://www.arxiv.org/pdf/2502.16932), [VLK](https://arxiv.org/html/2606.30645v1), [DEXTERA](https://arxiv.org/pdf/2609.21045)
- World models: [DreamGen](https://www.emergentmind.com/papers/2505.12705), [GR00T-Dreams blog](https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models), [Ctrl-World](https://arxiv.org/pdf/2510.10125), [Cosmos world simulation (Transfer 2.5)](https://arxiv.org/pdf/2511.00062), [EgoVLA](https://arxiv.org/abs/2507.12440v1)
- Indoor scenes: [GRScenes](https://huggingface.co/datasets/InternRobotics/GRScenes), [InternUtopia](https://github.com/OpenRobotLab/GRUtopia), [InternScenes](https://arxiv.org/abs/2509.10813v2), [Infinigen export to simulators](https://infinigen.cs.princeton.edu/docs/latest/ExportingToSimulators.html), [Infinigen-Sim articulated assets](https://arxiv.org/html/2505.10755v3), [SceneSmith](https://arxiv.org/abs/2602.09153v1), [BEHAVIOR challenge](https://behavior.stanford.edu/challenge/call_for_participation.html), [Isaac Lab-Arena concepts](https://isaac-sim.github.io/IsaacLab-Arena/release/0.3.0-prerelease/pages/concepts/concept_overview.html), [Arena 0.3.1 installation](https://isaac-sim.github.io/IsaacLab-Arena/release/0.3.1/pages/quickstart/installation.html), [Arena G1 loco-manipulation workflow](https://isaac-sim.github.io/IsaacLab-Arena/main/pages/example_workflows/locomanipulation/index.html), [Arena G1 dataset](https://huggingface.co/datasets/nvidia/Arena-G1-Loco-Manipulation-Task), [Isaac Sim 6.0 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/requirements.html), [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
- Recipes: [Sim-and-real co-training](https://arxiv.org/abs/2503.24361), [Sim-to-real dexterous VLA study](https://arxiv.org/html/2603.22876), [DexSim2Real](https://arxiv.org/pdf/2605.05241)
