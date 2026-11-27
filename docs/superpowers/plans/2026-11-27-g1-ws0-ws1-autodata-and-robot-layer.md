# WS0 + WS1: AutoData in our Arena container, and the G1 + Dex3 robot layer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run NVIDIA AutoData's G1 DexMimicGen example in our Arena container, and give `g1_sonic` the pieces Stage 2
needs: joint targets executed through the SONIC encoder in the loop, palm frames and grasp detection, upper-body IK,
and physical Dex3 grasp settings that hold. These pieces are then connected once, end to end.

**Architecture:** A pure-numpy streaming encoder builds the SONIC g1-mode input (10 future frames x 5 ticks, the
moving-heading anchor term of the C++ deploy) from a look-ahead buffer of joint targets. A new action term feeds its
token into the existing decoder/PD path of `SonicTokenAction`. IK wraps Isaac Lab's Pink G1 controller config on the
same URDF. Gates compare the new joint path with the offline token path that step 2 already validated against the
C++ deploy.

**Tech Stack:** Isaac Lab-Arena 0.3.1 (`c7edf3a9d5`, Isaac Sim 6.1, Isaac Lab 3.0), AutoData v0.1.0 (commit `415b9fd`,
pins the same Arena commit), SONIC v1.1 ONNX via onnxruntime, Pink + Pinocchio (from the Isaac Lab image), numpy.

**Spec:** [master plan](2026-11-25-g1-momagen-halo-datagen-master-plan.md) (WS0, WS1) and
[staged design](../../research/2026-11-25-g1-staged-synthetic-data-design.md).

## Global Constraints

- Robot: `g1_29dof_with_hand_rev_1_0.urdf` (29 body + 14 Dex3), SONIC v1.1, decoder at 50 Hz, `token_delay_ticks=1`.
- Action label (`sonic78`, 50 Hz) = what a policy sends at tick k: `[token_k, hands_k]`. The deploy, and
  `SonicTokenAction`, decode `token_k` at tick k+1 and apply `hands_k` at once. This is the convention of the real
  teleop recordings, so a recorded label replays correctly through `g1_sonic`. The token the decoder actually used at
  tick k (`token_{k-1}`) is logged separately, for diagnosis only. Dex3 bypasses SONIC.
- Legs hold the SONIC standing pose during manipulation; no walking in WS1.
- Grasps are physical: no FixedJoint weld or attachment helper anywhere.
- All Isaac runs go through `examples/g1_dex3_training/arena_sonic/arena_run.sh` on the workstation RTX 3060s; use
  `ARENA_GPU=1` (GPU 0 also drives the display). AutoData's stated minimum is 16 GB VRAM: on a 3060 use `--num_envs`
  <= 2 and `--viz none`. `arena_run.sh` runs `docker run --rm`: nothing installed inside one run survives to the next.
- Public repo: no personal paths, hosts or credentials in committed files (use `<data root>`, env vars).
- Encoder input layout (from `sonic_targets.py`, verified against the C++ deploy): 1751 floats; `[0:4]` mode = zeros;
  `[4:294]` 10 x 29 joint positions in Isaac order (`body[:, ISAAC_FROM_MOTOR]`); `[294:584]` velocities (central
  difference at 0.02 s, `np.gradient`); `[584:644]` 10 x 6 anchor heading; rest zeros. Future frames are ticks
  `t + 5k`, k = 0..9.
- Anchor heading (C++ deploy `g1_deploy_onnx_ref.cpp`, multi-frame anchor gather in heading mode 1, and
  `ComputeApplyDeltaHeading`): `apply = H(init_robot_quat) * H(init_ref_root)^-1`, `new_ref = apply * ref_root[t+5k]`,
  `m = R(H(robot_quat_now)^-1 * new_ref)`, 6-D = `[m00, m01, m10, m11, m20, m21]`, where `H(q)` is the yaw-only
  quaternion of `q`. `init_robot_quat` is captured when the joint-target stream (re)starts. For our standing
  references `ref_root` = identity. Scope: the deploy multiplies an extra `Rz(delta_heading)` into `apply` when
  `delta_heading != 0` (planner/joystick heading). WS1 has no heading command, so `delta_heading = 0` and the formula
  above is the deploy's exactly; walking (WS4/WS5) must add the term.
- Contact sensors with `filter_prim_paths_expr` report one sensor body against many filter bodies only (Isaac Lab
  `ContactSensor` docstring). Put the sensor on the single object body and filter against the finger links.

## Review Focus

- Off-by-one between the stored label and what was executed (Task 3 tick-by-tick queue check; Task 4 gate G2:
  the per-tick label/decoder/hand check on the joint runs, and the token-mode replay of the labels at shift 0).
- Env reset in the middle of a stream, also when only one of two envs resets: no target from before the reset reaches
  that env's encoder, the other env's stream is untouched (Task 2 `test_reset_drops_old_targets`, Task 3 two-env
  smoke).
- The end of a stream: targets still in the look-ahead buffer are executed and recorded before the file is written
  (Task 2 `test_short_demo_drains`, Task 4 coverage check).
- Contact without a grasp: fingers press a bottle that stays on the table (Task 5 heavy-bottle control).
- IK that silently drops hard targets: success is counted over all targets, not over the ones IK converged on
  (Task 6 gate).

---

### Task 1: AutoData's G1 DexMimicGen example in our Arena container (WS0)

**Files:**

- Modify: `examples/g1_dex3_training/arena_sonic/arena_run.sh` (optional `AUTODATA_SRC` mount)
- Create: section "AutoData coupling" in `docs/research/2026-11-25-g1-staged-synthetic-data-design.md`

**Interfaces:**

- Produces: `AUTODATA_SRC=<path> arena_run.sh NAME 'CMD'` mounts the AutoData checkout read-only at `/autodata` and
  appends `/autodata` to `PYTHONPATH`; without `AUTODATA_SRC` the script behaves as before.

- [ ] **Step 1: Get AutoData at the planned commit with its LFS datasets**

  Clone `https://github.com/isaac-sim/AutoData` outside the repo, `git checkout 415b9fd`, `git lfs pull --include
datasets/annotated_datasets/dataset_g1_annotated.hdf5`. Check: `git -C <clone> submodule status` shows Arena at
  `c7edf3a9d5…` (the commit of our Arena clone); `python3 -c "import h5py; h5py.File('<clone>/datasets/annotated_datasets/dataset_g1_annotated.hdf5')"`
  opens (not an LFS pointer).

- [ ] **Step 2: Add the mount to `arena_run.sh`**

  When `AUTODATA_SRC` is set, add `-v $AUTODATA_SRC:/autodata:ro` and put `/autodata` after `/code` in `PYTHONPATH`.
  The generated hdf5 goes to `/eval/...` (writable), never into `/autodata`.

- [ ] **Step 3: Check the image has what AutoData imports**

  Run: `ARENA_GPU=1 AUTODATA_SRC=<clone> ARENA_ROOT=<data root>/arena ./arena_run.sh ad_imports 'python -c "import autodata_core, autodata_interfaces, autodata_examples, isaaclab_mimic, pink, pinocchio; print(\"ok\")"'`
  Expected: `ok`. If a module is missing, do not install it inside a run (the container is removed afterwards).
  Stop, list the missing modules with their AutoData `uv.lock` versions, and choose one persistent path: a derived
  image (`FROM isaaclab_arena:latest` + those pins) or AutoData's own `docker/run_docker.sh` (needs `docker login
nvcr.io`). Record the choice in the design doc.

- [ ] **Step 4: Generate 10 demos with the shipped G1 source data**

  Run (from `/autodata`, GPU 1):
  `python scripts/generate_dataset.py --env_name IsaacContrib-PickPlace-Locomanipulation-G1-Abs --viz none --device cpu --num_envs 2 --alg dexmimicgen --generation_num_trials 10 --task_descriptor autodata_examples/tasks/g1_pick_place.yaml --embodiment autodata_examples/embodiments/g1_ik_abs.yaml --input_file ./datasets/annotated_datasets/dataset_g1_annotated.hdf5 --output_file /eval/autodata/g1_small.hdf5 --result_file /eval/autodata/g1_small_result.json`
  Expected: the run ends and the file exists. Log peak GPU memory (`nvidia-smi` every 5 s). If it runs out of memory
  at `--num_envs 1`, record it and stop here (the gate moves to the RTX 5080). This is a compatibility test: NVIDIA's
  74.3 % (500/673, 100 envs, CPU physics) is context, not a pass mark.

- [ ] **Step 5: Validate structure, then replay physically**
  1. `python scripts/validate_dataset.py /eval/autodata/g1_small.hdf5 --report --result_file /eval/autodata/g1_small_result.json`
     (structure and required fields only). Expected: exit 0.
  2. `python "$ISAACLAB_PATH/scripts/tools/replay_demos.py" --task IsaacContrib-PickPlace-Locomanipulation-G1-Abs --device cpu --headless --validate_success_rate --dataset_file /eval/autodata/g1_small.hdf5`
     (the runner sets `ISAACLAB_PATH` to the Arena image's Isaac Lab; the AutoData checkout has no nested copy).
     Without `--validate_success_rate` (default off) the script prints no success count. It checks the success term
     on each episode's last state.

  Result table: attempts / successful at generation / structure-valid / successful on replay. Replay success below
  generation success is expected (AutoData's docs: PhysX is not deterministic across `env.reset`); record it, do not
  gate on it.

- [ ] **Step 6: Write "AutoData coupling" (facts only, from the run and the code)**

  What Stage 2 must provide for `g1_ik_abs.yaml`: observation keys `left/right_eef_pos/quat` (the `*_wrist_yaw_link`
  frames, world minus env origin, quaternion xyzw); the 32-D action layout (two absolute wrist poses, 14 hand joints in
  AutoData's interleaved order, 4-D body command); the subtask signal `idle_right`; the success term the generator
  calls; the env step rate. Also: the result table of Step 5, wall time per demo, peak VRAM.

- [ ] **Step 7: Commit**

  `git add examples/g1_dex3_training/arena_sonic/arena_run.sh docs/research/2026-11-25-g1-staged-synthetic-data-design.md`
  `git commit -m "arena: AutoData mount; G1 DexMimicGen example runs in our container (WS0)"`

### Task 2: Streaming SONIC encoder input with the moving-heading anchor (WS1.1, no simulator)

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/stream_encoder.py` (numpy only, importable without Isaac)
- Test: `tests/datasets/test_g1_arena_stream_encoder.py` (same `sys.path` pattern as `test_g1_dex3_sonic_targets.py`)

**Interfaces:**

- Consumes: `sonic_targets.ISAAC_FROM_MOTOR`, `NOMINAL_BODY`, `build_encoder_inputs`, `SonicEncoder`.
- Produces:
  - `LOOKAHEAD = 46` (ticks; frame `t + 45` plus one more for its central-difference velocity)
  - `heading_quat(q_wxyz: np.ndarray) -> np.ndarray` (yaw-only quaternion, wxyz)
  - `anchor_heading_6d(robot_quat, init_robot_quat, ref_roots[10,4], init_ref_root) -> np.ndarray[60]`
  - `class StreamEncoderInputs`: `reset(first_q29_motor, robot_quat_wxyz) -> None`; `push(q29_motor, hands14) ->
None`; `finish() -> None` (no more targets: the last one is held with zero velocity); `pending() -> int` (pops
    left until the last pushed target has been the centre frame; 0 = drained); `pop(robot_quat_wxyz) ->
tuple[np.ndarray[1751], np.ndarray[14]]` (encoder input, and the hand targets of its centre frame).
  - Buffer contract: `reset` pre-fills `LOOKAHEAD` copies of the reset pose with the hands of the first push (zeros
    until then). With one `push` + one `pop` per tick, target i is the centre frame at pop i + `LOOKAHEAD`. A new
    target enters the last future slot at once, so it can change the encoder output before it is the centre frame;
    46 ticks is when the centre frame reaches it, not when the robot first reacts. After `finish()`, `pop` keeps
    working until `pending() == 0`.

- [ ] **Step 1: Write the failing tests**
  - `test_anchor_identity_when_heading_unchanged`: robot quat = init quat = yaw 30 deg, pitch 5 deg ->
    `anchor_heading_6d` == `np.tile([1,0,0,1,0,0], 10)` (atol 1e-9).
  - `test_anchor_after_robot_turned`: init yaw 0, robot yaw +10 deg -> every frame equals the first two columns of
    Rz(-10 deg), row-major.
  - `test_anchor_ignores_pitch_roll`: robot quat with pitch 8 deg, roll 4 deg, yaw = init yaw -> identity 6-D.
  - `test_anchor_yaw_wrap`: init yaw 179 deg, robot yaw -179 deg -> equals Rz(-2 deg) columns.
  - `test_matches_offline_inputs`: a 50 Hz 28-D trajectory (arms sweep 0.5 rad over 3 s, hands ramp) -> body via
    `NOMINAL_BODY` with arms at `[15:]`; reset with `q0 = actions[0]`, push every row, `finish()`, pop until
    `pending() == 0` with a constant robot quat; skip the `LOOKAHEAD` pre-fill pops; the stacked inputs equal
    `build_encoder_inputs(actions, limits=±10, arm_speed_limit=None, hand_speed_limit=None, fps=50)[0]` row by row
    from the second real tick on (atol 1e-6; the first real tick differs on purpose: the stream knows the held pose
    before it, offline uses a forward difference) and the hands equal its second output.
  - `test_short_demo_drains`: 30 targets (shorter than `LOOKAHEAD`), hands open except the last 5 rows closed;
    `finish()`; pops until drained = `LOOKAHEAD + 30`; the last pop has centre frame = the last target, zero
    velocity, and closed hands.
  - `test_fill_holds_first_target`: after `reset(q0, quat)`, `pop` works at once; the first `LOOKAHEAD` pops have
    centre frame `q0`, and their future frames are `q0` or pushed targets, never zeros.
  - `test_reset_drops_old_targets`: push 60 targets of pose A, `reset(B)`, push B; no popped input contains A.

- [ ] **Step 2: Run them to see them fail**

  Run: `uv run pytest tests/datasets/test_g1_arena_stream_encoder.py -v` — Expected: FAIL (module not found).

- [ ] **Step 3: Implement `stream_encoder.py`**

  Buffer of motor-order q29 rows covering ticks `t-1 .. t+46`; positions and velocities computed exactly as
  `build_encoder_inputs` (convert with `ISAAC_FROM_MOTOR`, `np.gradient`-equal central differences, zero velocity on
  the last target after `finish()`). Missing future rows: the reset pose before the first push, the last target after
  `finish()`. The anchor uses `ref_root` = identity and `init_robot_quat` from `reset`.

- [ ] **Step 4: Run the tests** — Expected: all PASS; also `uv run pytest tests/datasets/test_g1_dex3_sonic_targets.py`
      still passes.

- [ ] **Step 5: Commit** — `git commit -m "g1 arena: streaming SONIC encoder inputs with the deploy's anchor heading"`

### Task 3: Joint-target action term and the `g1_sonic_joint` embodiment (WS1.1)

**Files:**

- Modify: `examples/g1_dex3_training/arena_sonic/g1_sonic.py`
- Test: `tests/datasets/test_g1_arena_stream_encoder.py` (hand-order test only; the term itself is tested in the
  Step 4 smoke runs and in Task 4)

**Interfaces:**

- Consumes: `StreamEncoderInputs` (Task 2), `SonicEncoder` (model `$GEAR_ROOT/gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx`,
  `observation_config.yaml` beside it).
- Produces:
  - `JOINT_ACTION_DIM = 43`: action = q29 in motor order (`BODY_NAMES`) + 14 Dex3 targets in dataset order (`HANDS`).
  - `class SonicJointTargetAction(SonicTokenAction)`, per env and tick:
    - `last_q43` (the term's input), `last_enc_input: np.ndarray[num_envs, 1751]` (sent to the encoder ONNX),
    - `label78: np.ndarray[num_envs, 78]` (`[token_k, hands_k]` handed to `SonicTokenAction.process_actions` = the
      dataset label, see Global Constraints),
    - `decoded_token: np.ndarray[num_envs, 64]` (the token the decoder used this tick; `SonicTokenAction` exposes it
      as `self._decoded_token`, set where it pops `tok`),
    - `lookahead_ticks` (46), `finish(env_ids)`, `pending(env_ids) -> np.ndarray[int]`.
  - `SonicJointTargetActionCfg(token_delay_ticks=1)`; embodiment `g1_sonic_joint` (same scene, cameras and
    observations as `g1_sonic`, this action term).
  - `AUTODATA_HAND_ORDER` (tuple of 14 joint names, from `g1_ik_abs.yaml`) and
    `autodata_to_dataset_hands(h: np.ndarray) -> np.ndarray` / `dataset_to_autodata_hands`.
  - `SonicReplayPolicyCfg.mode: str = "token"`; `"joint"` sends `np.r_[ref["joint_q29"][i], ref["hands"][i]]`, calls
    `finish()` after the last reference tick, keeps stepping until `pending() == 0` plus one tick, then writes. Joint
    mode also records `label78`, `decoded_token`, the applied hand target, `enc_input`, the root quat and the tick
    of each env reset per tick into `sim_state.npz`.

- [ ] **Step 1: Write the failing test** `test_autodata_hand_order_roundtrip`: a vector with value = index in
      AutoData order maps to the dataset order by joint name and back unchanged; `left_hand_thumb_0_joint` lands at
      `HANDS.index("left_hand_thumb_0_joint")`.

- [ ] **Step 2: Run it** — Expected: FAIL.

- [ ] **Step 3: Implement.** `SonicJointTargetAction.process_actions`: per env, on the first call after that env's
      reset call `reset(q29, root quat)` with the action's q29 (other envs untouched); `push` the action; `pop` with
      the current root quat; encode on CPU (one `SonicEncoder` shared by all envs); build `label78` and call
      `SonicTokenAction.process_actions` with it, so the token delay, decoder and PD stay one code path. Put the
      hand-order helpers in `stream_encoder.py` (no Isaac import) and re-export them.

- [ ] **Step 4: Run the test** — Expected: PASS. Then two smoke runs with `g1_sonic_joint`:
  - one env holding `DEFAULT` for 300 ticks: the robot stands, pelvis height within 2 cm of the token-mode settle
    (0.787 m);
  - two envs, env 0 sweeping the right arm; env 1 holds pose A (right arm raised 0.4 rad) until tick 150, is reset
    alone there, then holds pose B (`DEFAULT`). env 0's `enc_input` rows equal those of a one-env run of the same
    sweep (atol 1e-6); no `enc_input` row of env 1 after the reset contains pose A.
  - Queue check, `g1_sonic` token mode, two envs, 40 ticks: the token changes at ticks 10 and 25, the hands at ticks
    15 and 30 (never on the same tick); env 1 is reset alone at tick 20 with different token and hands before and
    after. Per tick and env, with `sent = label78` (the term input): steady streaming `decoded_token[k] ==
sent[k-1, :64]`; on the first tick and the first tick after that env's reset `decoded_token[k] == sent[k, :64]`
    (the queue is filled with the new token); applied hand target `== sent[k, 64:]` on every tick. Exact equality.

- [ ] **Step 5: Commit** — `git commit -m "g1 arena: joint-target action term (SONIC encoder in the loop)"`

### Task 4: Joint-path gates in sim (WS1.1 gate)

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/joint_gate.py`
- Modify: `examples/g1_dex3_training/arena_sonic/g1_sonic.py` (`G1SonicReplayEnvironmentCfg.spawn_yaw_deg: float = 0.0`
  for the initial pose; `yaw_kick_deg: float = 0.0` and `yaw_kick_tick: int = -1`: rotate the root pose about z once
  at that tick, position and velocities kept)

**Interfaces:**

- Consumes: `SonicReplayPolicy` (modes `token`, `joint`), `gate.palms`, `gate.diff`, `joint_chunk_to_sonic`,
  `build_encoder_inputs`, `anchor_heading_6d`.
- Produces: `joint_gate.py prepare REF_DATASET EP OUT` writes `OUT/streamer.npz` with `wall = arange(n) * 0.02`,
  `phase = "episode"`, `token` (offline: `joint_chunk_to_sonic(fps=50)`), `hands`, `joint_q29`;
  `joint_gate.py labels RUN_JOINT OUT` writes a token-mode `streamer.npz` from the joint run's recorded `label78`;
  `joint_gate.py score ...` writes `gate.json` and prints PASS/FAIL per gate.

Gates (they replace the master plan's "vs C++" wording: the C++ deploy never ran joint references, only tokens; the
offline token path is the one step 2 validated against it within 0.29-0.63 cm p95). Shifts are fixed; the best of
±3 ticks is reported for diagnosis only. Every scored tick must lie inside the run's record (no index clipping;
`score` fails if `palms` would clip).

- **G1 encoder input:** the joint run's `enc_input` at tick i + `LOOKAHEAD` equals `build_encoder_inputs` of the same
  references at tick i with its anchor block replaced by the recorded one (atol 1e-5), every tick after the first;
  and each recorded anchor equals `anchor_heading_6d(recorded root quat, quat at stream reset)` (atol 1e-6).
- **G2 labels:** (a) on every tick of every joint run, the Task 3 queue relations hold exactly (`decoded_token[k] ==
label78[k-1, :64]`, or `label78[k, :64]` on the first tick after a reset; applied hands `== label78[k, 64:]`).
  (b) The token-mode replay of the recorded `label78` matches the joint run's palm path at shift 0, p95 <= 0.2 cm,
  and shift 0 is the best shift. (a) catches a one-tick hand error that barely moves the palm; (b) checks that the
  labels reproduce the physics.
- **G3 palm parity:** joint run vs offline token run, palms in the pelvis frame, joint run shifted by exactly
  `LOOKAHEAD`: p95 <= 1.0 cm on every episode. The two token streams differ only through the anchor (offline uses
  identity; in the loop it follows the robot's small yaw drift); report the max anchor deviation from identity.
- **G4 heading wiring:** a joint run holding `DEFAULT` with `yaw_kick_deg=10` at tick 150: the next recorded anchor
  equals the Rz(-10 deg) columns within 0.5 deg, and the robot stays up (pelvis height within 3 cm of 0.787 m).
- **G5 frame invariance:** the joint run with the robot spawned at yaw 90 deg vs yaw 0: palm path (pelvis frame) p95
  <= 1.0 cm and root yaw change over the run within 3 deg of the yaw-0 run. (G4 checks the anchor; G5 checks that
  nothing else in the term uses world-frame yaw.)

- [ ] **Step 1:** `prepare` for episodes 27 and 35 of `handover_bottle_joint28ref_261002` (measured arm + hand joints,
      50 Hz; legs and waist from `NOMINAL_BODY`), on the host with `uv run` (needs onnxruntime), writing to
      `$ARENA_ROOT/eval/joint_gate/` so the container sees it under `/eval/joint_gate/`. Check: `token` lies on the
      1/16 grid.
- [ ] **Step 2:** Per episode: token run, joint run, joint run at spawn yaw 90; then `labels` + its token run. One
      `DEFAULT` joint run with the yaw kick.
- [ ] **Step 3:** `score` — Expected: G1-G5 PASS. Order of diagnosis on a FAIL: G1 first (encoder inputs), then G2
      (labels), before touching any simulator setting.
- [ ] **Step 4:** Record the numbers in the design doc (a short "WS1.1 result" paragraph) and commit
      `joint_gate.py` + doc: `git commit -m "g1 arena: joint-path gates (encoder input, labels, palm parity, heading)"`
- [ ] **Step 5: Checkpoint review.** A fresh reviewer reads Tasks 2-4 (code + `gate.json`) before Task 5 starts.

### Task 5: Palm frames and grasp detection (WS1.2)

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/g1_robot.py`, `examples/g1_dex3_training/arena_sonic/grasp_metrics.py`
- Test: `tests/datasets/test_g1_arena_grasp_metrics.py`
- Modify: `examples/g1_dex3_training/arena_sonic/handover.py` (bottle contact sensor; `BOTTLE_MASS_KG` env override
  for the control below)

**Interfaces:**

- Produces:
  - `palm_pose(env, side) -> (pos[num_envs,3], quat_xyzw[num_envs,4])`: position = mean of `{side}_hand_index_0_link`
    and `{side}_hand_middle_0_link` (as the judge and `SonicReplayPolicy._record`), rotation of `{side}_wrist_yaw_link`;
    env-origin relative.
  - `wrist_pose(env, side)`: the `{side}_wrist_yaw_link` pose (AutoData's control frame), same conventions.
  - `HoldDetector(env, side, obj_name, min_force_n=0.5, min_ticks=10)`: `update() -> (touching, grasped)` bool
    tensors. `touching`: a thumb link and at least one index/middle link of that hand each push on the object above
    `min_force_n` for `min_ticks` consecutive ticks. `grasped`: `touching` and the object's lowest point at least
    2 cm above the surface it started on.
  - `max_penetration_m(env, obj_name) -> torch.Tensor[num_envs]` (deepest finger-object penetration this tick, >= 0).
  - In `grasp_metrics.py` (numpy only, used by Tasks 7 and 8 on logged arrays, so anyone can recompute a verdict from
    a log):
    - `lift_tick(obj_low_z[T], support_z, from_tick, deadline_ticks, target_m=0.10, tol_m=0.01) -> int | None`: the
      first tick >= `from_tick` where the object's lowest point is at least `target_m - tol_m` above the support, if
      it comes within `deadline_ticks`; `None` = `lift_shortfall`.
    - `palm_slip_m(obj_pos[T,3], palm_pos[T,3], palm_quat_xyzw[T,4], t0, t1) -> float`: `p_rel(t)` = object centre
      in the palm frame; returns `max_{t0<=t<=t1} ||p_rel(t) - p_rel(t0)||` (any direction, not only the distance).
  - Test `tests/datasets/test_g1_arena_grasp_metrics.py`: hand and bottle moving and turning together -> slip 0
    (atol 1e-9); the bottle sliding 2 cm sideways in the palm frame at a constant palm distance -> 0.02; a lift that
    stops at 3 cm -> `lift_tick` is `None`; a lift reaching 9.5 cm at tick 40 with `from_tick` 10, deadline 50 -> 40.
- Sensor: one `ContactSensorCfg` on the bottle's rigid body with `filter_prim_paths_expr` = the thumb/index/middle
  links of both hands (one sensor body, many filter bodies); `force_matrix_w[:, 0, m]` is the force from finger link m.

- [ ] **Step 1: Check the sensor and the depth source in one env.**
  - Touch check: replay one lifted grid placement; `force_matrix_w` has one row per listed finger link and is non-zero
    on the thumb and index/middle links during the grasp.
  - Depth source: find the separation of the PhysX contact data (`RigidContactView.get_contact_data` separations, or
    the Isaac Lab 3.0 equivalent of contact-point tracking) and check sign and unit on two boxes: one resting on the
    table (about 0 mm) and one spawned 5 mm into it (about -5 mm on the first tick). If no API gives a separation,
    stop and report: the 2 mm penetration criterion then needs a user decision.
- [ ] **Step 2: Replay the 8 grid placements of step 3** (`handover_trials.py --mode replay`) with the detector logged
      per tick. The step-3 outcome is the answer key: lifted at 6, knocked over at 2 (0.332, -0.07 / -0.09). Expected:
      on the 6, `touching` before the lift and `grasped` from the lift until the finish blend-out opens the hand; on
      the 2, `grasped` never true.
- [ ] **Step 3: Controls.**
  - Miss: the same replay with the bottle moved 10 cm sideways: `touching` never true.
  - Contact without a grasp: a lifted placement with `BOTTLE_MASS_KG=5` (the fingers close on a bottle that stays
    down): `touching` true, `grasped` false.
- [ ] **Step 4:** Commit — `git commit -m "g1 arena: palm/wrist frames, Dex3 hold detector and penetration depth"`

### Task 6: Upper-body IK with legs fixed (WS1.3)

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/g1_ik.py` (Pink + Pinocchio, no Isaac import)
- Test: `tests/datasets/test_g1_arena_ik.py` (skips if `pink`/`pinocchio` are not importable; runs in the Arena
  container)

**Interfaces:**

- Produces:
  - `class G1IK(urdf: Path)`: `solve(targets: dict[str, np.ndarray[4,4]], q_init_motor29: np.ndarray, max_iters: int
= 200, pos_tol: float = 0.005, rot_tol_rad: float = 0.05) -> tuple[np.ndarray | None, dict]`. Targets are
    `wrist_yaw_link` poses in the pelvis frame, keys `"left"`/`"right"` (one or both). Controlled joints: both arms
    (14) and the waist (3), costs and posture task from Isaac Lab's `G1_UPPER_BODY_IK_CONTROLLER_CFG` (position 8.0,
    orientation 4.0, null-space posture 0.05 on shoulders + waist). Legs stay at `q_init`. Returns `None` and
    `{"pos_err", "rot_err", "iters"}` when the tolerances are not met; joint limits from the URDF are hard.
  - `fk(q_motor29) -> dict[str, np.ndarray[4,4]]` for the wrist frames and the palm points.
  - `env_pose_to_pelvis(pos, quat_xyzw, pelvis_pos, pelvis_quat_wxyz) -> np.ndarray[4,4]`: an AutoData-style pose
    (env-origin relative, xyzw) in the pelvis frame.

- [ ] **Step 1: Failing tests**
  - `test_round_trip`: 50 random q (arms within limits, waist ±0.2 rad, seeded) -> `fk` -> `solve` from `DEFAULT`;
    the returned q reaches each target within 5 mm and 0.05 rad; legs equal `DEFAULT` legs exactly.
  - `test_unreachable_returns_none`: right target 1.5 m in front of the pelvis -> `None`, `pos_err > 0.5`.
  - `test_env_pose_to_pelvis`: pelvis at yaw 30 deg, a pose 0.4 m in front of it along its own x -> pelvis-frame
    translation (0.4, 0, 0) and the rotation composed correctly (atol 1e-9).
- [ ] **Step 2:** Run — FAIL. **Step 3:** Implement. **Step 4:** Run — PASS.
- [ ] **Step 5: Sim gate.** Robot spawned at yaw 30 deg. Grid per hand over the table top in front of the robot
      (right: x 0.30-0.50 m, y -0.30-0.0 m; left mirrored; z at pelvis + 0.0-0.20 m; palm down; 5 cm steps), targets
      given as env-origin xyzw poses and converted with `env_pose_to_pelvis`. Each: `solve` -> 2 s linear ramp from
      `DEFAULT` -> hold 2 s, through `g1_sonic_joint`, drained. Measured at the end of the hold against the target
      through `fk`: palm position and wrist rotation. Report per hand: total targets / IK converged / tracked (palm
      <= 3 cm and wrist rotation <= 10 deg). Gate: converged >= 90 % of total and tracked >= 90 % of converged, per
      hand. Also report the error map and the elbow difference IK vs sim.
- [ ] **Step 6:** Commit — `git commit -m "g1 arena: Pink upper-body IK with legs fixed, tracked through SONIC"`

### Task 7: Physical Dex3 grasp settings, tuned on the grid (WS1.4)

**Files:**

- Modify: `examples/g1_dex3_training/arena_sonic/handover.py` (physics materials, contact offsets, solver
  iterations, as env-overridable constants)
- Modify: `examples/g1_dex3_training/arena_sonic/handover_trials.py` (`--freeze_lift_cm 10`: in replay mode, at
  `lift_tick` (bottle's lowest point >= 9 cm above the case top, before the finish blend-out starts) keep sending
  that tick's token and hands for 100 ticks, then stop. No lift by then: the trial ends as `lift_shortfall`, no
  freeze)

**Interfaces:**

- Produces: constants `FINGER_FRICTION`, `OBJECT_FRICTION` (static = dynamic), `CONTACT_OFFSET_M`, `REST_OFFSET_M`,
  `OBJECT_SOLVER_ITERS`; env overrides `DEX3_FRICTION`, `OBJ_FRICTION` for the sweep. Dex3 gains stay kp 1.5 / kd 0.1.

The hold is measured only in the frozen window: closed hand command, no table support. The step-3 finish sequence
opens the hand (1 s blend of the hand command to zero, then rest), so it is not a hold test.

- [ ] **Step 1:** Today's values on the 6 lifted grid placements with `--freeze_lift_cm 10`. Each trial writes one
      log: per tick the bottle pose, the palm pose, the hand command, `touching`, penetration, and the `lift_tick` and
      window end. Per trial: `lift_shortfall` or the window [`lift_tick`, `lift_tick` + 100]; in the window `touching`
      on every tick, `palm_slip_m`, drop (bottle falls > 3 cm), max penetration. Check before any sweep: from one log
      alone, `grasp_metrics.py` recomputes the lift tick, that the hand command stayed closed for the 100 ticks, and
      the slip. If more than 2 of the 6 are `lift_shortfall` (the teleop lift is lower than 10 cm), stop and report
      the lift heights: the target height is then a user decision.
- [ ] **Step 2:** Sweep friction (fingers, bottle) in {0.6, 0.8, 1.0, 1.2, 1.5} with contact offset 2 mm, rest offset
      0, bottle solver iterations 16/4; the same 6 placements.
- [ ] **Step 3: Choose** the lowest friction where every non-shortfall trial keeps `touching` through the frozen
      window with `palm_slip_m` <= 1 cm and penetration <= 2 mm. If only friction > 1.5 qualifies, stop and report the failure causes instead of raising
      friction further. This is a tuning result; the pass/fail gate is Task 8 on placements not used here.
- [ ] **Step 4:** Fix the chosen values as the defaults, note them with the sweep table in the design doc, commit:
      `git commit -m "g1 arena: Dex3 contact and friction settings from the grid hold sweep (WS1.4)"`

### Task 8: End-to-end acceptance on held-out placements (WS1 exit gate)

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/ws1_accept.py`

**Interfaces:**

- Consumes: `G1IK`, `env_pose_to_pelvis` (Task 6), `g1_sonic_joint` (Task 3), `HoldDetector`, `palm_pose`,
  `max_penetration_m` (Task 5), the Task 7 settings.
- Produces: `ws1_accept.py --placements 10 --seed 0 --out /eval/ws1_accept` writes per trial one `log.npz` (tick,
  `label78`, `decoded_token`, joint state, bottle pose, palm pose, `touching`, `grasped`, penetration, phase, the
  lift-command start tick, `lift_tick`, the window end tick) and a `results.jsonl`.

The grasp comes from the source: from each of the 6 lifted grid replays, the right wrist pose relative to the bottle
and the hand joints at the first `grasped` tick. Held-out placements: 10 seeded bottle positions in the grid region
(x 0.30-0.36, y -0.10 to -0.04), at least 1 cm from every grid spot; each trial uses the source grasp of the nearest
grid spot.

- [ ] **Step 1:** Per trial, all through `g1_sonic_joint`: IK pre-grasp (wrist 8 cm back along the grasp approach),
      2 s ramp from `DEFAULT`; 1.5 s to the grasp pose; close the hands to the source joints over 0.5 s; lift the
      wrist 10 cm over 1 s; move it ±2 cm sideways twice over 2 s (peak about 10 cm/s); hold 2 s; drain.
- [ ] **Step 2:** Replay one trial's recorded `label78` in token mode: the same `grasped` outcome and bottle height
      within 1 cm.
- [ ] **Step 3: Gate** (each trial recomputable from its log with `grasp_metrics.py`): `lift_tick` within 1.5 s of
      the lift-command start (else `lift_shortfall`); from `lift_tick` to the end of the hold (shake + 2 s hold),
      `touching` on every tick, `palm_slip_m` <= 1 cm and penetration <= 2 mm. Pass on >= 9/10 placements. Report
      each failure as IK (no solution), tracking (palm > 3 cm from the grasp pose), `lift_shortfall`, or grasp
      (contact lost or slip). Review two head-camera videos for jitter.
- [ ] **Step 4:** Record the result in the design doc; commit
      `git commit -m "g1 arena: WS1 acceptance (IK -> joint path -> Dex3 grasp -> lift and shake)"`
- [ ] **Step 5: Checkpoint review** of Tasks 5-8 before WS3 starts.

## Notes for WS3 (not built here)

- The joint path reaches a target as the centre frame `LOOKAHEAD` = 46 ticks (0.92 s) after the caller sends it;
  the robot may start moving earlier because the target enters the future frames at once. AutoData evaluates subtask
  signals and success on the current state. 46 ticks bounds only when the reference is drained, not when the
  physics finishes (decoder delay, tracking, the 10-tick contact window come on top). Stage 2 records both
  `reference_drained` and `physical_success` and waits for `physical_success` (with a timeout) before it counts a
  subtask boundary or success.
- AutoData's G1 action carries wrist poses; the SONIC adapter in WS3 turns them into `G1IK` -> `g1_sonic_joint`
  actions. IK state should integrate its own previous solution (not the measured joints), so SONIC tracking error
  does not feed back into the reference.
- Task 8's moving hold is short; WS3 retracts and carries objects further. If WS3 grasps fail in transport, extend
  Task 8's motion before tuning anything else.

## Execution order

Task 1 and Task 2 in parallel; Task 3 after 2; Task 4 after 3 (first judgment on the logged decoder inputs, then the
checkpoint review); Task 5 after 4; Task 6 after 3; Task 7 after 5 (Step 1 measured before the sweep); Task 8 after
6 and 7.
