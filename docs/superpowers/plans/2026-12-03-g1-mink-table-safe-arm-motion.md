# G1 Table-Safe Arm Motion (mink) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A mink-based planner, a workstation plan service, an init-pose maker, and streamer integration. Together they move the G1 arms and hands slowly and table-safely: stance → initial pose at the session start, trial end → initial pose between trials, and initial pose → stance at the end. Every motion is verified, or else it is refused.

**Architecture:**
- `arm_motion_planner.py`: validate the request, find a mink path, re-time it, verify it densely (arms and hands of every sample), encode it to SONIC tokens. Top-level imports are numpy and the standard library only. mujoco, mink and the `sonic_*` modules are imported inside functions, so the PC2 streamer can import `state_problems`, `Limits`, `TableBox` and `Takeover`.
- `arm_motion_service.py`: serves the planner over ZMQ REQ/REP on the workstation. It also has the `PlanClient` the PC2 streamer uses. The client imports only numpy, zmq and msgpack.
- `SonicBackend` in `stream_backends.py`: plays only verified motions. The main thread sends, except inside `holding()` during an RPC. A failure goes back to an operator gate inside the same step.
- Checks:
  - offline: `sonic_table_startup.py session` drives the real `SonicBackend` with a lockstep decoder+physics publisher;
  - NVIDIA's deploy in MuJoCo: `sonic_official_sim_host.py`, multi-trial without objects.

**Tech Stack:** Python 3.12 (workstation, uv), mink 1.4.0 + daqp 0.11.2, MuJoCo 4.1.0, onnxruntime (SONIC encoder/decoder), pyzmq + msgpack, unittest/pytest. Sim deploy: `jihun/sonic-vla-sim:startupfix-20260907` on h100_174 GPU 4; plan service there in a separate `python:3.12-slim` CPU container.

**Spec:** `docs/superpowers/specs/2026-12-03-g1-mink-table-safe-arm-motion-design.md` (rev 4 + 12-04 updates)

## Global Constraints

- No installs on the H100 hosts or on PC2. Containers on the H100 hosts take extra packages through `pip install --target` into a **mounted host folder**. On the workstation, use `uv run --no-project --with ...`. PC2 stays as it is.
- Workstation test command, called `$UVT` below:
  `GEAR_ROOT=$HOME/work/GR00T-WholeBodyControl env -u PYTHONPATH uv run --no-project --python 3.12 --with mink==1.4.0 --with mujoco==4.1.0 --with daqp==0.11.2 --with onnxruntime --with pyarrow --with pyyaml --with pyzmq --with msgpack --with pytest python -m pytest -q --noconftest` (ROS PYTHONPATH breaks pytest; the root conftest imports lerobot)
- Tests live in `tests/datasets/test_g1_dex3_<module>.py`, in the existing style: `sys.path.insert` of `examples/g1_dex3_training`, unittest classes. Planner tests start with `pytest.importorskip("mink")` and skip if `$GEAR_ROOT` has no `scene_43dof.xml`. Client and backend tests need no mink.
- Motor order: `body_q` has 29 values; legs = `body_q[0:12]`, waist = `body_q[12:15]`, arms = `body_q[15:29]` (left 7, then right 7). Hands: 14 Dex3 values, left 7 then right 7, in the streamer's command order. Measured `left_hand_q`/`right_hand_q` are already in command order (as `stream_backends.observation_state` uses them: right hand through `RIGHT_ORDER`); command slot i drives model joint `sonic_targets.ACTION_NAMES[14+i]`.
- Take-over frame: fixed at the POSE switch. Origin on the floor under the pelvis, x forward along the pelvis yaw at that moment, z up. Table = box: `near_x`, `top_z`, `y`, `width`, `depth`, `thickness` (metres). `TableBox.from_gap(gap, top_z=0.80)` gives `near_x = 0.08 + gap` (`sonic_table_startup.TORSO_FRONT_X`).
- Motion kinds: `startup`, `return`, `descent` = arm path, hands fixed at the held hand command (Task 7c: startup and descent also close/open the hands in a hands-only segment with the arms held). `hands` = hand path, arms held, token not re-encoded. Never both at once.
- Defaults from the spec:

  | Setting | Value |
  |---|---|
  | margin | 0.08 m (user 12-04; was 0.03 m); supported gap ≥ 0.20 m; init palms ≥ 0.95 m for an 0.80 m top (fist checked too, 12-10) |
  | start clearance (per geom, R15) | < 0.005 m refuse; below the margin a geom may never drop under its running maximum − 0.0005 m until it reaches the margin; at or above it, it must stay ≥ the margin; a "hands" path may drop 0.01 m under min(running max, margin) and is always allowed at ≥ 0.05 m (`Limits.hand_table_tol`, `Limits.hand_floor`, `hand_rule`; user 12-10, 12-11) |
  | plan mode | sim-only (`--gate-dir` required) until the real-robot exit policy is decided (whole-branch review 12-04) |
  | self-collision (per pair, R14) | every arm/hand–body and left–right pair ≥ 0.01 m, except the explicit `ALLOWED_BODY_PAIRS` (adjacent hulls overlapping at the known poses, each with its own floor) |
  | request limits (R16) | validated first; real, finite, positive, 0 < start_min ≤ margin; only equal to or stricter than the server defaults |
  | speed / acceleration caps | 1.0 rad/s / 4.0 rad/s² |
  | maximum state age | 0.2 s (streamer's monotonic clock) |
  | maximum tilt | 5° (user 12-11; was 3°: NVIDIA's planner stance stands at up to 3.6°) |
  | waist tolerance vs nominal | 0.2 rad (user 12-11; was 0.1: NVIDIA's planner stance 0.14–0.155); legs: sanity 0.6 rad (streamer; 12-11, was 0.5) + feet-planted check ≤ 4 cm / 8° vs take-over (service; 4 cm user 12-10), user 12-04, 8° user 12-09 |
  | yaw since take-over | 15° (user 12-04; was 5°) |
  | hands settled (measured vs command) | 0.1 rad |
  | change on arrival → re-plan | any arm, hand, waist or leg joint 0.05 rad; tilt 1° |
  | re-plan tries | 3 |
  | planning wall-time cap | 6 s (12-10; was 2 s) |
  | start and end holds | ≥ 1.0 s |
  | blend into an arm path | 0.5 s |
  | hand path duration | ≥ 1.0 s |
  | dense check | 200 Hz and ≤ 5 mm hand/fingertip travel |
  | RPC timeout | 40 s (gate: fixed passes, backstop 37 s from the start of planning) |
  | sender gap | ≤ 30 ms, one sender at a time |
  | path rate | 30 Hz |

- Pass criteria (whole session, initial values): no table contact; reached clearance ≥ 1.5 cm (arms, hands, fingers); 8 foot contacts and feet moved ≤ 4 cm (user 12-10); tilt < 5°; reached arm joint speed over 0.1 s windows ≤ 1.5 rad/s; at each token boundary the reached-arm change over 0.2 s after the switch is within 0.05 rad of the commanded change; at the end of each hold the reached arms are within 0.10 rad of the goal.
- 2 rad/s descent is only an offline candidate. No code path raises the speed at run time.
- Never send a partial or unverified motion. With `--plan-server`, never run `finish()`'s 1 s blend to the rest pose, the `--ready-pose` paths or the table path reverse.
- Plan service port: 5591.
- The real-robot exit policy is open. The second-Ctrl-C forced exit is checked in the sim only. No robot run until the user decides the policy from Task 8's send-cut table.

> Task texts below are kept as written when each task ran; later rulings and user decisions in Global Constraints,
> the spec and the SDD ledger supersede their numbers (e.g. Task 1's `Limits` defaults: margin 0.08, leg_tol 0.5,
> takeover_yaw_deg 15, feet_tol 0.02 m / 8° (12-09); `--descent-speed` in Task 7 is not implemented).

## Review Focus

1. **Right Dex3 order.** A wrong order for the measured right hand puts the fingers in the wrong place for the clearance check. Test in Task 1.
2. **Slow sag while waiting.** "Moved" is judged against the request's state, not the previous message. Test in Task 6.
3. **`g1_debug` stops during the RPC.** The newest state equals the request state, so the change is 0, but its local age is over 0.2 s → no play, operator gate. Test in Task 6.
4. **Table entered in cm** (`near_x=18`). Refused by bounds (`near_x` in [0.05, 0.6], `top_z` in [0.4, 1.2]). Test in Task 1.
5. **Plan service restarted between trials.** The next request reconnects and succeeds. Test in Task 4.

---

### Task 1: Planner types, scene and validation

**Files:**
- Create: `examples/g1_dex3_training/arm_motion_planner.py`
- Test: `tests/datasets/test_g1_dex3_arm_motion_planner.py`

**Interfaces:**
- Produces (numpy-only part, importable without mujoco):
  - `@dataclass TableBox(near_x, top_z, y=0.0, width=1.6, depth=0.8, thickness=0.03)`, with `from_gap(gap, top_z=0.80)`.
  - `@dataclass Takeover(legs: [12], yaw: float)`, with `from_msg(msg) -> Takeover` (legs from `body_q[0:12]`, yaw from `base_quat`).
  - `@dataclass Limits(margin=0.03, start_min=0.005, body_min=0.01, v_max=1.0, a_max=4.0, max_age_s=0.2, max_tilt_deg=3.0, waist_tol=0.1, leg_tol=0.15, takeover_leg_tol=0.1, takeover_yaw_deg=5.0, hands_settled=0.1, wall_s=2.0, hold_s=1.0, hand_path_s=1.0)`.
  - `@dataclass RobotState(body_q [29], hands_meas [14] (command order), hands_cmd [14], base_quat [4] wxyz, age_s: float)`, with `from_msg(msg: dict, hands_cmd, age_s)`.
  - `tilt_deg(base_quat) -> float`, `yaw_deg(base_quat) -> float`.
  - `state_problems(state: RobotState, limits: Limits, takeover: Takeover) -> list[str]`. Reasons: `"stale"`, `"finite"`, `"tilt"`, `"waist"`, `"leg"`, `"moved since take-over: re-measure the table and restart"`, `"hands not settled"`.
  - `@dataclass PlanRequest(request_id: int, kind: Literal["startup","return","descent","hands"], state: RobotState, goal: [14], table: TableBox, takeover: Takeover, limits: Limits)`. `goal` = arms for arm kinds, hands for `hands`.
  - `class Refused(Exception)` with `.reason: str`.
- Produces (mujoco part):
  - `class Scene`:
    - `Scene(table: TableBox)`: `scene_43dof.xml` plus a `table_top` box geom via `MjSpec`.
    - `.set_state(state, takeover: Takeover) -> np.ndarray`: full qpos. Pelvis height from sole forward kinematics, roll and pitch from `base_quat`, yaw = `yaw_deg(base_quat) − takeover.yaw` (the table stays fixed, the robot turns), pelvis x, y = 0, hand joints from `hands_cmd`.
    - `.arm_qadr`, `.hand_qadr`: 14 qpos addresses each, command order.
    - `.clearances(qpos) -> (table_min, body_min, arm_arm_min)`, `mj_geomDistance` over the `sonic_table_startup.Clearance` arm/body sets plus all hand and finger geoms.
  - `validate(req: PlanRequest, scene: Scene) -> None`: `state_problems` → table bounds → joint limits → start rule → goal clearance. Raises `Refused`.

- [ ] **Step 1: Write failing tests**
  - `test_refuses_stale_state`: `age_s=0.3` → reason contains `"stale"`.
  - `test_refuses_tilt`: `base_quat` for 4° pitch → `"tilt"`.
  - `test_refuses_waist_and_leg_out_of_range`: waist motor 12 at +0.2 → `"waist"`; motor 3 at nominal + 0.2 → `"leg"`.
  - `test_refuses_moved_since_takeover`: legs = take-over legs + 0.12 on motor 3 → `"moved since take-over"`; yaw 6° from take-over → same.
  - `test_refuses_hands_not_settled`: `hands_meas = hands_cmd + 0.2` on one joint → `"hands not settled"`.
  - `test_refuses_nonfinite`: NaN in `body_q` → `"finite"`.
  - `test_refuses_table_units`: `TableBox(near_x=18, top_z=80)` → `"table"`.
  - `test_refuses_goal_inside_margin`: goal = NVIDIA-standing-like arms at `from_gap(0.05)` → `"goal clearance"`.
  - `test_start_clearance_three_cases`: start table clearance 0.003 → `"start clearance"`; 0.015 → no refusal from `validate`; 0.04 → no refusal.
  - `test_nominal_state_frame`: `set_state` of `DEFAULT` with take-over yaw = current yaw → sole min z within 1 mm of 0, pelvis yaw 0.
  - `test_yaw_since_takeover_turns_robot_not_table`: current yaw = take-over yaw + 4° → `state_problems` is empty; the pelvis yaw in qpos is 4°; a palm site's xy equals the 0° xy rotated by 4° about z (1e-6); with a goal near the table, the table clearance differs from the 0° case; the `table_top` geom pose is the same in both.
  - `test_hand_order_maps_like_streamer`: a right-hand vector with distinct values lands in the model's right-hand joints in `OFFICIAL_HAND_ORDER`.
  - `test_numpy_only_import`: in a subprocess with `sys.modules["mujoco"] = None` and `sys.modules["mink"] = None`, `import arm_motion_planner` and `state_problems` work.
- [ ] **Step 2: Run** `$UVT tests/datasets/test_g1_dex3_arm_motion_planner.py`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement the interfaces above.** Nominal = `sonic_roundtrip_audit.DEFAULT`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(g1-dex3): arm motion planner types, scene and validation`

### Task 2: mink geometric path with via-points

**Files:**
- Modify: `examples/g1_dex3_training/arm_motion_planner.py`
- Test: `tests/datasets/test_g1_dex3_arm_motion_planner.py`

**Interfaces:**
- Consumes: Task 1.
- Produces: `solve_path(scene: Scene, q0: np.ndarray, goal_arms: np.ndarray, limits: Limits, vias: bool = True) -> np.ndarray[K, nq]`. Full-qpos samples from IK integration, or `Refused` (`"solver"`, `"stalled"`, `"timeout"`).

- [ ] **Step 1: Write failing tests**
  - `test_stance_to_raised_goal_clears_table`: state = `DEFAULT` with arms `sonic_table_startup.STANCE_ARMS`, hands 0, gap 0.10, goal = `UNITREE_INIT_ARMS` (constant in the test, recorded from `sonic_table_startup.initial_pose`). K > 1; every sample: table ≥ 0.03 − 1e-3, body ≥ 0.01; last sample's arms within 0.02 rad of the goal.
  - `test_non_arm_dofs_exactly_frozen`: every non-arm qpos entry (hands included) equals `q0` (`atol=1e-9`).
  - `test_stall_without_vias_refuses`: `vias=False`, gap 0.05 → `Refused("stalled")` or success with clearance held; never a clearance violation.
  - `test_timeout`: `Limits(wall_s=1e-4)` → `Refused("timeout")`.
- [ ] **Step 2: Run** `$UVT tests/datasets/test_g1_dex3_arm_motion_planner.py -k "path or frozen or stall or timeout"`. Expected: FAIL.
- [ ] **Step 3: Implement `solve_path`.**
  - Setup: `mink.Configuration(scene.model, q0)`; `PostureTask(cost=1.0)` to `q0` with the arms set to the goal; `DofFreezingTask` over every dof outside the 14 arm dofs; `ConfigurationLimit`, `VelocityLimit` (arms at `v_max`), `CollisionAvoidanceLimit` (arm+hand+finger geoms vs `table_top`, each arm vs body geoms, left vs right arm; `minimum_distance_from_collisions=margin`, `collision_detection_distance=margin+0.05`); `solve_ik(..., dt=1/200, solver="daqp")`.
  - Stop: arms within 0.01 rad → done; no 0.002 rad progress over 100 steps → stall; wall time over `wall_s` → timeout.
  - On a stall with `vias=True`, try in order (the first set that reaches the goal wins; all fail → `Refused("stalled")`):
    1. Palm `FrameTask` per hand (position only; check the palm body names in the XML), target `x = near_x − 0.10`, `y = ±0.35`, `z ∈ (top_z + margin + 0.05, top_z + margin + 0.15)`.
    2. Then `x = near_x + 0.05` at the same y and z.
    3. Then posture to the goal again.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(g1-dex3): mink path search with frozen body and table via-points`

### Task 3: Re-timing, dense verification of arms and hands, encoding, `plan()`

**Files:**
- Modify: `examples/g1_dex3_training/arm_motion_planner.py`
- Test: `tests/datasets/test_g1_dex3_arm_motion_planner.py`

**Interfaces:**
- Consumes: Tasks 1–2; `sonic_targets.build_encoder_inputs`, `SonicEncoder`, `load_joint_limits`; `sonic_roundtrip_audit.MODEL`, `CONVERTER_XML`.
- Produces:
  - `retime(path: [K,J], v_max, a_max, hold_s, fps=30, min_s=0.0) -> [N,J]`: holds ≥ `hold_s` at both ends; total motion time ≥ `min_s`. Used for arms (J=14) and hands (J=14).
  - `verify(scene, q0, arms_t: [N,14], hands_t: [N,14], limits, fps=30) -> dict` with `min_table`, `min_body`, `min_arm_arm`, `max_speed`, `max_acc`, `n_checked`. Raises `Refused("verify: ...")`. It checks the configuration with both `arms_t` and `hands_t` at every dense sample.
  - `@dataclass PlanResult(request_id, ok: bool, reason: str, arms [N,14], hands [N,14], tokens [N,64] (shape (0,64) for `hands`), fps: float, stats: dict)`.
  - `plan(req: PlanRequest, encoder=None) -> PlanResult`: never raises. A refusal gives `ok=False` and empty arrays.

- [ ] **Step 1: Write failing tests**
  - `test_retime_caps_speed_and_acc`: random smooth path → `max |Δq|·fps ≤ v_max + 1e-6`; finite-difference acceleration ≤ `a_max·1.05`; first and last `hold_s·fps` rows constant; `min_s=1.0` on a tiny move → motion part ≥ 30 rows.
  - `test_verify_catches_table_crossing`: straight joint interpolation from stance to a goal over the table at gap 0.05 → `Refused`, reason starts with `"verify"`.
  - `test_verify_checks_hands_of_every_sample`: arms fixed with a palm 2–4 cm over the top; `hands_t` open everywhere except the middle rows, set to a finger configuration that touches the table (the test searches the finger joint ranges for one and asserts it found one). Open-only `hands_t` → passes; with the middle rows → `Refused("verify ...")`.
  - `test_plan_arm_ok_end_to_end`: Task 2's case at gap 0.15 → `ok`; `tokens.shape == (N, 64)`; `hands` rows all equal `hands_cmd`; `stats["min_table"] ≥ 0.03 − 1e-3`; `stats["max_speed"] ≤ 1.0 + 1e-6`; first and last 30 arm rows constant.
  - `test_plan_hands_path`: `kind="hands"`, arms at the initial pose of gap 0.15, `hands_cmd` closed-ish (0.5) → goal 0 → `ok`; `tokens.shape == (0, 64)`; arms rows constant; `hands[0] == hands_cmd`, `hands[-1] == 0`; motion ≥ 1 s; `stats["n_checked"] ≥ 200`.
  - `test_plan_refusal_is_result_not_exception`: stale state → `ok=False`, reason contains `"stale"`, `arms.size == 0`.
- [ ] **Step 2: Run** `$UVT tests/datasets/test_g1_dex3_arm_motion_planner.py`. Expected: new tests FAIL.
- [ ] **Step 3: Implement.**
  - `retime`: arc-length resample with the max-joint norm; trapezoidal profile on s with `v_max`, `a_max`, stretched to `min_s` if shorter; sample at `fps`; if the sampled acceleration is over the cap, scale v and a by 0.8, at most 3 times, then `Refused("retime")`.
  - `verify`: interpolate both `arms_t` and `hands_t` at 200 Hz; subdivide wherever any hand or fingertip site moves > 5 mm. Clearances against margin with the start rule (below `margin` at the start: never below its start value − 1 mm and never below `start_min` until it first reaches `margin`). Also joint limits, speed and acceleration caps.
  - `plan`:
    - arm kinds: `validate` → `solve_path` → `retime` (arms) → hands = `hands_cmd` repeated → `verify` → encode `np.c_[arms, hands]` with `build_encoder_inputs(..., arm_speed_limit=None, hand_speed_limit=None, fps=30)` and `SonicEncoder(MODEL/"model_encoder.onnx", MODEL/"observation_config.yaml")`.
    - `hands`: `validate` → straight interpolation `hands_cmd → goal` → `retime(min_s=hand_path_s)` → arms = measured arms repeated → `verify` → no encoding.
    - Catch `Refused` into the result.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(g1-dex3): re-timing, dense arm+hand verification, encoding, hand paths`

### Task 3b: Bidirectional solve and shortcut smoothing (ruling R17)

**Files:**
- Modify: `examples/g1_dex3_training/arm_motion_planner.py` (`solve_path`, `plan`)
- Test: `tests/datasets/test_g1_dex3_arm_motion_planner.py`

**Interfaces:**
- Consumes: Tasks 1–3 (`solve_path`, `table_rule_violation`, per-pair self-collision, `verify`, `plan`).
- Produces: same signatures. `solve_path` may return a reversed backward solve; `PlanResult.stats` gains `"direction"` (`"forward"`/`"backward"`) and `"path_rad"` (joint-space length, max-joint norm).

- [ ] **Step 1: Write failing tests**
  - `test_descent_init_to_stance_plans`: `plan(kind="descent")` from `UNITREE_INIT_ARMS` to `STANCE_ARMS` at gaps 0.10 and 0.15 → `ok`, every Task 3 verify criterion holds.
  - `test_startup_path_not_wiggly`: gap 0.10 and 0.15 startup → `stats["path_rad"] ≤ 2.0 × ` the straight max-joint distance between start and goal, and motion time ≤ 8 s.
  - `test_backward_solve_respects_start_rule`: a backward solve whose reversed path would break R15 at the start is refused, not returned.
- [ ] **Step 2: Run** `$UVT tests/datasets/test_g1_dex3_arm_motion_planner.py`. Expected: new tests FAIL.
- [ ] **Step 3: Implement.**
  - On a stall of every forward attempt (plain + via sets), solve from the goal to the start with the same limits and via sets, reverse the samples. Both directions share the wall cap.
  - Shortcut smoothing after a solve, inside the wall cap: repeatedly pick two samples, try the straight joint segment between them, densely check it (per-geom table rule at `margin + SOLVER_PAD`, per-pair self rule, joint limits), keep it only if it passes. Stop at the wall cap or after a fixed number of tries. The full `verify` still runs on the timed result.
- [ ] **Step 4: Run** the test file. Expected: PASS. Report path_rad, motion time and plan() time for startup (0.10, 0.15), descent (0.10, 0.15) and return.
- [ ] **Step 5: Commit** `feat(g1-dex3): bidirectional mink solve and verified shortcut smoothing`

### Task 4: Plan service and client

**Files:**
- Create: `examples/g1_dex3_training/arm_motion_service.py`
- Test: `tests/datasets/test_g1_dex3_arm_motion_service.py` (client tests need no mink)

**Interfaces:**
- Consumes: `arm_motion_planner.plan`, `PlanRequest`, `PlanResult` (imported only inside `serve()`).
- Produces:
  - Protocol (msgpack; arrays as `{"b": bytes, "shape": [...]}` float32):
    - `{"op":"plan","request_id":int,"kind":str,"state":{body_q,hands_meas,hands_cmd,base_quat,age_s},"goal","table":{...},"takeover":{legs,yaw},"limits":{...}}` → `{"request_id","ok","reason","arms","hands","tokens","fps","stats"}`.
    - `{"op":"ping"}` → `{"ok":true}`.
  - `serve(port: int = 5591)`: CLI `python arm_motion_service.py --port 5591`. Loads the encoder once; every request gets an answer (errors become `ok=False`).
  - `class PlanClient(addr: str, timeout_s: float = 3.0)`, `.plan(**request_fields) -> dict | None`:
    - `None` on a timeout, then the socket is closed and recreated (as `PolicyClient._ask`);
    - a reply with a different `request_id` is dropped; the client keeps waiting until the deadline.
- [ ] **Step 1: Write failing tests** with an in-process REP thread as the fake server:
  - `test_roundtrip_arrays`: shape and dtype survive.
  - `test_timeout_returns_none_and_recreates_socket`: server sleeps 0.5 s, `timeout_s=0.1` → `None`; the next call to a prompt server returns that call's reply, never the late one.
  - `test_mismatched_request_id_dropped`: server replies with `request_id+1` → `None` at the deadline.
  - `test_reconnect_after_server_restart`: stop the fake server, start it on the same port, call again → reply.
- [ ] **Step 2: Run** `uv run --no-project --python 3.12 --with pyzmq --with msgpack --with numpy --with pytest python -m pytest -q tests/datasets/test_g1_dex3_arm_motion_service.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** Top-level imports: numpy, zmq, msgpack only.
- [ ] **Step 4: Run** the same command. Expected: PASS. Then start the real service in `$UVT`'s environment (`... python examples/g1_dex3_training/arm_motion_service.py --port 5591`) and send one `startup` plan (`DEFAULT` + stance arms, gap 0.15) and one `hands` plan → both `ok` within 3 s.
- [ ] **Step 5: Commit** `feat(g1-dex3): workstation arm motion plan service and client`

### Task 5: `make_init_pose.py` and `sonic_table_startup.py plan` on the planner

**Files:**
- Create: `examples/g1_dex3_training/make_init_pose.py`
- Modify: `examples/g1_dex3_training/sonic_table_startup.py` (`plan()`, CLI; remove `plan_arm`, `path_ok`, `segment` if unused)
- Test: `tests/datasets/test_g1_dex3_make_init_pose.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `solve_init_pose(table: TableBox, left_xyz, right_xyz, hands: [14], limits) -> (arms [14], err_m: float)`: mink IK with the same collision limits.
  - CLI: `make_init_pose.py OUT.npz --gap G --top-z Z --left X Y Z --right X Y Z [--hands-from READY.npz] [--from-ready READY.npz]`. Writes `arms`, `hands`, `meta` (json: source, table, IK error, clearances) and `OUT.png` (a MuJoCo render with the table, OSMesa or EGL). `--from-ready` takes the measured arms and hands of a `make_ready_pose.py` file.
  - `load_init_pose(path) -> (arms [14], hands [14])`: numpy only (mink and the planner are imported inside the other functions).
  - `sonic_table_startup.py plan --init-pose INIT.npz --gap G` writes the same `.npz` keys as today (`arms, hands, tokens, rev_arms, rev_hands, rev_tokens, meta`) from `plan(kind="startup")` and `plan(kind="descent")` with a nominal state (`DEFAULT` + `STANCE_ARMS`, hands 0). Hands are constant in both, as in every arm path.
- [ ] **Step 1: Write failing tests**
  - `test_init_pose_reaches_targets`: targets 5 cm above the top at gap 0.15 → `err_m ≤ 0.01`, table clearance ≥ 0.03 with the given hands.
  - `test_init_pose_refuses_target_in_table`: a target 2 cm under the top → `Refused`.
  - `test_load_init_pose_roundtrip`.
- [ ] **Step 2: Run** `$UVT tests/datasets/test_g1_dex3_make_init_pose.py`. Expected: FAIL.
- [ ] **Step 3: Implement** both files.
- [ ] **Step 4: Run** the tests. Expected: PASS. Then make `init_gap15.npz` (`--gap 0.15 --top-z 0.80 --left 0.30 0.20 0.88 --right 0.30 -0.20 0.88`), run `plan --init-pose` and the existing `check --gaps 0.10 0.15 0.20`. Expected: no table contacts, reached clearance ≥ 1.5 cm. Open the PNG: hands above the table.
- [ ] **Step 5: Commit** `feat(g1-dex3): init poses made in MuJoCo; table startup planned with mink`

### Task 5b: Closed-loop gate and correction (user decision 2026-12-04)

**Files:**
- Create: `examples/g1_dex3_training/closed_loop_gate.py` (decoder+physics simulation of one segment, correction passes, gate)
- Modify: `examples/g1_dex3_training/arm_motion_planner.py` (`PlanRequest.held_token [64]`, `plan(..., gate=...)` hook), `arm_motion_service.py` (protocol field `held_token`, gate on by default, `--no-gate` for offline comparison only), `sonic_table_startup.py plan` (uses the gate)
- Test: `tests/datasets/test_g1_dex3_closed_loop_gate.py`

**Interfaces:**
- Consumes: Tasks 1–5; `sonic_table_startup` `Robot`, `Decoder`, `with_table`, `Clearance` and the `check` code (reuse; do not write a second simulator).
- Produces:
  - `simulate(req, tokens, hands, hold_s=2.0) -> Reached` with per-tick reached arms, hands, per-geom table distances, self-pair distances, foot contacts, foot travel, tilt.
  - `gate_problems(reached, limits) -> list[str]` (spec "Closed-loop gate", step 3; no tolerance beyond those numbers).
  - `close_loop(req, result, passes=3) -> PlanResult`: correction passes (arm kinds only; `hands` segments are simulated and gated, not corrected), then one half-speed retry, then refusal with the reached numbers. `stats` gains `reached_min_table`, `reached_max_speed`, `passes`, `half_speed`.
- [ ] **Step 1: Write failing tests**
  - `test_simulate_matches_check`: the same tokens give the same reached clearances as `sonic_table_startup.check` (same harness, ≤ 1 mm).
  - `test_gate_refuses_reached_contact`: the Task 5 MuJoCo init pose at gap 0.15 without correction → refused, reason names the geom and the reached cm.
  - `test_correction_reduces_hold_offset`: after the passes, the end-hold arm error is smaller than before (max joint), for the gap 0.15 startup.
  - `test_gated_startup_and_descent`: gaps 0.15 and 0.20 with an init pose that `make_init_pose` accepts → `ok` and every gate criterion holds, or a refusal whose reason lists the failing criterion. Report which.
  - `test_service_gate_and_held_token`: the service refuses a request without `held_token`; with it, the reply's stats carry the reached numbers.
- [ ] **Step 2: Run** `$UVT tests/datasets/test_g1_dex3_closed_loop_gate.py`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the tests and `sonic_table_startup.py check --gaps 0.10 0.15 0.20` on gated plans. Report per gap: pass/refused, reached min clearance, passes used, half speed used, plan time.
- [ ] **Step 5: Commit** `feat(g1-dex3): closed-loop decoder gate and arm offset correction for planned paths`

### Task 6: Streamer integration

**Files:**
- Modify: `examples/g1_dex3_training/stream_backends.py` (`SonicBackend`)
- Modify: `examples/g1_dex3_training/sonic_policy_streamer.py` (CLI; call sites at lines ~1077–1090, 1187, 1190–1197, 1255–1265)
- Test: `tests/datasets/test_g1_dex3_planned_motion_backend.py` (no mink; fake publisher, state, client and Enter)

**Interfaces:**
- Consumes: `arm_motion_service.PlanClient`; `arm_motion_planner.state_problems`, `Limits`, `TableBox`, `Takeover`, `RobotState` (numpy part); `make_init_pose.load_init_pose`.
- Produces:
  - CLI: `--plan-server tcp://WS:5591`, `--init-pose INIT.npz`, `--table NEAR_X,TOP_Z[,Y,WIDTH,DEPTH]` (metres). Required together; exclude `--startup-tokens`, `--ready-pose`, `--start planner`; need `--backend sonic`.
  - `SonicBackend.init: tuple | None` (arms, hands from `--init-pose`), `.takeover: Takeover | None`.
  - **Sender rule:** the main thread sends tick by tick, except inside `holding()`, where only its thread sends the command last sent at entry. `holding()` is entered only around an RPC.
  - `SonicBackend.plan_motion(kind: str, goal: np.ndarray) -> None`. Loop:
    1. `state.latest()`; local check: `state.age() ≤ 0.2` and `state_problems(...)`. A problem → step 6.
    2. Snapshot the state. `with self.holding():` run `PlanClient.plan` on a worker thread and wait for it.
    3. `None` or `ok=False` → step 6 with the reason.
    4. On arrival: `state.latest()`; fresh local age ≤ 0.2 s (the request's `age_s` is not reused), `state_problems` again, change vs the snapshot (arm, hand, waist, leg joints 0.05 rad; tilt 1°). Stale or invalid → step 6. Changed → back to 1, at most 3 plans per gate; then step 6.
    5. Play on the main thread and return:
       - arm kinds: `_blend_to(tokens[0], hands_cmd, n=25)`, then `_play(tokens, hands)`; `rest_token`, `rest_hands` = last row;
       - `hands`: the held token with the hand rows, 30 → 50 Hz; then send the held command each tick until the measured hands are within 0.1 rad of the goal (≤ 2 s; else step 6, "hands did not settle"); `rest_hands` = goal.
    6. `say(reason)`; `hold_for_operator("... Enter = retry, Ctrl-C = stop")`. Enter → back to 1. Ctrl-C → `raise KeyboardInterrupt`.
  - `SonicBackend.to_init()`: `plan_motion("hands", 0)` → `plan_motion("return" or "startup", init arms)` → if init hands ≠ 0: `plan_motion("hands", init hands)`; `at_ready = True`.
  - `SonicBackend.descend()`: `hold_for_operator("Enter = plan the descent")` → `plan_motion("hands", 0)` → `plan_motion("descent", stance arms recorded at take-over)` → the existing hand-back part of `finish()` (planner blend, PLANNER command).
    - A `KeyboardInterrupt` anywhere inside `descend()` is a forced exit (sim-checked only; the real-robot exit policy waits for Task 8's send-cut results): `say("[streamer] forced exit: streamer stopped sending; what the deploy does next needs a separate check")`, set `self.pose = False`, re-raise. No stop and no PLANNER command.
  - `--debug-cut PHASE:MODE` (sim only; refused unless `--gate-dir` is set): when PHASE (a backend phase name) has run for 25 ticks, cut the stream. MODE `exit` = close the sockets and exit normally; `kill` = `os.kill(os.getpid(), SIGKILL)`; `drop` = close the PUB socket and keep the process alive without sending.
  - Plan-mode wiring:
    - `take_over`: POSE switch on the planner token (as `--start planner`); record `takeover` and `stance`; `to_init()` with `"startup"`.
    - `finish(to_ready=True)`: `hold_for_operator()` (Enter; Ctrl-C → `KeyboardInterrupt`) → `to_init()` with `"return"`.
    - `finish()` (session end and the error cleanup in `run_episode_or_hand_back` and the trials loop): `descend()`. Plan mode never reaches the old blend/ready/reverse code.
    - Streamer call sites: the "stay between trials" checks become `ready is not None or init is not None`; `raise_to_ready` is skipped when `init` is set (take-over already went there).
- [ ] **Step 1: Write failing tests.** Fakes: `FakePub` records (time, thread id, phase, token, hands) and flags any overlapping `send`; `FakeState` with scripted messages and an `age()` that grows when no new message comes; `FakeClient` with scripted replies and delays; Enter patched through `stream_backends.enter_pressed`.
  - `test_single_sender_and_no_gaps`: a full `finish(to_ready=True)` with every RPC taking 0.3 s → no overlapping sends; every gap ≤ 30 ms from the first gate to the last path row.
  - `test_refusal_goes_back_to_gate_and_keeps_sending`: first reply `ok=False`, Enter after 0.5 s, second reply ok → messages continue through the gate with the held token, two RPCs, then the path plays.
  - `test_timeout_not_played`: `None` → no path token, gate.
  - `test_stale_on_arrival_refused`: `FakeState` sends nothing during the RPC → age 0.3 s on arrival → no path token, gate with `"stale"`.
  - `test_replans_when_arm_moved_vs_request_state`: drift 0.02 rad per message over 4 messages (0.08 vs the snapshot) → a second plan call; 0.04 total → one call.
  - `test_replans_when_body_changed`: arms unchanged, one leg joint +0.08 or tilt +2° vs the snapshot → a second plan call.
  - `test_moved_since_takeover_refused_locally`: legs 0.12 from take-over → no RPC, gate with `"re-measure"`.
  - `test_trial_end_order`: Enter → `hands` request (goal 0, held hands closed) → hand rows sent with the arm token constant → measured hands open → `return` request with `hands_cmd` = 0 → blend + path rows → `hands` request to the init hands (when non-zero).
  - `test_ctrl_c_during_rpc`: the wait raises `KeyboardInterrupt` → the holding thread is joined, no path token, the exception propagates.
  - `test_cleanup_never_uses_unverified_moves`: Ctrl-C at a retry gate in `finish(to_ready=True)`, then `finish()` with Enter → no phase in `{"blend out", "to ready", "lower", "table shutdown", "hold rest"}` is ever sent; the cleanup starts at a gate, requests `hands` then `descent`, then the hand-back blend.
  - `test_second_ctrl_c_in_cleanup_stops_sending`: Ctrl-C at the descent gate → no message and no command after it; the printed text contains `"stopped sending"` and does not claim what the deploy holds; `KeyboardInterrupt` propagates.
  - `test_debug_cut_modes`: with a fake PUB, `drop` closes it and sends nothing more while the process stays; `exit` raises `SystemExit` after closing; `kill` calls a patched `os.kill` with `SIGKILL`; without `--gate-dir` the flag is a parser error.
  - `test_cli_exclusions`: `--plan-server` with `--ready-pose` → parser error; `--plan-server` without `--table` → parser error.
- [ ] **Step 2: Run** `uv run --no-project --python 3.12 --with pyzmq --with msgpack --with numpy --with pytest python -m pytest -q tests/datasets/test_g1_dex3_planned_motion_backend.py`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** it and the existing streamer tests (`tests/datasets/test_g1_dex3_eval_trials.py`, `test_g1_dex3_sonic_token_stream.py`). Expected: PASS.
- [ ] **Step 5: Commit** `feat(g1-dex3): streamer plays only verified motions; one sender; plan-mode cleanup`

### Task 7: Offline whole-session check on the real backend

**Files:**
- Modify: `examples/g1_dex3_training/sonic_table_startup.py` (new subcommand `session`)

**Interfaces:**
- Consumes: Tasks 3–6; existing `Robot`, `Decoder`, `startup_hang`, `with_table`, `Clearance`.
- Produces: `sonic_table_startup.py session --init-pose INIT.npz --gaps 0.05 0.10 0.15 0.20 --trials 3 [--end-poses END.npz] [--descent-speed 1.0|2.0] [--record DIR]`. Prints JSON per gap: phases (from the backend's phase names) with min clearance, contact ticks, min foot contacts, foot travel, max tilt, max reached arm speed, boundary errors, hold-end errors, and `pass` per criterion.

- [ ] **Step 1: Implement `session`.** It runs the real `SonicBackend` in plan mode:
  - `LockstepPub`: `send(pose_message)` decodes one token and steps physics one 50 Hz tick; `command_message(planner=True)` switches to the planner stance token. It records every tick.
  - `SimState`: `latest()` returns a `g1_debug`-like dict from the sim (`body_q`, `left_hand_q`, `right_hand_q`, `base_quat`, `token_state` = the planner token `check` uses); `age()` = time since the last tick.
  - The real `arm_motion_service.serve` on a free localhost port in a thread, and the real `PlanClient`.
  - Enter is patched to press after 1 s at each gate.
  - Timeline: `startup_hang` → planner stance → `with_table(gap)` → `take_over` → per trial: `wait_tick` × 0.5 s → `begin(chunk)` → `episode_tick` over a scripted 2 s chunk (encoded move to an end pose from `--end-poses`, default a grid of 6 mink-IK poses 2–8 cm above the top) → `finish(to_ready=True)` → after the last trial: `finish()`.
  - Every request uses the reached sim state, because the backend reads it from `SimState`.
  - Boundaries: the start of each `blend` before an arm path, the end of each path, the policy `blend in`, and the `handback blend`.
- [ ] **Step 2: Run** in `$UVT`'s environment: `session --gaps 0.20 0.25 0.30 0.15 --trials 3`. Expected: every criterion passes at 20, 25 and 30 cm. Report 15 cm as measured. If it fails only in the hand-back blend, say so.
- [ ] **Step 3:** If the descent fails at some gap, run `--descent-speed 2.0` for that gap and report both. Do not change the default.
- [ ] **Step 4: Commit** `feat(g1-dex3): whole-session table-safety check on the real streamer backend`, with the JSON results under `docs/research/`.

### Task 7b: Session fixes (user decision 2026-12-04), then rerun Task 7

**Files:** `arm_motion_planner.py` (`Limits`, `state_problems`, `validate`), `closed_loop_gate.py`, tests; then `sonic_table_startup.py session` rerun.

- [ ] **Step 1: Write failing tests**
  - `test_legs_bend_but_feet_planted_accepted`: legs 0.2 rad from nominal (ankle/knee bend, both feet keep their relative pose) → no refusal.
  - `test_step_refused`: one foot moved 3 cm (or turned 4°) relative to the other vs take-over → reason `"feet moved since take-over"`.
  - `test_leg_sanity_bound`: a leg joint 0.6 rad from nominal → `"leg"` (streamer-side, numpy).
  - `test_yaw_limit_15`: 10° since take-over accepted, 16° refused.
  - `test_gate_warmup_not_judged`: a warm-up dip below 1.5 cm that recovers before the segment → not refused; a warm-up end more than 2 cm from the measured pose → `"sim mismatch"`.
  - `test_gate_fixed_passes`: the gate's decisions do not change when the CPU is slowed (patch the clock / add sleeps): same passes, same verdict.
- [ ] **Step 2: Implement** per the spec "Session check update" and "Closed-loop gate" step 3–4. `Limits`: `leg_tol` 0.5, `takeover_yaw_deg` 15, new `feet_tol_m` 0.02, `feet_tol_deg` 3; drop `takeover_leg_tol`. R16 direction rules updated (stricter = smaller).
- [ ] **Step 3: Rerun Task 7** (`session --gaps 0.20 0.25 0.30 0.15 --trials 3`) and its videos. Expected: every criterion passes at 0.20, 0.25 and 0.30.
- [ ] **Step 4: Commit** `fix(g1-dex3): feet-planted check, 15 deg yaw, gate judges from the segment with fixed passes`

### Task 7c: Lift path for startup and descent, fist hands, 4 cm feet limits (user decision 2026-12-10)

Spec: "Lift path for startup and descent (user, 2026-12-10)". Working spike (all values measured there; port it, do not
re-design): `/mnt/data/jihun/reboot-backup-20261209/lerobot-1d/lift1210/` - `lift2.py` (`build_up`, `fist`), `lift_plan.py`
(`lift_plan`: the split, the hand segment, retime, verify), `gate.py` (closed-loop run). Gate result with
`OUT_DY=0.05 FEET=0.04 ... gate.py none 0.18`: startup and descent pass at full speed, pass 0.

**Files:** `arm_motion_planner.py`, `closed_loop_gate.py` (`FEET_MOVED_MAX`), `stream_backends.py` (`descend`, `to_init`),
`sonic_table_startup.py` (offline `plan` export and the `session` harness: the same hand sequence), tests in
`tests/datasets/test_g1_dex3_arm_motion_planner.py`, `..._closed_loop_gate.py`, `..._planned_motion_backend.py`,
`..._session_check.py`.

**Interfaces:**
- Produces: `FIST_HANDS` (14, command order) = 0.9 x `[0, 0, 1.75, -1.57, -1.75, -1.57, -1.75, 0, 0, -1.75, 1.57, 1.75, 1.57, 1.75]`;
  constants `LIFT_OUT_DY = 0.05`, `LIFT_SPREAD = 0.05`, `LIFT_SPREADS = 3`, `LIFT_ABOVE = 0.08`, `LIFT_SIDE_MARGIN = 0.18`,
  `LIFT_BODY_MIN = 0.03`, `FIST_SPLIT_DZ = 0.10`, `FIST_SWEEP_PAD = 0.003`;
  `lift_path(scene, q_low, arms_high, hands_high, limits, deadline) -> tuple[np.ndarray, int]` (rows (K, nq) from q_low
  to arms_high within GOAL_TOL, and the row index where the hands switch to hands_high; raises `Refused("lift: ...")` /
  `Refused("timeout")`);
  `plan()` for kind "startup"/"descent" uses it (descent: solved from q0 with the goal arms and `zeros` hands, up to the
  start arms with `FIST_HANDS`, reversed, then prefixed with the exact q0, like `solve_path`'s backward branch) and returns
  `arms`/`hands` rows = [arm segment, hands-only segment (arms held; `retime` of [from, to] with `hand_path_s`), arm segment],
  each arm segment retimed separately (they stop at the switch). No `_shortcut` on lift paths.
  `stats["lift"]` = the phase marks (name, row, residual) and the switch row.
- `Limits.feet_tol_m` 0.02 -> 0.04, `Limits.wall_s` 2.0 -> 6.0; `closed_loop_gate.FEET_MOVED_MAX` 0.01 -> 0.04.
- `validate`: for startup/descent, the goal checks (table clearance, self-collision) use the hands the path ends with
  (startup: `FIST_HANDS`; descent: `zeros`); a descent requires the held hands (`state.hands_cmd`) to be `FIST_HANDS`
  within `hands_settled`, else refuse "descent: hands not closed".
- Streamer/session sequence: to init with "startup": hands -> zeros, startup (ends with the fist), then **always**
  hands -> init hands (even when they are zeros). "return" is unchanged. Descent: hands -> `FIST_HANDS`, then descent
  (ends open). `sonic_table_startup.py` `plan` export and `session` follow the same sequence.

- [ ] **Step 1: Failing tests**
  - `test_fist_hands_in_range`: `FIST_HANDS` inside `Scene.hand_range`; a fist reaches less far than open hands.
  - `test_lift_startup_turn_robust`: nominal startup at gap 0.20 (stance arms, the Task 7 init pose or `make_init_pose`
    palms 0.30/±0.20/0.92): `plan()` ok; the path's min table distance with the whole robot turned +8 deg and -8 deg
    about the pelvis and moved 3 cm forward is >= 0.06 m on every row (spike: 8.9 cm; posture search: -1.9 cm).
  - `test_lift_hands_change_alone`: on a startup and a descent plan, no row where arms and hands both change; the hands
    are open before the switch and `FIST_HANDS` after it (descent: the reverse); the last descent row has `zeros` hands.
  - `test_lift_no_shortcut`: `_shortcut` is not called for startup/descent (patch it to raise).
  - `test_descent_needs_fist`: a descent with open held hands refuses "descent: hands not closed".
  - `test_feet_limits_4cm`: feet translation 3.5 cm accepted, 4.5 cm refused (service); gate `FEET_MOVED_MAX == 0.04`.
  - backend / session tests: descend sends hands `FIST_HANDS` before the descent; to_init sends the init hands after a
    startup even when they are zeros.
- [ ] **Step 2: Implement** per the spec section and the interfaces above, porting the spike. Keep `solve_path` for
  "return". Update the spike's per-geom side floor exactly: `min(LIFT_SIDE_MARGIN, max(d_start - TABLE_TOL, margin + SOLVER_PAD))`
  in *out*/*up*, the plain `margin + SOLVER_PAD` floor after. Phase rule: a phase ends when every palm is within 1 cm of
  its target or after 100 IK steps without 2 mm of progress; *posture* must reach `GOAL_TOL` (200 stalled steps =
  refuse). The fist switch is tested every 5 IK steps (11 samples of the closing motion).
- [ ] **Step 3: Verify** with the full suite (`run1210b/run.sh` pattern) and rerun the closed-loop gate on the saved
  requests (`descent_debug_1210/dg/reqs/req02_startup.pkl`, `req10_descent.pkl`, the descent with the held hands set to
  `FIST_HANDS`): both `ok` at full speed. Report plan times (must stay under `wall_s`).
- [ ] **Step 4: Commit** `feat(g1-dex3): lift path for startup and descent with fist hands; feet limits 4 cm (user 12-10)`

### Task 8: NVIDIA deploy check in MuJoCo (3 trials per gap) and video

**Files:**
- Modify: `examples/g1_dex3_training/sonic_official_sim_host.py` (MuJoCo + `TRIALS` without judging: `NO_OBJECTS=1` skips the task/bottle check and drives the trial gates; `place_table()` after settle as today)
- Create: `examples/g1_dex3_training/scripted_policy_server.py`: `sonic_policy_server`'s `info`/`chunk` protocol, serving 78D chunks of an encoded 2 s move to the trial's end pose from `--end-poses`.

**Interfaces:**
- Consumes: Tasks 4–6.

- [ ] **Step 1: Check the host.** On h100_174: `nvidia-smi` (GPU 4 memory and processes) and `docker ps` (our `jihun-serve-174-gpu4`, `jihun-gr00t-upstream-174-gpu4`). If GPU 4 has under 10 GB free, ask the user before stopping either. `ss -ltn | grep 5591` must be empty.
- [ ] **Step 2: Build the plan-service pylib on a mounted host folder:**
  ```bash
  mkdir -p ~/jihun/sonic-initpose-sim/pylib_plan312
  docker run --rm -u $(id -u):$(id -g) -v ~/jihun/sonic-initpose-sim/pylib_plan312:/out python:3.12-slim \
    pip install --no-cache-dir --target /out mink==1.4.0 mujoco==4.1.0 daqp==0.11.2 onnxruntime pyarrow pyyaml pyzmq msgpack numpy
  ls ~/jihun/sonic-initpose-sim/pylib_plan312/mink   # must exist on the host
  ```
  Run the service in its own CPU container on the host network:
  `docker run -d --name jihun-mink-plan-174 --network host -u $(id -u):$(id -g) -v <lerobot code>:/code:ro -v ~/jihun/sonic-initpose-sim/GR00T-WholeBodyControl:/gear:ro -v ~/jihun/sonic-initpose-sim/pylib_plan312:/pylib:ro -e PYTHONPATH=/pylib -e GEAR_ROOT=/gear python:3.12-slim python /code/examples/g1_dex3_training/arm_motion_service.py --port 5591`. Check: one `ping` and one `startup` plan → `ok`.
- [ ] **Step 3: Add `NO_OBJECTS` multi-trial** to the sim host. Check: a dry 2-trial run reaches `done` with both trials' gates in `events.txt`.
- [ ] **Step 4: Run one 3-trial session per gap (20, 25, 30, then 15 cm)** in a new container `jihun-mink-sim-174-gpu4` (image `jihun/sonic-vla-sim:startupfix-20260907`, GPU 4, `--network host`, mount `~/jihun/sonic-initpose-sim/GR00T-WholeBodyControl:/workspace/GR00T-WholeBodyControl`; the deploy binary is already built in `gear_sonic_deploy/target/release`). Streamer: `--plan-server tcp://localhost:5591 --init-pose ... --table ...` plus the scripted server. Collect the host's state log and video.
  - Expected: the Task 7 pass criteria over the whole session.
  - List every refusal the streamer printed.
- [ ] **Step 5: Send-cut experiments** (this harness only: the deploy sim runs physics on its own clock; the Task 7 lockstep harness would freeze physics with the stream).
  - Record in the results: the GR00T-WBC source revision (`git -C ~/jihun/sonic-initpose-sim/GR00T-WholeBodyControl rev-parse HEAD` and `git status --short`), `sha256sum` of `g1_deploy_onnx_ref`, and its full command line.
  - At gap 0.20, one run per cell, phase × mode = 4 × 3:
    - phases: the still hold at an operator gate (`hold for operator`), a hand opening (the `hands` path phase), the descent path, the `handback blend`;
    - modes from `--debug-cut`: `exit`, `kill`, `drop`.
  - The sim host keeps stepping for 10 s after the cut and logs at 50 Hz: deploy mode (POSE/PLANNER, from `g1_debug`), `token_state`, reached arm and hand joints, table clearance, contacts, foot travel, tilt.
  - Report a 12-row table: arm travel after the cut (max joint), minimum clearance, contacts, feet, tilt, and the deploy's mode and token. Do not choose the real-robot exit policy; hand the table to the user.
- [ ] **Step 6: Commit** `feat(g1-dex3): MuJoCo multi-trial sim host without objects; scripted policy server`. Copy the videos to the workstation. Remove both containers after the runs.

### Task 9: Docs and issue update

**Files:**
- Create: `docs/research/2026-12-03-g1-mink-table-safe-arm-motion.md` (results of Tasks 5, 7 and 8 including the send-cut table; operator runbook lines for the workstation service and the streamer flags; the supported gap range as measured; the take-over table measurement and the "restart if the robot steps" rule; a "real-robot exit policy: open, decided from the send-cut table" line, and no robot run before that decision)
- Modify: `CLAUDE.md` pointer line for G1 (one sentence + link)

- [ ] **Step 1: Write the doc.** Results tables, refusals seen, decisions (2 rad/s used or not, per gap), commands.
- [ ] **Step 2: Comment on caisarl76/GR00T-WholeBodyControl#23** with the rev-3 contract (full state + take-over frame, arm/hand paths never together and both verified, refusal, sender rule, request IDs, arrival re-check, plan-mode cleanup, token boundaries) and links to the LeRobot branch and doc.
- [ ] **Step 3: Commit** `docs(g1-dex3): mink table-safe arm motion results and runbook`
