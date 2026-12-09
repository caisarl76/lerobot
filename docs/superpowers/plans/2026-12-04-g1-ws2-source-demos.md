# WS2: G1 Source Demos in Sim (assisted grasp) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the 43 real teleop episodes of `handover_bottle_sonic78_50hz_261002` into AutoData source demos of the
G1 picking the bottle in Arena. Each demo has the bottle placed where the replay succeeds, an assisted grasp, and
AutoData annotations that load in the WS0 core.

**Architecture:** Each episode's sent `sonic78` labels (token + Dex3 targets, 50 Hz) are replayed open loop in token
mode (`g1_sonic`, `g1_sonic_handover` scene) through the existing `handover_trials.py` replay path. The bottle position
of the real recording is unknown, so it is found in two passes:

1. `locate`: replay with the bottle parked. Find the grasping hand and the tick where its closure command rises, and
   estimate the bottle from the palm point there.
2. `record`: replay with the bottle at that estimate (a 3 x 3 search around it if needed) and the assisted grasp on.
   Record every tick.

The successful recordings are written in the layout of AutoData's `dataset_g1_annotated.hdf5` (32-D actions, `obs/datagen_info`),
plus our `sonic78` label for replay.

**Tech Stack:** Isaac Lab-Arena 0.3.1 container (`arena_run.sh`, `--device cpu`), Isaac Lab `SurfaceGripper`
(`isaaclab_physx`, CPU physics only), AutoData 415b9fd (`DataGenInfoPool`, `TaskDescriptor`,
`embodiment_adapter_from_yaml`), h5py, numpy, pyarrow.

**Spec:** [master plan WS2](./2026-11-25-g1-momagen-halo-datagen-master-plan.md) and
[design doc](../../research/2026-11-25-g1-staged-synthetic-data-design.md) ("AutoData coupling (WS0 result)", "WS1
acceptance"; WS3 notes on hand order and streams).

## Global Constraints

- **Grasp mode: assisted** (user, 2026-12-04), as MoMaGen's `"grasping_mode": "assisted"`. The bottle is welded to the
  palm while the hand holds it. The physical grasp is deferred to caisarl76/lerobot#66. `--grasp_mode` defaults to
  `physical` in every existing script, so earlier results do not change.
- Replay = the dataset's `action` column as sent (`sonic78`: token[0:64], Dex3 targets[64:78] in dataset order), one
  row per 50 Hz tick, `--dex3_right_order dataset` (the `swap` order is only for comm-slot `streamer.npz` files).
- Stage 2 has no walking. An episode whose pelvis moves more than 10 cm in xy is rejected (`walks`).
- AutoData layout as in WS0: eef = `{side}_wrist_yaw_link`, position world minus env origin, quaternion xyzw;
  actions 32-D `[left pose 7 | right pose 7 | 14 hands in AUTODATA_HAND_ORDER | base cmd 4 = 0]`.
- Runs: workstation `ARENA_GPU=1` through `arena_run.sh` (GPU 0 belongs to others), `--device cpu`, one env.
  Outputs go under `<ARENA_ROOT>/eval/ws2_*`. Nothing goes into the AutoData mount (read-only).
- Public repo: no personal paths, hosts or credentials in committed files. Commit only the steps below. Never push
  without the user's approval.

## Review Focus

- A bottle estimate a few cm off, so the hand only brushes the bottle: the weld must need the same two-finger touch
  as `HoldDetector.touching` (thumb + index/middle above 0.5 N for 10 ticks), never proximity alone. Task 1 test: the
  10 cm miss spot never attaches. Task 3 rejects a demo whose bottle centre is more than 6 cm from the palm point at
  attach (`far_attach`).
- A bottle knocked over or tilted before the weld, then carried tilted: Task 3 rejects a tilt above 15 deg at attach
  (`tilted`).
- Left-hand grasps: the grasping hand comes from the data, not from an assumption. Left and right demos go to
  separate files, because AutoData needs every configured eef's signal in every demo. Task 3 mirrors the right
  palm-to-bottle offset (y negated) for the left hand and reports how many left demos pass.
- The hand opens for the handover: the weld must release when the closure command falls, so the final subtask ends
  with the bottle let go, not still welded. Task 1 test: detached within 2 ticks of the release rule.
- Dex3 order of the dataset: `--dex3_right_order dataset` is assumed. Task 3 checks it: the sim right-hand joints
  follow the dataset's measured right hand (`observation.state[21:28]`, named `right_hand_*` in `meta/info.json`) better in `dataset` than in `swap` order.

---

### Task 1: Assisted grasp in `g1_sonic_handover`

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/assisted_grasp.py`
- Modify: `examples/g1_dex3_training/arena_sonic/handover.py` (prestartup event that authors the gripper prims; scene
  entry), `handover_trials.py` (`--grasp_mode`, per-tick `attached_*` columns in the trial npz)
- Create: `examples/g1_dex3_training/arena_sonic/assisted_check.py` (numpy-only verdicts, like `hold_check.py`)

**Interfaces:**

- Produces: `AssistedGrasp(env, obj_name="bottle")` with
  - `update(hands_sent_dataset: np.ndarray[14]) -> dict[str, bool]`: per hand, attached or not, called once per
    control tick after `env.step`;
  - `attached(side) -> bool`;
  - `reset()`.
- Produces: `add_assisted_grasp(env_cfg)` in `handover.py`. It is called when `GRASP_MODE=assisted`, and
  `handover_trials.py --grasp_mode assisted` sets that environment variable before the env builds.
- Attach rule (per hand):
  - Attach when `HoldDetector(env, side, "bottle").update()` reports `touching`, and that hand's sent index/middle
    closure (mean of its 4 index/middle targets) is at least 50 % of the way from open (0) to the episode's maximum
    so far.
  - Release when that closure falls 3 % below its value at attach. This is `hold_check.py`'s release rule.
- Mechanism:

  - First choice: Isaac Lab `SurfaceGripper` (`isaaclab_physx.assets.surface_gripper`, CPU only). One
    `IsaacSurfaceGripper` prim per palm, authored in a prestartup event (stage edits after the physics start
    invalidate the physics view). One attachment joint: body0 = the palm-holding link (`{side}_wrist_yaw_link`),
    placed at the palm point, `max_grip_distance` 0.06 m, no force limits. Command 1 to attach, -1 to release.
  - Fallback, only if the gripper does not attach in Isaac Sim 6.1 (Step 2): a kinematic attach. After each
    `env.step`, write the bottle root pose = palm pose x (palm-to-bottle transform at attach), and the root velocity =
    the palm link's velocity. Ledger it as a ruling. Its cost: the bottle's weight no longer loads the arm.

- [ ] **Step 1: Write the check first.** `assisted_check.py ROOT` reads `ROOT/<spot>/trial_000_sim.npz` and asserts:

  - the 6 lifted grid spots are attached before the lift (bottle lowest point 2 cm above its start) and stay
    attached until the release rule fires;
  - `miss_x0.312_y-0.05` never attaches;
  - `heavy5kg_x0.312_y-0.05` attaches and lifts at least 5 cm. This proves the weld carries the load: in physical
    mode, `grasped` was never true at 5 kg;
  - on every spot, `attached` is false within 2 ticks after the release rule fires.

  Run it on the existing physical-mode outputs (`eval/handover_grid_det`).
  Expected: FAIL (there are no `attached_*` columns).

- [ ] **Step 2: Spike the mechanism** on one spot (`x0.312_y-0.05`, `--grasp_mode assisted`, same replay args as
      `handover_grid_det`, which are in its `args.json`). Expected: `attached_right` turns true, and the bottle follows the
      palm (palm-frame slip ≤ 0.5 cm from attach to release). If the SurfaceGripper never attaches, implement the fallback
      and write the ruling.
- [ ] **Step 3: Run all 8 grid spots plus the miss and heavy spots** with `--grasp_mode assisted` into
      `eval/ws2_assisted_grid`, then `python assisted_check.py <ARENA_ROOT>/eval/ws2_assisted_grid`. Expected: PASS.
- [ ] **Step 4: Regression.** Rerun `x0.312_y-0.05` and `x0.332_y-0.07` without `--grasp_mode`. Run `hold_check.py`
      on them. Expected: the same verdicts as `handover_grid_det` (lifted, knocked over), and the bottle height on every
      tick within 0.2 cm of the old run.
- [ ] **Step 5: Commit** `assisted_grasp.py`, `assisted_check.py`, `handover.py`, `handover_trials.py`:
      `g1 arena WS2: assisted grasp (weld while the hand holds), default stays physical`.

### Task 2: Teleop episode -> replay reference

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/teleop_ref.py`
- Test: `tests/datasets/test_g1_arena_teleop_ref.py` (numpy/pyarrow only)

**Interfaces:**

- Produces: `episode_ref(dataset_root: Path, episode: int, planner_npz: Path, settle_ticks: int = 250) -> dict`. It
  returns `token[T,64]`, `hands[T,14]` (dataset order), `phase[T]` (`"planner token"` for the `settle_ticks`
  prefix, `"episode"` after), `obs_state[T_ep,28]`, `episode`, `fps`. The prefix token is `planner_token(planner_npz)`,
  and its hands are the first episode row's hands.
- Produces: CLI `teleop_ref.py DATASET_ROOT EPISODE OUT_DIR [--planner_npz P]`. It writes
  `OUT_DIR/streamer.npz`, so `handover_trials.py --mode replay --ref_run OUT_DIR` plays it unchanged.

- [ ] **Step 1: Write the failing test** `test_episode_ref_shapes_and_prefix`:
  - build a 2-episode parquet in `tmp_path` with LeRobot's columns (`action` 78, `observation.state` 28,
    `episode_index`, `frame_index`) and a `meta/info.json` with `fps` 50;
  - assert `len(token) == 250 + T_ep`, `phase[:250] == "planner token"`, `token[250:] == action[:, :64]`,
    `hands[250:] == action[:, 64:]`, and the rows are in `frame_index` order even when the parquet is shuffled.
- [ ] **Step 2: Run** `env -u PYTHONPATH uv run pytest -p no:launch_testing tests/datasets/test_g1_arena_teleop_ref.py -v`.
      Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `episode_ref` (pyarrow read, filter `episode_index`, sort by `frame_index`).
- [ ] **Step 4: Run the test.** Expected: PASS. Then run the CLI on episode 0 of the real dataset. Expected:
      `T_ep` = that episode's length in `meta/episodes`, and every value finite.
- [ ] **Step 5: Commit** `teleop_ref.py` and the test: `g1 arena WS2: teleop episode -> replay reference`.

### Task 3: Locate the bottle, record the successful replay

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/ws2_sources.py` (modes `locate`, `record`, `check`). The Arena modes
  reuse `handover_trials.Sim`, `ReplayController` and `run_trial`.
- Test: `tests/datasets/test_g1_arena_ws2_locate.py` (the numpy part)

**Interfaces:**

- Consumes: Task 1 `--grasp_mode assisted`, the `attached_*` columns; Task 2 `episode_ref`.
- Produces (numpy, testable): `close_tick(hands_sent: np.ndarray[T,14]) -> tuple[str, int] | None`. It returns the
  grasping side (the hand whose index/middle closure command rises most) and the first tick at 50 % of that rise.
  It returns None if no hand rises by at least 0.3 rad (`no_grasp`).
- Produces (numpy, testable): `bottle_estimate(palm_xyz, pelvis_yaw, side, offset_right) -> np.ndarray[2]`. It
  returns `palm - Rz(yaw) @ offset`, with `offset = offset_right` for the right hand and y negated for the left.
  `offset_right` is the median palm-minus-bottle vector in the pelvis-yaw frame at `close_tick` over the 6 lifted grid
  replays (the same rule, computed once from `eval/handover_grid_det` and stored in the module as a constant with its
  source in a comment).
- Produces: `locate` writes `OUT/ep_NNN/locate.json` with `side`, `close_tick`, `estimate_xy_ref`,
  `pelvis_path_m`, `hand_order_corr` (`dataset` and `swap`), `reject` (`walks`, `no_grasp`, `off_case`, or null).
- Produces: `record` writes `OUT/ep_NNN/trial_000_sim.npz`. It has every column `Sim.record` writes now, plus, per
  tick: `joint_pos[43]`, `joint_vel[43]`, `root_pose[7]`, `root_vel[6]`, `wrist_pose[2,7]` (world minus origin,
  xyzw), `bottle_pose[7]`, `bottle_vel[6]`, `hand_q_autodata[14]`, `sent78[78]`, `attached[2]`. It also writes
  `record.json` with `bottle_xy_ref`, `tries`, `attach_tick`, `lift_tick`, `release_tick`, `palm_bottle_m_at_attach`,
  `tilt_deg_at_attach`, `verdict`.
- Success in `record`: attached, and the bottle's lowest point ≥ 5 cm above the case top before the release. The
  first try is the estimate. If it fails, try the 8 neighbours at ±1.5 cm in reference-world x and y, nearest first,
  and keep the first success. A success is rejected if `palm_bottle_m_at_attach` > 0.06 (`far_attach`) or
  `tilt_deg_at_attach` > 15 (`tilted`).

- [ ] **Step 1: Write the failing tests:**
  - `test_close_tick_picks_closing_hand`: a synthetic `[T,14]` with the right index/middle ramping 0 -> 1.2 rad from
    tick 100 to 150 gives `("right", 125)`;
  - `test_close_tick_none_when_flat` gives None;
  - `test_bottle_estimate_mirrors_left`: the left estimate of a mirrored palm equals the mirrored right estimate.
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement** the two functions. **Step 4: Run.** Expected:
      PASS.
- [ ] **Step 5: Calibrate `offset_right`** from the 6 lifted grid replays (`eval/handover_grid_det`; the grid
      replays' hands are in comm-slot order, so apply `RIGHT_SWAP` before `close_tick`, as `ws1_accept.sources` does).
      Check: the estimate made from each of those 6 runs is within 1.5 cm of its known bottle spot. Expected: 6/6.
- [ ] **Step 6: `locate` all 43 episodes** (`eval/ws2_locate`). Print the reject counts and the hand-order
      correlations. Expected: `dataset` order correlates better than `swap` on every right-hand grasp. If it does not,
      stop: the order assumption is wrong, so ledger a ruling and rerun with the better order.
- [ ] **Step 7: `record` every non-rejected episode** (`eval/ws2_record`). Print the verdict counts (`ok`,
      `no_lift`, `far_attach`, `tilted`) and the number of tries per `ok`.
- [ ] **Step 8: Commit** `ws2_sources.py` and the test: `g1 arena WS2: locate the bottle and record assisted replays`.

### Task 4: AutoData source-demo writer and annotation

**Files:**

- Create: `examples/g1_dex3_training/arena_sonic/source_demo.py` (numpy + h5py)
- Create: `examples/g1_dex3_training/arena_sonic/autodata_tasks/g1_sonic_bottle_right.yaml` (and `_left.yaml`)
- Test: `tests/datasets/test_g1_arena_source_demo.py`

**Interfaces:**

- Consumes: Task 3 `trial_000_sim.npz` + `record.json`.
- Produces: `write_demos(records: list[Path], out_h5: Path, side: str) -> int`. It writes one `data/demo_<i>` per
  record, in the layout of `dataset_g1_annotated.hdf5`, and returns the count. Per demo:
  - Time span: from the episode's first tick (after the settle) to `release_tick + 25`, or to the episode end.
  - `actions[T,32]`: left wrist pose, right wrist pose (measured, xyzw), the hands' sent targets in
    `AUTODATA_HAND_ORDER`, and the base command as zeros.
  - `obs/datagen_info/eef_pose/{left,right}` and `target_eef_pose/{left,right}`: 4x4 transforms of the measured wrist
    pose (target = measured: the source is a token replay, so there is no commanded pose).
  - `obs/datagen_info/object_pose/bottle`: 4x4 transform.
  - `obs/datagen_info/subtask_term_signals/grasp_<side>[T]`: false before `lift_tick`, true from it.
  - `obs`: `{side}_eef_pos/quat`, `hand_joint_state`, `robot_joint_pos`, `object_pos/rot`, `sonic78[T,78]`,
    `attached[T,2]`.
  - `initial_state` and `states`: `articulation/robot`, and `rigid_object/bottle`.
  - Attributes: `num_samples`, `success=True`, `source_episode`, `grasp_side`, `bottle_xy_ref`, `stance` (root x, y,
    yaw at placement), `mp_end_step` (`attach_tick - 50`, the pre-grasp), `subtask_term_step` (`lift_tick`),
    `release_step`.
  - The file attribute `env_args` names `g1_sonic_handover`, with `sim_args` dt 0.005 and decimation 4.
- Task yamls: the grasping arm has 2 subtasks. The first, object*ref `bottle`, ends on `grasp*<side>`(approach,
grasp, lift). The second, object_ref null, is the carry to the handover pose and ends at the end of the
trajectory. The other arm has 1 subtask with object_ref null. Every other field is copied from`autodata_examples/tasks/g1_pick_place.yaml`.

- [ ] **Step 1: Write the failing tests** on a synthetic record (T = 300, `lift_tick` 180, `release_tick` 250):
  - `test_signal_rises_at_lift`: `grasp_right[179] == False` and `grasp_right[180] == True`;
  - `test_shapes_and_quat_convention`: `actions[:, 7:14]` equals the right wrist position + xyzw quaternion, and the
    rotation in `eef_pose/right[k]` equals that quaternion's matrix;
  - `test_hand_order_roundtrip`: `autodata_to_dataset_hands(actions[:, 14:28]) == sent78[:, 64:]`;
  - `test_cut_after_release`: `num_samples == 250 + 25`.
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Write** `eval/ws2_record/bottle_right.hdf5` (and `bottle_left.hdf5` if any left demo is `ok`).
- [ ] **Step 6: Commit:** `g1 arena WS2: AutoData source-demo writer, bottle task descriptors`.

### Task 5: WS2 gate, results, docs

**Files:**

- Modify: `ws2_sources.py` (`check` mode, and a `replay` mode that plays `obs/sonic78` from a stored demo)
- Modify: `docs/research/2026-11-25-g1-staged-synthetic-data-design.md` (new section "WS2 result"), the master plan,
  and its `-ko.md` (WS2 checkbox, grasp-mode line)

- [ ] **Step 1: Replay gate (Arena).** For every stored demo:

  1. Reset the env, settle, and place the bottle at the stored `initial_state`.
     **Ruling (2026-12-09):** the implementation repeats the `record` procedure instead: a fresh settle, then the
     bottle at the stored `bottle_xy_ref` relative to the settled robot. The stored world state is not restored, so
     the 1 cm check measures procedure repeatability. Result: 18/23 pass (design doc "WS2 result").
  2. Play the demo's `obs/sonic78` with `--grasp_mode assisted`.
  3. Pass = attached, the bottle lifted ≥ 5 cm before the release, and the bottle position within 1 cm of the stored
     one on every tick.

  Expected: every demo passes. Earlier label replays matched to within 0.2 cm.

- [ ] **Step 2: Load gate.** Run in the container with `AUTODATA_SRC`:
      `DataGenInfoPool.from_hdf5(h5, TaskDescriptor.from_yaml(task_yaml),
embodiment_adapter_from_yaml("autodata_examples/embodiments/g1_ik_abs.yaml"), "cpu", uses_start_signals=False)`.
      Expected: `num_datagen_infos` equals the demo count. Every demo has 2 boundaries for the grasping arm and 1 for the
      other arm, all increasing.
- [ ] **Step 3: Gate verdict.** PASS if at least 10 demos pass both gates. Report:
  - the yield over the 43 episodes, with the counts per reject reason;
  - the left/right split;
  - the tries per success;
  - the bottle spots, as a top-view scatter of the estimate vs the kept spot.
- [ ] **Step 4: Docs.**
  - In the design doc, add a "WS2 result" section: the table, the assisted-grasp mechanism (SurfaceGripper or the
    ruled fallback), and the open points for WS3.
  - In the master plan and its `-ko.md`, tick WS2 if it passed, and change the grasp constraint to "assisted first
    (user, 2026-12-04), physical in #66".
  - Run `npx -y prettier@3.3.3 --write` on the changed docs.
- [ ] **Step 5: Commit:** `g1 arena WS2: source-demo gate (N demos), docs`.
