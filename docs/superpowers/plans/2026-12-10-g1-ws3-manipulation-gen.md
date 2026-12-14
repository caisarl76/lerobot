# WS3: G1 + Dex3 manipulation generator (MimicGen-style, through SONIC) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate new bottle-pick demos from the 23 WS2 source demos at new bottle placements (D0, D1), run on the G1
through SONIC with the assisted grasp, and report the generation success rate with a failure cause for every failure.

**Architecture:** Our own trial loop drives the robot; AutoData's generation math is called as a library (user decision,
2026-12-10, option 1; plan review 1). `ws3_core.py` (numpy) does what AutoData does not: placements, the close and
pre-grasp steps, and the assembly of one plan of wrist targets + Dex3 commands with its checkpoint indices. It takes
AutoData's transform, interpolation and source selection as injected functions (`autodata_fns()` in the Arena image;
simple test doubles on the host). A numpy executor (`ws3_exec.py`) streams the plan through `G1IK` every tick and stops
at three checkpoints: pre-grasp and before closing (palm correction until within tolerance), and after the lift
(bottle height). While it stops, the sim and the SONIC stream keep running, the wrist and Dex3 commands stay at the
same plan step, and every tick is recorded. The Isaac side (`ws3_gen.py`) implements the executor's `Robot` on
`handover_trials.Sim` + `g1_sonic_joint`; the weld and the verdict use the hands the term applied on that tick.

**Tech Stack:** Python 3, numpy, h5py, Isaac Lab-Arena (`isaaclab_arena:latest` image via `arena_run.sh`), Pink IK
(`G1IK`), SONIC v1.1 in the loop (`g1_sonic_joint`), AutoData 415b9fd (`autodata_core`, mounted at `/autodata`).

**Spec:** `docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan.md` (WS3 entry, Global Constraints,
Review Focus) and `docs/research/2026-11-25-g1-staged-synthetic-data-design.md` (WS1 acceptance "For WS3" notes, WS2
result "For WS3").

## Global Constraints

- Action label = the token sent at tick k + the 14 Dex3 targets sent at tick k (`sonic78`, 50 Hz). Dex3 bypasses SONIC.
  In `g1_sonic_joint` the label is `term.label78` after `env.step()`: its hands are the ones the stream pops and
  applies on that tick, which lag the plan's hands (`G1SonicJointAction.process_actions`).
- No manipulation while walking: legs hold the SONIC standing pose during Stage 2.
- Grasps: **assisted first** (user, 2026-12-04): the object is welded to the palm while the hand holds it. Yield is not
  a physical grasp rate (caisarl76/lerobot#66).
- User rules for WS3 (2026-12-10): during a correction stop the sim and the SONIC stream keep running and the source
  wrist and Dex3 commands stay at the same step; the hand closes only after the palm is within tolerance; the carry
  starts only after the bottle reaches the lift height or the lift times out; every executed tick is recorded.
- Commands reach the robot `LOOKAHEAD` = 46 ticks after they are sent (`stream_encoder.LOOKAHEAD`); measure only after
  `WAIT` = `LOOKAHEAD + 50` = 96 ticks (WS1 acceptance).
- One stream per trial: grasp → lift → carry; `finish()` only at the episode end (WS1 "For WS3").
- Source subtask boundary (AutoData `DataGenInfoPool._parse_subtask_boundaries`): the grasp subtask ends after the
  first row where `grasp_right` is true (= the file's `subtask_term_step`, checked on all 23 demos); the carry starts
  at the next row.
- Isaac runs: workstation, `ARENA_GPU=1 ./arena_run.sh`, `--device cpu`, one env. GPU 0 belongs to others.
- Public repo: no personal paths, hosts or credentials in committed files.
- Tests: `env -u PYTHONPATH uv run --with h5py pytest -p no:launch_testing tests/datasets -q -k g1_arena`.

## Rulings made while writing this plan

- AutoData is called directly in the Arena image (transform, `PoseUtils.interpolate_poses`, `nearest_neighbor_object`,
  `DataGenInfoPool` boundaries); the host tests use test doubles for those three functions and test our own code.
  The in-image plan check (Task 1 Step 5) compares the assembled plans with AutoData's boundaries and the source rows.
- Intentional differences from the task yaml: start interpolation 100 steps (2 s, WS1's pre-grasp ramp) and carry
  interpolation 50 steps (1 s) instead of the yaml's 3 (60 ms would jump up to 15 cm).
- D1 = bottle centre anywhere on the case top (≥ 1 cm inside the edge), yaw ±15° like D0, so D0 vs D1 isolates the
  placement range. The split by forward distance (x ≤ 0.40 m / x > 0.40 m) is a band, not reachability; the report
  reads it with the (x, y) of each trial and its cause.
- Palm tolerance before closing: ≤ 1.5 cm and wrist ≤ 10°. Correction gain 0.7, at most 3 corrections at the pre-grasp
  and 2 before closing (WS1 values), fixed for the first 100 trials; the per-correction errors are logged to choose
  what to change next.
- Lift gate: welded and the bottle's lowest point ≥ 5 cm above the case top (WS2 `LIFT_OK_M`); at most 2 height
  corrections, each aiming 1 cm above that.
- Causes: the log keeps `outcome` (executor), `verdict` (WS2 `record_verdict`) and `cause` (for counts). Never welded →
  `grasp`; welded but short → `lift_shortfall` (`no_lift` maps there too).
- MoMaGen's retract to a tucked pose before the next subtask is not needed: the only later subtask (carry) is
  robot-relative and starts from the lifted pose by interpolation.
- Arm-case collisions: the Arena handover scene has no arm-case contact sensor. `check` reports a diagnostic, the
  lowest right-palm height above the case top while the palm is over the case footprint (`case_clear_min_cm`). A low
  value flags a trial to look at; a high value does not rule out a wrist or elbow touching the case side, so it does not
  decide cuRobo alone.
- WS3 output = generation success rate + control logs (no ego RGB). WS7 collects RGB and robot state together in one
  replay of the stored labels (frames and states aligned by construction); it does not attach replay video to the WS3
  states, since equal labels and welds do not prove an equal head-camera or bottle pose. Cost: one replay per demo.

## Review Focus

- A source demo whose hand starts closing before its MoMaGen pre-grasp step, or with a negative `mp_end_step`: the
  pre-grasp checkpoint must come before the close checkpoint and never at a negative index (Task 1 test).
- A palm target that IK solves but SONIC does not reach within 1.5 cm after the corrections: the hand must stay open and
  the trial ends as `tracking`, never closing on a far palm (Task 2 test).
- The tick where the plan opens the hand while the stream still applies closed hands: the weld and the verdict must
  follow the applied hands, not the plan's (Task 3 test).
- A bottle pushed along the case but never welded: `grasp`, not `lift_shortfall` and not a success (Task 2, Task 3 tests).
- A left-handed or bimanual demo in the source file: `load_sources(side="right")` must refuse it (Task 1 test).

---

### Task 1: `ws3_core.py` — sources, placements, plan assembly (AutoData functions injected)

**Files:**
- Create: `examples/g1_dex3_training/arena_sonic/ws3_core.py`
- Test: `tests/datasets/test_g1_arena_ws3.py`

**Interfaces:**
- Consumes: the WS2 file layout (`source_demo.py`): `data/demo_N/obs/datagen_info/target_eef_pose/{left,right}`
  `[T,4,4]` (env frame, wrist_yaw_link), `obs/datagen_info/object_pose/bottle` `[T,4,4]`, `obs/sonic78` `[T,78]`, attrs
  `grasp_side`, `subtask_term_step`, `mp_end_step`, `bottle_xy_ref`. `assisted_grasp.closure(hands, side)`.
  `handover_trials.REF_ROOT`, `handover_trials.GAP_M`.
- Produces:
  - `@dataclass Source: name: str; right: np.ndarray [T,4,4]; left: np.ndarray [T,4,4]; bottle: np.ndarray [T,4,4];
    hands: np.ndarray [T,14] (dataset order); term: int; pre: int; close: int; xy_ref: np.ndarray [2]`
  - `load_sources(h5: Path, side: str = "right") -> list[Source]`
  - `CASE_TOP_REF: tuple[float, float, float, float]`; `case_top_ref(margin: float = 0.01) -> tuple[...]`
  - `sample_placement(rng, sources, mode: str) -> tuple[float, float, float]` (x_ref, y_ref, yaw_rad); `mode` in
    {"D0", "D1"}
  - `@dataclass Fns: transform: Callable[[ndarray [T,4,4], ndarray [4,4], ndarray [4,4]], ndarray [T,4,4]];
    interp: Callable[[ndarray [4,4], ndarray [4,4], int], ndarray [n+1,4,4]];
    select: Callable[[list[Source], ndarray [4,4], np.random.Generator], int]`
  - `autodata_fns(nn_k: int = 3) -> Fns` (Arena image only; imports `autodata_core` inside)
  - `@dataclass Plan: right, left: np.ndarray [N,4,4]; hands: np.ndarray [N,14]; pre: int; close: int; lift_end: int`
  - `build_plan(src, bottle: ndarray [4,4], cur_right: ndarray [4,4], cur_left: ndarray [4,4], fns: Fns) -> Plan`
  - constants `N_START = 100`, `N_CARRY = 50`, `D0_XY_M = 0.15`, `YAW_DEG = 15.0`

- [ ] **Step 1: Write the failing tests** (`tests/datasets/test_g1_arena_ws3.py`; helpers: `_pose(x, y, yaw)` → 4×4;
  `_h5(tmp_path, demos, name="s.h5")` writes a tiny file in the WS2 layout: per demo T rows, right wrist moving +x,
  bottle identity at a given xy, right index/middle hands 0 → 1 from row `close`, `grasp_right` true from row `term`,
  attrs as above; `FNS` = test doubles: `transform = obj @ inv(src_obj0) @ src`, `interp` = n+1 linear/slerp poses
  at fractions (k+1)/(n+1), `select` = nearest bottle[0] position)

```python
def test_load_sources_reads_steps_and_refuses_other_sides(tmp_path):
    s = load_sources(_h5(tmp_path, [dict(T=200, close=120, term=160, mp_end=70)]))[0]
    assert (s.term, s.close, s.pre) == (160, 120, 70) and s.right.shape == (200, 4, 4) and s.hands.shape == (200, 14)
    with pytest.raises(ValueError):
        load_sources(_h5(tmp_path, [dict(T=200, close=120, term=160, mp_end=70, side="left")], name="l.h5"))

def test_pre_grasp_is_clamped_before_the_close_and_not_negative(tmp_path):
    assert load_sources(_h5(tmp_path, [dict(T=200, close=30, term=160, mp_end=-20)]))[0].pre == 0
    assert load_sources(_h5(tmp_path, [dict(T=200, close=60, term=160, mp_end=80)], name="b.h5"))[0].pre == 59

def test_case_top_and_placements_stay_inside_with_margin():
    assert np.allclose(CASE_TOP_REF, (0.29, 0.765, -0.184, 0.166), atol=1e-3)
    x0, x1, y0, y1 = case_top_ref(0.01)
    rng = np.random.default_rng(0)
    srcs = [types.SimpleNamespace(xy_ref=np.array([0.297, -0.10]))]  # the D0 box crosses the near edge
    for mode in ("D0", "D1"):
        for _ in range(200):
            x, y, yaw = sample_placement(rng, srcs, mode)
            assert x0 <= x <= x1 and y0 <= y <= y1 and abs(np.degrees(yaw)) <= 15.0
    x, y, _ = sample_placement(np.random.default_rng(1), srcs, "D0")
    assert abs(x - 0.297) <= 0.15 and abs(y + 0.10) <= 0.15

def test_build_plan_grasp_subtask_includes_the_first_lift_row(tmp_path):
    s = load_sources(_h5(tmp_path, [dict(T=200, close=120, term=160, mp_end=70)]))[0]
    bottle = s.bottle[0].copy(); bottle[:2, 3] += [0.05, 0.02]
    p = build_plan(s, bottle, _pose(0.2, -0.2, 0), _pose(0.2, 0.2, 0), FNS)
    assert len(p.right) == len(p.left) == len(p.hands) == N_START + N_CARRY + 200
    assert (p.pre, p.close, p.lift_end) == (N_START + 70, N_START + 120, N_START + 160)
    assert np.allclose(p.right[N_START + 160][:2, 3], s.right[160][:2, 3] + [0.05, 0.02])  # object-relative to term
    assert np.allclose(p.hands[N_START + 160], s.hands[160])
    assert np.allclose(p.right[N_START + 160 + N_CARRY + 1], s.right[161])  # carry: source rows from term + 1
    assert np.allclose(p.right[-1], s.right[-1]) and np.allclose(p.left[-1], s.left[-1])
    assert np.allclose(p.hands[: N_START + 1], s.hands[0]) and np.allclose(p.hands[-1], s.hands[-1])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `env -u PYTHONPATH uv run --with h5py pytest -p no:launch_testing tests/datasets/test_g1_arena_ws3.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'ws3_core'`

- [ ] **Step 3: Implement `ws3_core.py`**

- `load_sources`: demos in the file's order; `ValueError` if `grasp_side != side`; poses from `target_eef_pose`;
  `hands = obs/sonic78[:, 64:]`. `close` = first row in `[0, term]` where `closure(hands, 1) >= 0.5 ×` its max over
  `[0, term]`; `ValueError` if that max is 0. `pre = clip(mp_end_step, 0, close - 1)`.
- `CASE_TOP_REF = (x0, x0 + 0.475, REF_ROOT[1] - 0.175, REF_ROOT[1] + 0.175)`, `x0 = REF_ROOT[0] + 0.08 + GAP_M` (the
  case `isaac_scene.CASE` = 0.475 × 0.35 m, squared to the reference world by `Sim.place_case`).
- `sample_placement`: D0 = a uniformly chosen source's `xy_ref` + U(±`D0_XY_M`) per axis; D1 = uniform over
  `case_top_ref(0.01)`; yaw U(±`YAW_DEG`); redraw until inside `case_top_ref(0.01)`.
- `build_plan`: `R = fns.transform(src.right[: term + 1], src.bottle[0], bottle)`. Right = `fns.interp(cur_right, R[0],
  N_START)` + `R[1:]` + `fns.interp(R[-1], src.right[term + 1], N_CARRY)` + `src.right[term + 2:]` (carry:
  robot-relative, AutoData's `interpolate_from_last_target_pose`). Left the same with `src.left` untransformed. Hands:
  `src.hands[0]` over the start interpolation, `src.hands[term + 1]` over the carry interpolation, else the source row.
  Source row r ≤ term is plan step `N_START + r`; `lift_end = N_START + term`.
- `autodata_fns`: `transform_source_data_segment_using_object_pose`; `PoseUtils.interpolate_poses(a, b, n)[0][1:]`
  (AutoData's `add_waypoint_sequence_for_target_pose`); `select` = `make_selection_strategy("nearest_neighbor_object")`
  over `DatagenInfo` slices `[0, term + 1)` with `nn_k`; numpy ↔ torch at the boundary.

- [ ] **Step 4: Run the tests to verify they pass** — same command; Expected: PASS (4 tests).

- [ ] **Step 5: Plan check with AutoData in the Arena image (no GPU)** — `python ws3_core.py check_plans H5 TASK_YAML
  EMBODIMENT_YAML`, run like the WS2 load gate (image without `--gpus`, AutoData mounted). For every demo:
  - `DataGenInfoPool.from_hdf5` boundary `[0, e)` of the right grasp subtask: `e == term + 1`;
  - plan at the source's own bottle pose with `autodata_fns()`: rows `N_START..N_START+term` equal `src.right[0..term]`
    (< 1e-5 m, < 1e-4 rad) and `hands` equal the source rows there; the carry rows after the interpolation equal
    `src.right[term + 2:]` / `src.left[term + 2:]` / `src.hands[term + 2:]`;
  - at 5 seeded D0 poses: `inv(bottle) @ plan.right[N_START + r] == inv(src.bottle[0]) @ src.right[r]` for r ≤ term;
  - `select` returns an index among the 3 nearest by AutoData's distance.
  Expected: `PLANS OK 23/23`. Any mismatch is fixed in `build_plan`, not in the check.

- [ ] **Step 6: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws3_core.py tests/datasets/test_g1_arena_ws3.py
git commit -m "g1 arena WS3: sources, placements and plan assembly on AutoData's transform and selection"
```

### Task 2: `ws3_exec.py` — executor with correction stops and the lift gate

**Files:**
- Create: `examples/g1_dex3_training/arena_sonic/ws3_exec.py`
- Test: `tests/datasets/test_g1_arena_ws3.py`

**Interfaces:**
- Consumes: `Plan` (Task 1); `ik_gate.corr_step(corr_p, corr_r, want_p, want_r, pal, wr, gain)`;
  `g1_ik.DEFAULT_Q29`; `stream_encoder.LOOKAHEAD`.
- Produces:
  - `class Robot(Protocol)`: `wrist(side) -> ndarray [4,4]` (measured, env frame); `palm(side) -> ndarray [3]`;
    `solve(wrists: dict[str, ndarray], q_init) -> ndarray | None` (q29; targets in the env frame);
    `send(q29, hands14, phase: str, step: int) -> None` (one sim tick, recorded); `lift_m() -> float` (bottle lowest
    point above the case top); `attached() -> bool` (right weld); `fallen() -> bool`; `finish(q29, hands14) -> None`.
  - `execute(plan, robot, palm_off: ndarray [3]) -> dict`: `outcome` in {"done", "ik", "tracking", "grasp",
    "lift_shortfall", "sim"}, `stop` (plan step where it ended), `corr_cm` ({"pre", "close", "lift"}: error before each
    correction, cm), `ik_miss`, `hold_ticks`.
  - constants `WAIT = LOOKAHEAD + 50`, `TOL_PALM_M = 0.015`, `TOL_WRIST_DEG = 10.0`, `GAIN = 0.7`, `N_CORR_PRE = 3`,
    `N_CORR_CLOSE = 2`, `LIFT_OK_M = 0.05`, `LIFT_AIM_M = 0.01`, `N_CORR_LIFT = 2`, `MAX_IK_MISS = 10`.
  - phases: `"track"`, `"hold_pre"`, `"hold_close"`, `"hold_lift"`; the step passed to `send` is the plan step.

- [ ] **Step 1: Write the failing tests** — a `FakeRobot` in the test file (`palm_off` = 0, so palm = wrist position):
  `solve` stores the right target and returns a dummy q29, or `None` when the target's x belongs to a step in
  `fail_steps` (the test plan's x encodes the step); measured right wrist = last solved target + `bias` if
  `correctable`, else the uncorrected plan target of the current step + `bias`; `lift_m()` = `lift` once `lift_delay`
  `hold_lift` ticks were sent, else 0; `attached()` = `attached`; `send` appends `(phase, step, hands.copy())` to `sent`.

```python
def _plan(n=300, pre=100, close=150, lift_end=220):
    hands = np.zeros((n, 14)); hands[close:, 10:14] = 1.0
    poses = np.stack([_pose(0.30 + 0.0002 * k, -0.1, 0) for k in range(n)])
    return Plan(right=poses, left=poses.copy(), hands=hands, pre=pre, close=close, lift_end=lift_end)

def test_hand_closes_only_after_the_palm_is_within_tolerance():
    r = FakeRobot(bias=[0, 0, 0.03], lift=0.08, attached=True)
    out = execute(_plan(), r, np.zeros(3))
    assert out["outcome"] == "done" and out["corr_cm"]["pre"][0] == pytest.approx(3.0, abs=0.01)
    first_closed = next(i for i, (_, _, h) in enumerate(r.sent) if h[10] > 0)
    holds = [i for i, (ph, _, _) in enumerate(r.sent) if ph in ("hold_pre", "hold_close")]
    assert holds and max(holds) < first_closed
    assert all(st == 100 for ph, st, _ in r.sent if ph == "hold_pre")
    assert len(r.sent) == 300 + out["hold_ticks"]  # every hold tick is sent and recorded

def test_tracking_failure_when_corrections_do_not_reach_tolerance():
    r = FakeRobot(bias=[0, 0, 0.03], lift=0.08, attached=True, correctable=False)
    out = execute(_plan(), r, np.zeros(3))
    assert out["outcome"] == "tracking" and out["stop"] == 100 and len(out["corr_cm"]["pre"]) == N_CORR_PRE + 1
    assert not any(h[10] > 0 for _, _, h in r.sent)

def test_lift_gate_holds_until_height_or_times_out():
    r = FakeRobot(bias=[0, 0, 0], lift=0.06, lift_delay=30, attached=True)
    assert execute(_plan(), r, np.zeros(3))["outcome"] == "done"
    lift_holds = [i for i, (ph, _, _) in enumerate(r.sent) if ph == "hold_lift"]
    assert len(lift_holds) >= 30 and all(r.sent[i][1] == 220 for i in lift_holds)
    assert next(i for i, (_, st, _) in enumerate(r.sent) if st > 220) > max(lift_holds)
    assert execute(_plan(), FakeRobot(bias=[0, 0, 0], lift=0.02, attached=True), np.zeros(3))["outcome"] == "lift_shortfall"

def test_never_welded_bottle_is_a_grasp_failure():
    assert execute(_plan(), FakeRobot(bias=[0, 0, 0], lift=0.0, attached=False), np.zeros(3))["outcome"] == "grasp"

def test_single_ik_misses_keep_the_last_solution_and_many_fail():
    out = execute(_plan(), FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True, fail_steps=set(range(30, 33))), np.zeros(3))
    assert out["outcome"] == "done" and out["ik_miss"] == 3
    r = FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True, fail_steps=set(range(30, 30 + MAX_IK_MISS + 1)))
    assert execute(_plan(), r, np.zeros(3))["outcome"] == "ik"
```

- [ ] **Step 2: Run the tests to verify they fail** — `... test_g1_arena_ws3.py -q`; Expected: FAIL (no `ws3_exec`).

- [ ] **Step 3: Implement `execute` in `ws3_exec.py`** (the part the tests do not pin down):

```text
corr = (p=0, r=I); q = DEFAULT_Q29
cmd(k): left = plan.left[k]; right: R_cmd = corr.r @ R_k, palm_k = plan.right[k] @ [palm_off, 1],
        pos_cmd = palm_k + corr.p - R_cmd @ palm_off
for k in 0..N-1:
    q_k = robot.solve(cmd(k), q); None -> ik_miss += 1, consecutive += 1 (> MAX_IK_MISS -> "ik"), keep q
    robot.send(q, plan.hands[k], "track", k); robot.fallen() -> "sim"
    k == pre       -> stop(k, N_CORR_PRE, "hold_pre")
    k == close - 1 -> stop(k, N_CORR_CLOSE, "hold_close")   # plan.hands[close - 1] is still open
    k == lift_end  -> lift_gate(k)
stop(k, n, phase): for i in 0..n: send WAIT ticks of (q, plan.hands[k], phase, k); compare palm/wrist with the
    uncorrected palm target of step k; within TOL -> return; i == n -> "tracking"; corr' = corr_step(..., GAIN);
    q' = solve(cmd(k) with corr') -> None: "ik"; corr, q = corr', q'
lift_gate(k): for i in 0..N_CORR_LIFT: send up to WAIT ticks ("hold_lift", k), return as soon as attached() and
    lift_m() >= LIFT_OK_M; not attached() after the wait -> "grasp"; i == N_CORR_LIFT -> "lift_shortfall";
    corr.p[2] += GAIN * (LIFT_OK_M + LIFT_AIM_M - lift_m()); q = solve(cmd(k)) or "ik"
any end (done or failure): robot.finish(q, last hands sent)
```

- [ ] **Step 4: Run the tests to verify they pass** — all arena tests; Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws3_exec.py tests/datasets/test_g1_arena_ws3.py
git commit -m "g1 arena WS3: executor - correction stops with the hand open, lift gate, every tick sent"
```

### Task 3: `ws3_gen.py` — Isaac robot, trial loop, verdicts, assisted replay, summary

**Files:**
- Create: `examples/g1_dex3_training/arena_sonic/ws3_gen.py` (no Isaac import at module level, so the host tests can
  import `ArenaRobot`, `cause_of`, `summarize`, `replay_report`)
- Review Focus addition: a log whose `t` repeats would make `record_verdict` read the first row at every attach;
  `test_send_keeps_one_time_axis_and_rows_aligned` pins one 0.02 s step per row.
- Modify: `examples/g1_dex3_training/arena_sonic/handover_trials.py` (`Sim.place_bottle(xy_ref, yaw=0.0)`: the bottle
  turned by `yaw` plus the reference-to-robot yaw that `from_ref` returns)
- Test: `tests/datasets/test_g1_arena_ws3.py`

**Interfaces:**
- Consumes: Tasks 1-2; `handover_trials.Sim` (`SimpleNamespace(dex3_right_order="dataset", ref_root=None,
  jpeg_quality=90, grasp_mode="assisted")`), `Sim.record`, `Sim.record_hold` (it calls `assist.decide(touching,
  sim.last_hands)`), `Sim.hold_detectors`, `Sim.place_case`, `Sim.palms`, `Sim.pelvis`, `Sim.bottle_state`,
  `Sim.bottle_low_z`, `Sim._pose`; the settle and drain of `ws1_accept.one_trial`;
  `ws2_sources.record_verdict(npz, support_z, bottle_r, bottle_h)`.
- Produces:
  - `ArenaRobot(sim, env, term, ik, rec)` implementing `Robot`. `send(q29, hands14, phase, step)`, in this order:
    `env.step([q29, hands14])`; `sim.t += 0.02` (exactly once per tick, before anything is recorded);
    `applied = term.label78[0, 64:]`; `sim.last_hands = applied`; `sim.assist.apply()`; append the full `label78` row
    to `label78_all`. Then, only once the bottle is placed (`place_done` called): `sim.record(rec, phase)` (it writes
    `t` and `phase`: phase is recorded there only); `sim.record_hold(rec, holds)` (it writes `det_t` and calls
    `assist.decide` with `applied`); append `label78`, `ctl_token` (`label78[:64]`), `ctl_hands` (`applied`), `q43`
    (`[q29, hands14]`, the plan input), `decoded_token`, `step`. Settle ticks go through the same `send` (phase
    `"settle"`, step -1) and reach only `label78_all`. `place_done(holds)` marks the placement and sets
    `placed_tick = len(label78_all)`.
  - Time axis: `label78_all` has one row per tick from the first settle tick; `rec` rows start at the first tick after
    placement, so `rec` row i ↔ `label78_all[placed_tick + i]`. `t` rises by 0.02 s per row and `det_t[i] == t[i]`, so
    `record_verdict`'s `searchsorted` maps each detector row to its own tick.
  - CLI (Arena): `ws3_gen.py run --sources H5 --mode D0|D1|source [--source K] --trials N --seed S --out OUT
    --embodiment g1_sonic_joint --device cpu g1_sonic_handover`; `mode source` places the bottle at source K's own
    `xy_ref`, yaw 0, and uses source K.
  - CLI (Arena): `ws3_gen.py replay --log OUT/trial_NNN.npz --out DIR --embodiment g1_sonic --device cpu
    g1_sonic_handover` → `DIR/replay_NNN.json`.
  - CLI (numpy): `ws3_gen.py check OUT` → `OUT/ws3_summary.json`.
  - `cause_of(outcome: str, verdict: str | None) -> str` in {"ok", "ik", "tracking", "grasp", "lift_shortfall",
    "release", "sim"}: outcome "done": ok → ok; no_attach / far_attach / tilted → grasp; no_lift → lift_shortfall;
    no_release / reattach → release. Any other outcome is the cause.
  - `summarize(rows: list[dict]) -> dict`: per mode `{n, ok, rate, causes, by_x: {"x<=0.40": [ok, n], "x>0.40": [ok,
    n]}, case_clear_min_cm: [p5, p50]}`; every row's (x, y, cause) is in `trials.jsonl` for the report.
  - `replay_report(log: dict, rep: dict) -> dict`: `labels_identical` (row count and every row of the labels the
    replay sent equal the stored `label78`, exactly), `weld_identical` (`det_attached` equal on every row),
    `low_z_max_diff_cm`, `pass` = `labels_identical and weld_identical`; `low_z_max_diff_cm <= 0.2` is reported as
    `strict_z`, not part of `pass`.
  - Per trial in OUT: `trial_NNN.npz` (the `rec` arrays + `label78_all` from the first settle tick + `info` JSON with
    the case pose and the full bottle pose (position + quaternion) at placement, `placed_tick`, the source and the
    placement), one line in `trials.jsonl`: `trial, mode, xy_ref, yaw_deg, source, outcome, verdict, cause, stop,
    corr_cm, ik_miss, hold_ticks, case_clear_min_cm`.

- [ ] **Step 1: Write the failing tests** (`FakeSim.record` / `record_hold` append `sim.t` to `t` / `det_t` and
  `phase` to `phase`, and call `assist.decide(sim.last_hands)`, like `Sim`)

```python
def test_send_keeps_one_time_axis_and_rows_aligned():
    env, term, sim = FakeEnv(lag=1), FakeTerm(), FakeSim()
    rec = {}
    robot = ArenaRobot(sim, env, term, ik=None, rec=rec)
    for _ in range(3):
        robot.send(np.zeros(29), np.zeros(14), "settle", -1)  # before placement: label78_all only
    robot.place_done(holds=object())
    for k in range(4):
        robot.send(np.zeros(29), np.full(14, k), "track", k)
    assert len(robot.label78_all) == 7 and robot.placed_tick == 3
    assert np.allclose(np.diff(rec["t"]), 0.02) and np.allclose(rec["det_t"], rec["t"]) and len(rec["phase"]) == 4
    assert len(rec["ctl_hands"]) == len(rec["det_t"]) == 4
    for i in range(4):  # ctl_hands[i] is what the term applied on the tick of det_t[i]
        assert np.allclose(rec["ctl_hands"][i], robot.label78_all[3 + i][64:])

def test_send_uses_the_applied_hands_for_weld_and_log():
    env, term, sim = FakeEnv(lag=1), FakeTerm(), FakeSim()  # term.label78 hands = the hands sent one tick earlier
    rec = {}
    robot = ArenaRobot(sim, env, term, ik=None, rec=rec)
    robot.place_done(holds=object())
    closed, opened = np.r_[np.zeros(10), np.ones(4)], np.zeros(14)
    robot.send(np.zeros(29), closed, "track", 0)
    robot.send(np.zeros(29), opened, "track", 1)  # the plan opens; the stream still applies closed
    assert np.allclose(sim.assist.decided[-1], closed)  # the weld saw the applied (closed) hands
    assert np.allclose(rec["ctl_hands"][1], closed) and np.allclose(rec["q43"][1][29:], opened)
    assert np.allclose(rec["label78"][1][64:], closed)

def test_cause_of_maps_outcomes_and_verdicts():
    assert cause_of("done", "ok") == "ok"
    assert {cause_of("done", v) for v in ("no_attach", "far_attach", "tilted")} == {"grasp"}
    assert cause_of("done", "no_lift") == "lift_shortfall"
    assert {cause_of("done", v) for v in ("no_release", "reattach")} == {"release"}
    assert cause_of("tracking", None) == "tracking" and cause_of("grasp", "no_attach") == "grasp"

def test_summarize_counts_causes_and_x_band():
    rows = [dict(mode="D0", cause="ok", xy_ref=[0.33, 0], case_clear_min_cm=4.0),
            dict(mode="D0", cause="grasp", xy_ref=[0.45, 0], case_clear_min_cm=1.0),
            dict(mode="D1", cause="ik", xy_ref=[0.60, 0.1], case_clear_min_cm=6.0)]
    s = summarize(rows)
    assert s["D0"]["n"] == 2 and s["D0"]["rate"] == 0.5 and s["D0"]["causes"] == {"ok": 1, "grasp": 1}
    assert s["D0"]["by_x"] == {"x<=0.40": [1, 1], "x>0.40": [0, 1]} and s["D1"]["causes"] == {"ik": 1}

def test_replay_report_separates_label_integrity_from_reproduction():
    lab = np.arange(20.0).reshape(5, 4)
    log = dict(label78_all=lab, det_attached=np.array([0, 1, 1, 0, 0], bool), low_z=np.zeros(5))
    ok = replay_report(log, dict(labels_sent=lab.copy(), det_attached=log["det_attached"].copy(), low_z=np.full(5, 0.001)))
    assert ok["pass"] and ok["strict_z"] and ok["low_z_max_diff_cm"] == pytest.approx(0.1)
    short = replay_report(log, dict(labels_sent=lab[:4], det_attached=log["det_attached"][:4], low_z=np.zeros(4)))
    assert not short["labels_identical"] and not short["pass"]
    weld = replay_report(log, dict(labels_sent=lab.copy(), det_attached=np.array([0, 1, 0, 0, 0], bool), low_z=np.zeros(5)))
    assert weld["labels_identical"] and not weld["weld_identical"] and not weld["pass"]
```

- [ ] **Step 2: Run them to verify they fail** — `... -k "time_axis or applied_hands or cause_of or summarize or replay_report"`;
  Expected: FAIL (no `ws3_gen`).

- [ ] **Step 3: Implement `ws3_gen.py`**
  - `ArenaRobot.solve`: each target through `env_pose_to_pelvis` at the current `sim.pelvis()`, then `G1IK.solve`
    (warm start). `wrist`/`palm`: `sim` body poses (env frame); `lift_m`: `sim.bottle_low_z() - TABLE_TOP_Z`;
    `attached`: `sim.assist.attached(1)`; `fallen`: pelvis z < 0.5 m; `finish`: `term.finish()` then `send` the last
    command until `term.pending()` is empty, plus one tick (as `ws1_accept.one_trial.finish`).
  - Trial: `env.reset()`, `sim.park()` (case and bottle parked), settle (`ws1_accept.SETTLE` ticks of `DEFAULT_Q29`,
    open hands) via `send`, then between two ticks `place_case` and `place_bottle(xy, yaw)`; log the full case and
    bottle poses (position + quaternion) and `placed_tick`; `robot.place_done(holds)`; `fns.select` (or source K),
    `build_plan` from the measured wrists, `execute`, save, `record_verdict(npz, TABLE_TOP_Z, BOTTLE_R, BOTTLE_H)`,
    `cause_of`, one `trials.jsonl` line. `palm_off` = the palm point in the right wrist frame from
    `G1IK.fk(DEFAULT_Q29)` (as `ws1_accept.run`).
  - `replay`: token mode (`g1_sonic`), same `Sim` (assisted). `env.reset()`, `sim.park()` (case and bottle parked, as
    in the generation); send every row of `label78_all` in order from the first settle tick; right before the
    `env.step()` of tick `placed_tick`, restore the case and the bottle together at their logged full poses (the same
    tick boundary as the generation); on every tick the same order as `send` (`env.step(label)`, `sim.t += 0.02`,
    `sim.last_hands = label[64:]`, `assist.apply()`, then after placement `record` and `record_hold`), and keep what
    the term received (`labels_sent`). Then `replay_report`.
  - `check`: `summarize` over `trials.jsonl` → `ws3_summary.json`, printed.

- [ ] **Step 4: Run the tests** — all arena tests; Expected: PASS.

- [ ] **Step 5: Smoke run (Isaac, workstation GPU 1)** — 1 trial `--mode source --source 0`, then 2 trials D0 seed 0,
  then `replay` of the source trial and of one D0 trial, then `check`, in one `arena_run.sh` call (outputs
  `/eval/ws3_smoke_src`, `/eval/ws3_smoke_d0`, `/eval/ws3_smoke_replay`).
  Expected:
  - the source trial's cause is `ok` (it lifts and releases at its own spot; if not, stop and debug before the gate
    run: two failures that end at `hold_pre` must not count as a working pipeline);
  - every log has `hold_pre` rows and a cause;
  - replay: `labels_identical` and `weld_identical` true for both; `low_z_max_diff_cm` reported (target ≤ 0.2).

- [ ] **Step 6: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws3_gen.py examples/g1_dex3_training/arena_sonic/handover_trials.py tests/datasets/test_g1_arena_ws3.py
git commit -m "g1 arena WS3: Isaac generator loop, applied-hand weld, assisted replay, summary"
```

### Task 4: Gate run (D0, D1) and report

**Files:**
- Modify: `docs/research/2026-11-25-g1-staged-synthetic-data-design.md` (new section "WS3 result"),
  `docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan.md` and `-ko.md` (WS3 line)

- [ ] **Step 1: Run** D0 and D1, 50 trials each, seed 0, workstation GPU 1, in one `arena_run.sh` call that ends with
  `check` (outputs `/eval/ws3_d0`, `/eval/ws3_d1`).
  Expected: 100 lines in `trials.jsonl` overall; every `cause` in {ok, ik, tracking, grasp, lift_shortfall, release, sim}.
- [ ] **Step 2: Replay 3 successful D0 trials** (Task 3 `replay`). Expected: `labels_identical` and `weld_identical`
  true for all 3; `low_z_max_diff_cm` reported.
- [ ] **Step 3: Write the report** — per mode: successes / trials and the conditions next to MoMaGen's 63 % at D0
  (different robot, grasp mode, scene and trial count; 1 trial = 2 percentage points); causes; a table of (x, y) and
  cause per failure; the palm error before each correction; hold ticks per trial; `case_clear_min_cm` as a diagnostic;
  the assisted-grasp caveat (#66); and what the numbers suggest for WS4 (stance) and for the tolerances. Gate: the
  report exists and every failure has a cause; the next step is decided with the user.
- [ ] **Step 4: Commit**

```bash
git add docs/research/2026-11-25-g1-staged-synthetic-data-design.md docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan*.md
git commit -m "g1 arena docs: WS3 generation result (D0, D1) with failure causes"
```
