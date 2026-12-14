# G1 WS4 Stance Sampling and Feasibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each of WS3's 50 D1 bottle placements, choose a robot stance in front of the case that passes
collision, head-camera FOV inclusion and IK-reach checks (MoMaGen's base-pose sampling, ported), then run the WS3
generator from that stance and compare the outcome with WS3's fixed stance, placement by placement.

**Architecture:** An offline checker (`ws4_stance.py`, no Isaac) samples stance candidates on a band in front of the
near edge, filters them by footprint collision and head-camera FOV inclusion, ranks them by how close the bottle
lands to a source demo's bottle (relative to the robot), and accepts the first one whose WS3 plan solves by IK. It
writes one row per placement to `stances.jsonl`. The Isaac run is `ws3_gen.py run --stances stances.jsonl`. It
applies a stance by placing the case and the bottle relative to the stance (`Sim.stance`) instead of moving the robot,
and it uses the checker's source. A placement without a stance is a failure with cause `no_stance`, and no
simulation runs for it. A `compare` command pairs the WS4 and WS3 rows by trial.

**Tech Stack:** Python 3.12, numpy, Pinocchio/Pink (`G1IK`), AutoData 415b9fd (transform, selection), Isaac Lab-Arena
(`g1_sonic_handover`, `g1_sonic_joint`), pytest.

**Spec:** `docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan.md` (WS4 entry) and the user's
2026-12-14 decisions and the plan review of 2026-12-14 (below). Results so far: `docs/research/2026-11-25-g1-staged-synthetic-data-design.md`, "WS3
result".

## Global Constraints

- Same 50 D1 placements as WS3: `sample_placement(np.random.default_rng([0, trial]), srcs, "D1")` for trials 0–49
  (seed 0). Paired comparison against `/eval/ws3_d1/trials.jsonl`.
- A placement without a feasible stance counts as a failure (cause `no_stance`), in every rate.
- Primary metric: the fixed 6 cm attach line (`cause == "ok"`). Secondary: `ok_no_line`. Report both.
- The stance is applied by teleport: the robot settles at the reference root as in WS3, and the case and bottle are
  placed relative to the stance. No walking (WS5).
- The table height is fixed (0.845 m case top). No squat heights in this plan.
- One trial per Isaac process; workstation Isaac runs go through `arena_run.sh` with `ARENA_GPU=1` (GPU 0 belongs to
  others). No personal paths, names or hosts in committed files.
- Commit or push only as the plan's commit steps say; issues and PRs go to caisarl76/lerobot only, never `origin`.
- Python through `uv run`; Isaac and AutoData code in the `isaaclab_arena` container, as in WS3.
- Base branch: `feat/g1-arena-ws3-gen` (PR #68, not merged yet; keep it separate and unmerged until its code review
  is complete). New branch `feat/g1-arena-ws4-stance`.
- The bottle and the case move with the stance as full planar poses: position and yaw. The bottle yaw seen by the
  robot is `bottle_yaw_ref + REF_ROOT_yaw − stance_yaw` (in the reference-robot view the checker uses).
- The camera check is **camera FOV inclusion** (the bottle centre and top project inside the image). Occlusion by
  the hand or arm is not checked; reports use this name.
- The result is the combined effect of stance and source selection: every WS4 row records `ws3_source` (from the WS3
  row) and `source` (the checker's).
- Execution stop: after Task 3's Isaac smoke, stop and report for review before the Task 4 gate run.
- Gate thresholds (Task 4) are fixed before the first gate run and not changed after it.

## Review Focus

1. Placement drift: the WS4 run must reproduce WS3's bottle xy and yaw per trial exactly (the stance RNG must not
   consume the placement RNG). Pinned by `test_d1_placements_match_ws3` (Task 1).
2. Stance = reference root must change nothing: `Sim.from_ref` with the default stance equals WS3's mapping. Pinned
   by `test_default_stance_is_the_reference_mapping` (Task 3).
3. Sign errors in the stance frame: moving the stance 10 cm toward the case must bring the bottle 10 cm closer in
   the robot frame. Pinned by `test_stance_closer_moves_bottle_closer` (Task 1) and
   `test_stance_shift_moves_case_and_bottle_together` (Task 3).
4. A `no_stance` placement silently dropped from a rate (the denominator must stay 50). Pinned by
   `test_no_stance_counts_as_failure` (Task 3) and `test_paired_counts_every_trial` (Task 4).
5. The run re-selecting a source that differs from the one the checker verified. Pinned by
   `test_run_uses_the_checked_source` (Task 3).
6. A turned stance: at ±30 deg the checker's bottle and case poses (xy and yaw) must equal what the Sim places, and
   the wrist targets must follow the turned bottle. Pinned by `test_checker_and_sim_agree_on_turned_stance` (Task 3)
   and `test_wrist_targets_follow_the_turned_bottle` (Task 2).

---

## File Structure

- Create `examples/g1_dex3_training/arena_sonic/ws4_stance.py`: stance geometry, checks, chooser, `stances` and
  `compare` CLI.
- Modify `examples/g1_dex3_training/arena_sonic/g1_ik.py`: `G1IK.frame(q_motor29, name) -> 4x4` (pelvis frame).
- Modify `examples/g1_dex3_training/arena_sonic/handover_trials.py`: `Sim.stance` used by `from_ref`;
  `place_case` stays at the reference robot's table.
- Modify `examples/g1_dex3_training/arena_sonic/ws3_gen.py`: `run --stances PATH`.
- Test: `tests/datasets/test_g1_arena_ws4.py` (new).
- Docs (Task 4): the design doc gets a "WS4 result" section; the master plan WS4 line (EN and KO).

Frames: the **reference world** is the frame of WS3's `xy_ref` (case fixed in it, reference robot at
`REF_ROOT = (0.010, -0.009, 1.5 deg)`). A stance is `(x, y, yaw)` of the pelvis in the reference world.

---

### Task 1: Stance geometry (candidates, footprint, visibility, ranking)

**Files:**
- Create: `examples/g1_dex3_training/arena_sonic/ws4_stance.py`
- Modify: `examples/g1_dex3_training/arena_sonic/g1_ik.py` (`frame`)
- Test: `tests/datasets/test_g1_arena_ws4.py`

**Interfaces:**
- Consumes: `ws3_core.case_top_ref`, `ws3_core.sample_placement`, `ws3_core.Source.xy_ref`,
  `handover_trials.REF_ROOT`, `handover_trials.GAP_M`, `isaac_scene.CASE`, `cameras/d435i_head.json`.
- Produces:
  - constants `GAP_MIN_M = 0.05`, `GAP_MAX_M = GAP_M` (0.20), `TORSO_FRONT_M = 0.08`,
    `FOOT_BOX = (-0.15, 0.08, -0.22, 0.22)` (x0, x1, y0, y1 in the stance frame), `N_CAND = 64`,
    `Y_SPREAD_M = 0.20`, `YAW_NOISE_DEG = 10.0`, `YAW_MAX_DEG = 30.0`, `VIS_MARGIN_PX = 20`, `PELVIS_Z = 0.7674`.
  - `case_rect_ref() -> tuple[float, float, float, float]`: the case footprint (x0, x1, y0, y1) in the reference world
    (near edge `REF_ROOT[0] + TORSO_FRONT_M + GAP_M`, depth `CASE[0]`, width `CASE[1]` about `REF_ROOT[1]`).
  - `candidates(rng, bottle_xy) -> np.ndarray` shape (N_CAND, 3): root x = near edge − TORSO_FRONT_M −
    U(GAP_MIN_M, GAP_MAX_M); y = bottle y + U(±Y_SPREAD_M); yaw = heading to the bottle + U(±YAW_NOISE_DEG), clipped
    to ±YAW_MAX_DEG.
  - `footprint_clear(stance) -> bool`: the FOOT_BOX turned by the stance yaw keeps ≥ GAP_MIN_M from the case rectangle.
  - `seen_from(stance, pose_xyyaw, ref=REF_ROOT) -> np.ndarray` (x, y, yaw): a planar pose of the reference world
    as the robot at `ref` would see it if it stood at `stance` (`T_ref @ inv(T_stance) @ T_pose`); the yaw is
    `yaw + ref_yaw − stance_yaw`. Used for the bottle (with its sampled yaw) and the case.
  - `rank(stances, bottle_xy, sources) -> np.ndarray`: candidate indices sorted by
    `min_s ||seen_from(stance, (bottle_xy, 0))[:2] − s.xy_ref||`.
  - `in_fov(T_cam_world, points_world) -> bool` (camera FOV inclusion, no occlusion): every point in front of the
    camera and inside the 640x480 image with
    VIS_MARGIN_PX. `T_cam_world` is the camera pose: `torso_link` pose @ the JSON mount (`pos`, `rot_wxyz`), Isaac's
    `convention="world"` as in `g1_sonic.py` (camera looks along its +x, +z up; the mount pitches it 47.6 deg down).
    A point (x, y, z) in the camera frame projects to `u = cx − fx·y/x`, `v = cy − fy·z/x`; it is seen when
    x > 0.05 m and the pixel is ≥ VIS_MARGIN_PX inside 640x480.
  - `G1IK.frame(q_motor29, name: str) -> np.ndarray` (4x4 in the pelvis frame), e.g. `"torso_link"`.

- [ ] **Step 1: Write the failing tests** in `tests/datasets/test_g1_arena_ws4.py`:

```python
def test_d1_placements_match_ws3():
    # recorded WS3 D1 rows (seed 0): trial -> (x_ref, y_ref, yaw_deg)
    want = {0: (0.4228, -0.1605, 4.109), 9: (0.7482, -0.0964, 2.013), 49: (0.5802, 0.132, -0.854)}
    srcs = _sources_stub()  # sample_placement("D1") reads only len(sources) for D0; D1 ignores them
    for t, (x, y, yaw) in want.items():
        px, py, pyaw = sample_placement(np.random.default_rng([0, t]), srcs, "D1")
        assert (round(px, 4), round(py, 4), round(np.degrees(pyaw), 3)) == (x, y, yaw)

def test_candidates_stay_on_the_band():
    c = candidates(np.random.default_rng(0), (0.6, 0.05))
    edge = case_rect_ref()[0]
    gap = edge - TORSO_FRONT_M - c[:, 0]
    assert c.shape == (N_CAND, 3) and gap.min() >= GAP_MIN_M - 1e-9 and gap.max() <= GAP_MAX_M + 1e-9
    assert np.abs(np.degrees(c[:, 2])).max() <= YAW_MAX_DEG + 1e-9

def test_footprint_rejects_a_stance_inside_the_case():
    x0 = case_rect_ref()[0]
    assert footprint_clear((x0 - TORSO_FRONT_M - 0.10, 0.0, 0.0))
    assert not footprint_clear((x0 - TORSO_FRONT_M + 0.02, 0.0, 0.0))
    assert not footprint_clear((x0 - TORSO_FRONT_M - 0.06, 0.0, np.radians(30)))  # turned: the box corner reaches in

def test_stance_closer_moves_bottle_closer():
    ref = tuple(REF_ROOT)
    a = seen_from(ref, (0.6, 0.0, 0.2), ref)
    b = seen_from((ref[0] + 0.10, ref[1], ref[2]), (0.6, 0.0, 0.2), ref)
    assert np.allclose(a, (0.6, 0.0, 0.2)) and b[0] == pytest.approx(0.5, abs=1e-9) and b[2] == pytest.approx(0.2)

@pytest.mark.parametrize("deg", [-30.0, 30.0])
def test_turned_stance_turns_the_bottle(deg):
    ref = tuple(REF_ROOT)
    st = (ref[0], ref[1], ref[2] + np.radians(deg))
    s = seen_from(st, (0.6, 0.1, 0.2), ref)
    assert s[2] == pytest.approx(0.2 - np.radians(deg))  # bottle_yaw_ref + ref_yaw - stance_yaw
    assert np.hypot(*(s[:2] - ref[:2])) == pytest.approx(np.hypot(0.6 - ref[0], 0.1 - ref[1]))  # distance kept

def test_rank_prefers_the_source_like_view():
    srcs = [SimpleNamespace(xy_ref=np.array([0.40, 0.0]))]
    near = (REF_ROOT[0] + 0.20, REF_ROOT[1], REF_ROOT[2])  # bottle at 0.6 seen at 0.4: matches the source
    assert list(rank(np.array([REF_ROOT, near]), (0.6, 0.0), srcs)) == [1, 0]

def test_in_fov_rejects_points_behind_or_outside():
    T = np.eye(4)
    assert in_fov(T, [_ahead(1.0)]) and not in_fov(T, [_ahead(-1.0)]) and not in_fov(T, [_ahead(1.0, side=5.0)])

def test_frame_torso_moves_with_the_waist(ik):
    q = DEFAULT_Q29.copy(); a = ik.frame(q, "torso_link"); q[12] += 0.3  # waist yaw
    assert not np.allclose(ik.frame(q, "torso_link")[:3, :3], a[:3, :3])
```

(`_sources_stub`, `_ahead(dist, side=0)` — the world point `(dist, side, 0)` for the identity camera pose —
and the `ik` fixture, skipped without pinocchio as in `test_g1_arena_ik.py`, are test helpers.)

- [ ] **Step 2: Run to verify they fail**

Run: `env -u PYTHONPATH uv run --with h5py --with pin --with pin-pink==3.3.0 --with daqp==0.8.5 pytest -p no:launch_testing tests/datasets/test_g1_arena_ws4.py -q`
Expected: FAIL — `ModuleNotFoundError: ws4_stance` (and `frame` missing).

- [ ] **Step 3: Implement** the Interfaces above in `ws4_stance.py` and `G1IK.frame` (Pinocchio
  `framesForwardKinematics` on the reduced model, `oMf[name].homogeneous`). `footprint_clear`: distance between the
  turned box polygon and the case rectangle (corner-to-rectangle distances plus a "rect corner inside box" test is
  enough; no new dependency).

- [ ] **Step 4: Run the tests** (same command). Expected: PASS; then the whole arena set
  `... pytest -p no:launch_testing tests/datasets -q -k g1_arena`: all pass.

- [ ] **Step 5: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws4_stance.py examples/g1_dex3_training/arena_sonic/g1_ik.py tests/datasets/test_g1_arena_ws4.py
git commit -m "g1 arena WS4: stance candidates, footprint and head-camera checks, source-like ranking"
```

### Task 2: Reach check, chooser and `stances` command

**Files:**
- Modify: `examples/g1_dex3_training/arena_sonic/ws4_stance.py`
- Test: `tests/datasets/test_g1_arena_ws4.py`

**Interfaces:**
- Consumes: Task 1; `ws3_core.build_plan`, `ws3_core.autodata_fns`, `ws3_core.load_sources`, `ws3_core.planar`,
  `G1IK.solve(..., stream=True)`, `G1IK.fk`.
- Produces:
  - Initialisation as in the executor: IK starts from `DEFAULT_Q29`; the plan's start wrists are
    `fk(DEFAULT_Q29)` placed at the reference pelvis (the robot settles on `DEFAULT_Q29`; WS3 measures them at
    placement).
  - `N_IK = 8`, `REACH_STRIDE = 5`, `MAX_DQ` from `ws3_exec` (0.25 rad).
  - `reach(plan, ik, stride) -> tuple[bool, np.ndarray | None, int | None]`: streamed IK (`stream=True`) over plan
    rows `0..lift_end` with the given stride, always including rows `pre`, `close − 1`, `close` and `lift_end`, from
    `DEFAULT_Q29`. Every solve must meet G1IK's success (5 mm / 0.05 rad); with `stride == 1` a joint step above
    MAX_DQ also fails (the executor counts it as an IK miss). Returns (ok, q at row `pre`, first failing row). Targets
    go to the pelvis frame of the reference robot (pelvis at `(REF_ROOT[0], REF_ROOT[1], PELVIS_Z)`, yaw
    `REF_ROOT[2]`).
  - Screening uses `stride=REACH_STRIDE`; the first candidate that passes screening and FOV is re-checked with
    `stride=1` before it is accepted; a failed re-check moves on to the next candidate (counted in N_IK).
  - What the checker does not model (stated in the report): the executor's feedback corrections (palm and height
    stops) and SONIC tracking. A passing check means the open-loop plan is reachable, not that the executed joint path
    matches.
  - `choose(bottle_xy, bottle_yaw, srcs, fns, ik, rng) -> dict`: candidates → `footprint_clear` → `rank` → for the
    first N_IK in rank order: source = `fns.select(srcs, bottle_pose_seen, rng)`, `build_plan(..., root=planar(REF))`,
    `reach(stride=REACH_STRIDE)`, `in_fov` of the bottle centre and top centre from the head camera at the `pre`
    solution, then `reach(stride=1)`. The bottle pose given to `fns.select` and `build_plan` is the full
    `seen_from(stance, (x, y, yaw))` pose at the table-top height. Returns
    `{"stance": [x, y, yaw] | None, "source": name | None, "reason": "ok" | "no_clear" | "no_reach" | "not_in_fov"
    | "no_reach_stride1", "n_clear": int, "n_tried": int, "fail_row": int | None}`. The reason of a failed placement
    is the check the best-ranked candidate failed, and the row records that the search covered N_CAND candidates
    and N_IK reach tries ("no stance within the searched candidates", not "no stance exists").
  - `write_stances(srcs, out: Path, seed: int, trials: list[int], choose_fn) -> None` (`choose_fn(bottle_xy,
    bottle_yaw, rng)`, `choose` with `srcs, fns, ik` bound) and the CLI
    `python ws4_stance.py stances SOURCES_H5 OUT_JSONL --seed 0 --trials 50` around it: per trial
    `rng_place = default_rng([seed, trial])` → `sample_placement(..., "D1")` (exactly as WS3); stance RNG
    `default_rng([seed, trial, 1])`; one JSON row `{"trial", "xy_ref", "yaw_deg", **choose(...)}` per trial.

- [ ] **Step 1: Write the failing tests**

```python
def test_reach_fails_far_and_passes_near(ik, plan_at):
    assert not reach(plan_at(0.75), ik, REACH_STRIDE)[0]   # WS3 D1 trial 9 region: all ik failures were past x 0.65
    assert reach(plan_at(0.40), ik, 1)[0]

def test_reach_always_checks_the_stop_rows(ik, plan_at, monkeypatch):
    plan = plan_at(0.40)
    rows = []
    monkeypatch.setattr(ik, "solve", _recording_solve(ik.solve, rows))
    reach(plan, ik, REACH_STRIDE)
    assert {plan.pre, plan.close - 1, plan.close, plan.lift_end} <= set(rows)

@pytest.mark.parametrize("deg", [-30.0, 30.0])
def test_wrist_targets_follow_the_turned_bottle(deg, plan_at_pose):
    # the pre-grasp wrist target in the bottle frame is the same whatever the stance yaw
    a = plan_at_pose((0.45, 0.0, 0.0))
    b = plan_at_pose((0.45, 0.0, np.radians(deg)))
    rel = lambda p, yaw: np.linalg.inv(_bottle_T(0.45, 0.0, yaw)) @ p.right[p.pre]
    assert np.allclose(rel(a, 0.0), rel(b, np.radians(deg)), atol=1e-6)

def test_choose_reports_no_stance_for_an_unreachable_bottle(ik, srcs_fns):
    out = choose((10.0, 0.0), 0.0, *srcs_fns, ik, np.random.default_rng(0))
    assert out["stance"] is None and out["source"] is None and out["reason"] in {"no_clear", "no_reach"}

def test_stances_rows_keep_the_ws3_placement(tmp_path):
    seen = []
    def fake_choose(bottle_xy, bottle_yaw, rng):
        seen.append(rng.random())  # the stance RNG is separate: drawing from it must not move the placement
        return {"stance": None, "source": None, "reason": "no_clear", "n_clear": 0, "n_tried": 0}
    out = tmp_path / "s.jsonl"
    write_stances(_sources_stub(), out, seed=0, trials=[0, 9], choose_fn=fake_choose)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [(r["trial"], r["xy_ref"], r["yaw_deg"]) for r in rows] == [
        (0, [0.4228, -0.1605], 4.109), (9, [0.7482, -0.0964], 2.013)]
```

(`plan_at(x)` and `plan_at_pose((x, y, yaw))` build a WS3 plan for a source demo moved to that bottle pose with the
real AutoData transform when importable, else the doubles of `test_g1_arena_ws3.py`; `_recording_solve` wraps
`solve` and records the row index the caller passes through a contextvar or a row counter; needs pinocchio — skip
without it.)

- [ ] **Step 2: Run to verify they fail.** Expected: FAIL (`reach`, `choose` not defined).
- [ ] **Step 3: Implement** `reach`, `choose`, the `stances` CLI.
- [ ] **Step 4: Run the tests.** Expected: PASS; arena set all pass.
- [ ] **Step 5: Offline run in the container** (no GPU; the `check_plans` command of WS3 with
  `python /code/arena_sonic/ws4_stance.py stances /eval/ws2_record/bottle_right.hdf5 /eval/ws4_d1/stances.jsonl --seed 0 --trials 50`).
  Expected: 50 rows; `xy_ref`/`yaw_deg` equal `/eval/ws3_d1/trials.jsonl` per trial; counts per reason printed;
  stance coverage reported (accepted / 50). A trial with x_ref ≤ 0.55 that has no stance is a bug to debug before
  Task 3.
- [ ] **Step 6: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws4_stance.py tests/datasets/test_g1_arena_ws4.py
git commit -m "g1 arena WS4: IK reach over the WS3 plan, stance chooser, stances for the 50 D1 placements"
```

### Task 3: Teleport stance in the Isaac run

**Files:**
- Modify: `examples/g1_dex3_training/arena_sonic/handover_trials.py` (`Sim.stance`, `from_ref`, `place_case`)
- Modify: `examples/g1_dex3_training/arena_sonic/ws3_gen.py` (`run --stances`)
- Test: `tests/datasets/test_g1_arena_ws4.py`

**Interfaces:**
- Consumes: Task 2's `stances.jsonl` rows.
- Produces:
  - `Sim.stance: tuple[float, float, float]` (reference world), default `self.ref_root`. `from_ref(xy)` maps a
    reference-world point to the robot as if the robot stood at `stance` (replace `ref_root` by `stance` in its
    relative step). `place_case` keeps the case at the reference robot's table (`edge = self.ref_root[0] + 0.08 +
    GAP_M`) and places it with `from_ref`, so the case moves with the stance exactly like the bottle.
  - `run --stances PATH [--ws3 WS3_TRIALS_JSONL]`: per trial, the row with that trial number; the run refuses a row
    whose `xy_ref`/`yaw_deg` differ from the sampled placement. `stance is None` → no simulation; write a
    `trials.jsonl` row with `outcome "no_stance"`, `verdict "no_attach"`, `verdict_no_line "no_attach"`,
    `cause "no_stance"` and the placement. Otherwise set `sim.stance`, use the row's `source` (no `fns.select`
    call), and run the trial as in WS3. Every row gets `"stance"`, `"stance_reason"` and `"ws3_source"` (from the
    WS3 row of that trial when `--ws3` is given).
  - `cause_of("no_stance", ...) == "no_stance"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_default_stance_is_the_reference_mapping():
    sim = _sim_stub(root=(0.02, -0.01, np.radians(2.0)))
    want = sim.from_ref((0.6, 0.1))
    sim.stance = sim.ref_root
    assert np.allclose(sim.from_ref((0.6, 0.1))[0], want[0])

def test_stance_shift_moves_case_and_bottle_together():
    sim = _sim_stub(root=REF_ROOT)
    a_case, a_bottle = sim.from_ref((0.8, 0.0))[0], sim.from_ref((0.6, 0.1))[0]
    sim.stance = (REF_ROOT[0] + 0.1, REF_ROOT[1], REF_ROOT[2])
    b_case, b_bottle = sim.from_ref((0.8, 0.0))[0], sim.from_ref((0.6, 0.1))[0]
    assert np.allclose(b_case - a_case, (-0.1, 0.0)) and np.allclose(b_bottle - a_bottle, (-0.1, 0.0))

def test_no_stance_counts_as_failure():
    rows = [{"mode": "D1", "trial": 0, "outcome": "no_stance", "cause": "no_stance", "verdict": "no_attach",
             "verdict_no_line": "no_attach", "xy_ref": [0.75, 0]},
            {"mode": "D1", "trial": 1, "outcome": "done", "cause": "ok", "verdict": "ok", "verdict_no_line": "ok",
             "xy_ref": [0.4, 0]}]
    s = summarize(rows)["D1"]
    assert s["n"] == 2 and s["ok"] == 1 and s["ok_no_line"] == 1 and s["causes"]["no_stance"] == 1

@pytest.mark.parametrize("deg", [-30.0, 30.0])
def test_checker_and_sim_agree_on_turned_stance(deg):
    # robot settled slightly off the reference root, as in the sim
    sim = _sim_stub(root=(REF_ROOT[0] + 0.004, REF_ROOT[1] - 0.003, REF_ROOT[2] + np.radians(0.5)))
    st = (REF_ROOT[0] + 0.05, REF_ROOT[1] + 0.08, REF_ROOT[2] + np.radians(deg))
    sim.stance = st
    for pose in [(0.6, 0.1, 0.2), (case_rect_ref()[0] + CASE[0] / 2, REF_ROOT[1], 0.0)]:  # bottle, case
        xy, dyaw = sim.from_ref(pose[:2])
        got = _relative_to_root(sim.root_pose2d(), (xy[0], xy[1], pose[2] + dyaw))  # what the sim robot sees
        want = _relative_to_root(REF_ROOT, seen_from(st, pose))                       # what the checker used
        assert np.allclose(got, want, atol=1e-9)

def test_run_uses_the_checked_source():
    srcs = [SimpleNamespace(name="demo_0"), SimpleNamespace(name="demo_7")]
    fns = SimpleNamespace(select=lambda *a: pytest.fail("select must not run with a stance row"))
    assert pick_source({"stance": [0.1, 0.0, 0.0], "source": "demo_7"}, srcs, fns, None, None) == 1
    fns_ws3 = SimpleNamespace(select=lambda srcs, bottle, rng: 0)
    assert pick_source(None, srcs, fns_ws3, None, None) == 0  # no --stances: WS3's selection
```

(`_sim_stub` builds a `handover_trials.Sim` via `object.__new__` with `ref_root`, `stance` and `root_pose2d`
patched. `ws3_gen.pick_source(row, srcs, fns, bottle, rng) -> int` is the source step of `run`.)

- [ ] **Step 2: Run to verify they fail.** Expected: FAIL (`stance` ignored; `no_stance` unknown).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS; arena set all pass.
- [ ] **Step 5: Isaac smoke (GPU 1, one process per trial):** `run --mode D1 --stances /eval/ws4_d1/stances.jsonl
  --first T --trials 1 --seed 0 --out /eval/ws4_smoke` for T = 9 (WS3 `ik`), 49 (WS3 `tracking`) and 0 (WS3
  `grasp`), then `replay` of one finished trial.
  Expected: each finished row has a cause; the bottle in the robot frame at placement equals the checker's
  `seen_from` within 1 cm and 1 deg (from the logged root and bottle poses, as WS3 logs them); the replay passes
  (`labels_identical`, `weld_identical`).
- [ ] **Step 6: Stop for review.** Report the offline stance results (coverage, reasons, stance spread) and the
  smoke results, with a fresh whole-branch reviewer's findings. The Task 4 gate run starts only after the user's
  review.
- [ ] **Step 7: Commit** (before Step 6's report)

```bash
git add examples/g1_dex3_training/arena_sonic/handover_trials.py examples/g1_dex3_training/arena_sonic/ws3_gen.py tests/datasets/test_g1_arena_ws4.py
git commit -m "g1 arena WS4: teleport stance (case and bottle placed relative to it), run --stances, no_stance rows"
```

### Task 3b: Arms tucked before the case appears, leg clearance (checkpoint review 2026-12-14, C1 and I1)

User decisions 2026-12-14: fix the spawn collision before regenerating stances (hands clear of the case when it
appears; the checker starts from the same pose); record the 37/50 coverage as a failed gate and still run the other
metrics on the accepted stances for information.

**Files:** `g1_ik.py` (`TUCK_Q29`), `ws4_stance.py` (start pose, `FOOT_BOX`, `FOOT_CLEAR_M`), `ws3_exec.py`
(`execute(..., q0)`), `ws3_gen.py` (`start_pose`), `tests/datasets/test_g1_arena_ws4.py`.

**Interfaces:**
- `TUCK_Q29`: `DEFAULT_Q29` with shoulder pitch 0.3 and elbow 0.9 rad on both arms (indices 15, 22 and 18, 25). Every
  hand, wrist and elbow frame stays ≤ 0.12 m ahead of the pelvis (measured 0.101), behind the nearest possible case
  face. A pose with the hands above the case top would hover them over the table at bottle height (no searched pose
  cleared both), so the arms are tucked instead of raised.
- `FOOT_BOX = (-0.15, 0.13, -0.22, 0.22)`: the front edge covers the toe collision spheres (0.124 m ahead of the
  pelvis at `DEFAULT_Q29`). `FOOT_CLEAR_M = 0.02`: `footprint_clear` requires this distance from the case (the torso
  gap is still sampled on [GAP_MIN_M, GAP_MAX_M]).
- `ws4_stance`: `start_wrists` and `reach` start from `TUCK_Q29`.
- `ws3_exec.execute(plan, robot, palm_off, q0=DEFAULT_Q29)`: the executor's first IK initial value.
- `ws3_gen.start_pose(stances: bool) -> np.ndarray`: `TUCK_Q29` with `--stances`, else `DEFAULT_Q29`; `run` settles on
  it and passes it to `execute`. WS3 runs are unchanged.

**Tests (RED first):** `test_tucked_pose_keeps_the_arms_behind_the_nearest_case_face`,
`test_footprint_box_covers_the_toes` (URDF collision spheres at `DEFAULT_Q29`), the footprint test updated to the new
box, `test_reach_starts_from_the_tucked_pose`, `test_execute_starts_from_q0` (in `test_g1_arena_ws3.py`),
`test_start_pose_is_tucked_only_with_stances`.

**Run:** regenerate `/eval/ws4_d1/stances.jsonl`; smoke trials 49 and 0 plus the closest-gap accepted stance, then a
replay. Expected: no spawn hit (first-tick joint speed < 1 rad/s, pelvis moves < 1 cm in the first second, no foot
step > 2 cm during `hold_pre`); the bottle pose relative to the robot equals the checker's within 1 cm / 1 deg.

### Task 3c: Approach over the near edge (smoke 2026-12-14, user decision "waypoint over the edge")

Smoke after 3b: no spawn hit, but the replayed source approach (hand low in front of the body, then up over the table
edge; moved with the bottle) scrapes the case edge at a close stance (trial 49: pelvis 12 cm, foot step 8 cm).

**Interfaces:**
- `ws3_core.build_plan_tucked(src, bottle, cur_right, cur_left, fns, root, via_z) -> Plan`: right arm =
  `interp(cur, W1, N_LIFT)` (W1 = cur with z = via_z: straight up, behind the near face) + `interp(W1, rel[pre],
  N_REACH)` + `rel[pre + 1:]` + carry as `build_plan` (robot-relative, `root @ inv(src.root)`). The source's rows
  before `pre` are dropped (MoMaGen: free-space motion is planned, the contact segment is replayed). Left arm held at
  `cur_left` for every row (the sources' left arm moves up to 18.5 cm in its low front pose). Hands: `src.hands[pre]`
  over the approach rows. `pre = N_LIFT + N_REACH + 1`; `close`, `lift_end` shift with it. `N_LIFT = 50`,
  `N_REACH = 100`.
- `ws4_stance.VIA_Z = TABLE_TOP_Z + 0.15` (wrist; fingers hang below it). `CASE_MARGIN_M = 0.03`.
- `ws4_stance.reach(plan, ik, stride, end=None) -> (ok, qs: dict[row, q29], fail_row)`; `end` defaults to
  `lift_end`; `choose` solves to the plan's last row (carry rows included).
- `ws4_stance.case_clear(plan, qs, ik, stance) -> (ok, row)`: for every solved row outside `[pre, lift_end]`, every
  hand, wrist and elbow frame that is below `TABLE_TOP_Z + CASE_MARGIN_M` lies outside the case footprint grown by
  CASE_MARGIN_M (checked in the reference world, through the stance). New reason `case_hit`.
- `choose` and `ws3_gen run --stances` use `build_plan_tucked(..., via_z=VIA_Z)`; WS3 runs keep `build_plan`.

**Tests (RED first):** `test_tucked_plan_lifts_then_reaches_the_pre_grasp` (rows 0..N_LIFT keep xy and end at via_z;
`plan.right[plan.pre]` equals the transformed source row `pre`; left constant; close/lift_end offsets),
`test_case_clear_flags_a_hand_inside_the_case`, `test_case_clear_ignores_the_contact_window`.

**Run:** regenerate stances; smoke trials 49, 0, 39 and replay. Expected as Task 3b, now including no foot step
> 2 cm during `hold_pre` and no palm within 2 cm of the case below its top outside the contact window.

### Task 3d: Narrow WS4 (user decision 2026-12-14, after Tasks 3b/3c)

Findings: at close stances the arm motion hits the case (spawn, then the approach over the edge); routed over the edge
from tucked arms, the stream IK leans the waist 30 deg and the head camera loses the bottle (coverage 1/50); an
upright-waist IK cost gives 21/50 with 14 case hits. Close stances need collision-aware arm motion with a posture limit
(deferred to a planner; the tuck/approach code stays in git history at 5bc8384).

**Decision:** keep WS3's arms and plan (`DEFAULT_Q29` settle and IK start, `build_plan`); allow only stances at WS3's
distance or farther, with lateral and yaw freedom; run the paired gate. The coverage gate stays recorded as failed
(37/50 with the original stance space); the narrowed coverage is reported next to it.

**Interfaces:**
- `GAP_MIN_M = GAP_M` (0.20), `GAP_MAX_M = GAP_M + 0.05`.
- `ws4_stance.points_clear(points_pelvis, stance) -> bool`: pelvis-frame points (reference robot) stay
  `CASE_MARGIN_M` (0.03) outside the case footprint when below the case top + margin. `choose` rejects a stance whose
  settle-pose arm points (FK of `DEFAULT_Q29`: hand, wrist, elbow frames) fail it (reason `settle_hit`).
- `choose`, `start_wrists`, `reach`: `build_plan` from `DEFAULT_Q29`, IK to `lift_end` as in Task 2.
- `ws3_gen run --stances`: WS3's settle and plan, only the scene placed for the stance.
- Removed: `TUCK_Q29`, `start_pose`, `build_plan_tucked`, `case_clear`, `VIA_Z` and their tests.

**Tests:** `test_points_clear_flags_a_point_inside_the_case`, `test_settle_pose_clears_the_case_at_ws3_distance`
(DEFAULT arm points at the reference stance pass), `test_candidates_stay_on_the_band` with the new band.

**Run:** regenerate stances; smoke 3 accepted trials (spawn and foot criteria of Task 3b) and a replay; then Task 4.

### Task 4: Gate run, paired comparison and report

**Files:**
- Modify: `examples/g1_dex3_training/arena_sonic/ws4_stance.py` (`paired`, `compare` CLI)
- Modify: the design doc ("WS4 result"), master plan WS4 line (EN and KO)
- Test: `tests/datasets/test_g1_arena_ws4.py`

**Interfaces:**
- Produces: `paired(ws3_rows, ws4_rows, metric="cause", trials=range(50)) -> dict` with `n`, `both_ok`, `ws4_only`, `ws3_only`,
  `neither`, `p_exact` (two-sided exact McNemar on the discordant pairs: `min(1, 2 * sum(C(b+c, k) for k <=
  min(b, c)) / 2**(b+c))`; 1.0 when b + c = 0). `metric="no_line"` judges ok by
  `cause_of(outcome, verdict_no_line) == "ok"`. Rows pair by `trial` (last row per trial, as `summarize`). The trials
  must be exactly `trials` (0–49 for the gate) on both sides with equal `xy_ref` and `yaw_deg`; anything else is a `ValueError`. CLI `python ws4_stance.py compare WS3_DIR WS4_DIR` prints both metrics and the
  per-x-band split of `summarize`.

- [ ] **Step 1: Write the failing tests**

```python
def test_paired_counts_every_trial():
    ws3 = [_row(t, "ik") for t in range(10)]
    ws4 = [_row(t, "ok") for t in range(8)] + [_row(8, "no_stance"), _row(9, "ik")]
    p = paired(ws3, ws4, trials=range(10))
    assert (p["n"], p["both_ok"], p["ws4_only"], p["ws3_only"], p["neither"]) == (10, 0, 8, 0, 2)
    assert p["p_exact"] == pytest.approx(2 / 2**8)

def test_paired_refuses_a_missing_trial():
    with pytest.raises(ValueError):
        paired([_row(0, "ok"), _row(1, "ok")], [_row(0, "ok")], trials=[0, 1])

def test_paired_refuses_a_moved_placement():
    a, b = _row(0, "ok"), _row(0, "ok")
    b["xy_ref"] = [b["xy_ref"][0] + 0.01, b["xy_ref"][1]]
    with pytest.raises(ValueError):
        paired([a], [b], trials=[0])
```

(`_row(trial, cause)` gives a row with `trial`, `cause`, `outcome`, `verdict_no_line` and a fixed `xy_ref`/`yaw_deg`
per trial.)

- [ ] **Step 2: Run to verify they fail.** Expected: FAIL (`paired` not defined).
- [ ] **Step 3: Implement** `paired` and `compare`.
- [ ] **Step 4: Run the tests.** Expected: PASS; arena set all pass.
- [ ] **Step 5: Gate run (GPU 1):** trials 0–49, one process each, `--stances /eval/ws4_d1/stances.jsonl --out
  /eval/ws4_d1`, then `check /eval/ws4_d1` and `compare /eval/ws3_d1 /eval/ws4_d1`. Then replay 3 ok trials.
  Expected: 50 rows (no_stance rows included); every cause in {ok, ik, tracking, grasp, lift_shortfall, release, sim,
  no_stance}; replays pass.
- [ ] **Step 6: Write the report** ("WS4 result", same style as "WS3 result"):
  - per placement: stance or no_stance with reason (within the searched candidates), both sources and both outcomes;
  - the 2x2 paired table and `p_exact` for both metrics; WS4 D1 rates over all 50 next to WS3 D1 (16/50, 32/50) and
    WS3 D0 (27/50, 47/50);
  - the checker's prediction: among accepted stances, the count of `ik` and `tracking` failures;
  - stance distribution (gap, lateral offset, yaw) and reasons for no_stance.
  - Gate (fixed before the run, review 2026-12-14):

    | measure | threshold |
    |---|---|
    | stance coverage (accepted / 50) | ≥ 40/50 |
    | `ik` failures among accepted stances | ≤ 1 |
    | `ik` + `tracking` among accepted stances | ≤ 3 |
    | `ok_no_line` among accepted stances | ≥ 80 % |
    | `ok` (6 cm) over all 50 | reported next to WS3's 16/50 |
    | `ok_no_line` over all 50 | reported next to WS3's 32/50 |

  - Transitions: how many of WS3's 11 `ik` placements WS4 recovers, and how many of WS3's 16 `ok` it loses; each row
    with `ws3_source` and `source`. The comparison is the combined effect of stance and source selection.
  - The camera check is reported as camera FOV inclusion; occlusion is unverified.
  - The next step (WS5 or a checker change) is decided with the user.
  - Master plan WS4 line: `[x]` with the two rates and the paired result, as for WS3.
- [ ] **Step 7: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws4_stance.py tests/datasets/test_g1_arena_ws4.py docs/research/2026-11-25-g1-staged-synthetic-data-design.md docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan*.md
git commit -m "g1 arena WS4: paired comparison with WS3 on the 50 D1 placements, report"
```
