# G1 WS4 Stance Sampling and Feasibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each of WS3's 50 D1 bottle placements, choose a robot stance in front of the case that passes
collision, head-camera visibility and IK-reach checks (MoMaGen's base-pose sampling, ported), then run the WS3
generator from that stance and compare the outcome with WS3's fixed stance, placement by placement.

**Architecture:** An offline checker (`ws4_stance.py`, no Isaac) samples stance candidates on a band in front of the
near edge, filters them by footprint collision and head-camera visibility, ranks them by how close the bottle
lands to a source demo's bottle (relative to the robot), and accepts the first one whose WS3 plan solves by IK. It
writes one row per placement to `stances.jsonl`. The Isaac run is `ws3_gen.py run --stances stances.jsonl`. It
applies a stance by placing the case and the bottle relative to the stance (`Sim.stance`) instead of moving the robot,
and it uses the checker's source. A placement without a stance is a failure with cause `no_stance`, and no
simulation runs for it. A `compare` command pairs the WS4 and WS3 rows by trial.

**Tech Stack:** Python 3.12, numpy, Pinocchio/Pink (`G1IK`), AutoData 415b9fd (transform, selection), Isaac Lab-Arena
(`g1_sonic_handover`, `g1_sonic_joint`), pytest.

**Spec:** `docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan.md` (WS4 entry) and the user's
2026-12-14 decisions (below). Results so far: `docs/research/2026-11-25-g1-staged-synthetic-data-design.md`, "WS3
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
- Base branch: `feat/g1-arena-ws3-gen` (PR #68, not merged yet). New branch `feat/g1-arena-ws4-stance`.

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
  - `bottle_seen_from(stance, bottle_xy, ref_xy_root) -> np.ndarray`: the bottle xy as the robot at REF_ROOT would see
    it if it stood at `stance` (`T_ref @ inv(T_stance) @ p`).
  - `rank(stances, bottle_xy, sources) -> np.ndarray`: candidate indices sorted by
    `min_s ||bottle_seen_from(stance) − s.xy_ref||`.
  - `visible(T_cam_world, points_world) -> bool`: every point in front of the camera and inside the 640x480 image with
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
    ref = (REF_ROOT[0], REF_ROOT[1], REF_ROOT[2])
    a = bottle_seen_from(ref, (0.6, 0.0), ref)
    b = bottle_seen_from((ref[0] + 0.10, ref[1], ref[2]), (0.6, 0.0), ref)
    assert np.allclose(a, (0.6, 0.0)) and b[0] == pytest.approx(a[0] - 0.10, abs=1e-9)

def test_rank_prefers_the_source_like_view():
    srcs = [SimpleNamespace(xy_ref=np.array([0.40, 0.0]))]
    near = (REF_ROOT[0] + 0.20, REF_ROOT[1], REF_ROOT[2])  # bottle at 0.6 seen at 0.4: matches the source
    assert list(rank(np.array([REF_ROOT, near]), (0.6, 0.0), srcs)) == [1, 0]

def test_visible_rejects_points_behind_or_outside():
    T = np.eye(4)
    assert visible(T, [_ahead(1.0)]) and not visible(T, [_ahead(-1.0)]) and not visible(T, [_ahead(1.0, side=5.0)])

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
  - `SETTLED_Q29`: `q43[0, :29]` of `/eval/ws3_d1/trial_000.npz` rounded to 4 decimals (the arm pose at placement):
    `(-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, 0.0049, -0.0064, -0.0046, 0.1969,
    0.1959, 0.0008, 0.5936, -0.017, -0.0093, -0.0276, 0.2061, -0.1999, 0.005, 0.605, 0.002, -0.0012, 0.0139)`.
  - `N_IK = 8`, `REACH_STRIDE = 5`.
  - `reach(plan, ik) -> tuple[bool, np.ndarray | None]`: streamed IK over plan rows `0..lift_end` with stride
    REACH_STRIDE plus rows `pre`, `close`, `lift_end`, from `SETTLED_Q29`; every solve must meet G1IK's success
    (5 mm / 0.05 rad). Returns (ok, q at row `pre`). Targets go to the pelvis frame of the reference robot
    (pelvis at `(REF_ROOT[0], REF_ROOT[1], PELVIS_Z)`, yaw `REF_ROOT[2]`).
  - `choose(bottle_xy, bottle_yaw, srcs, fns, ik, rng) -> dict`: candidates → `footprint_clear` → `rank` → for the
    first N_IK in rank order: source = `fns.select(srcs, bottle_pose_seen, rng)`, `build_plan(..., root=planar(REF))`,
    `reach`, then `visible` of the bottle centre and top centre from the head camera at the `pre` solution. Returns
    `{"stance": [x, y, yaw] | None, "source": name | None, "reason": "ok" | "no_clear" | "no_reach" | "not_visible",
    "n_clear": int, "n_tried": int}`. The reason of a failed placement is the last check that the best candidate
    failed.
  - `write_stances(srcs, out: Path, seed: int, trials: list[int], choose_fn) -> None` (`choose_fn(bottle_xy,
    bottle_yaw, rng)`, `choose` with `srcs, fns, ik` bound) and the CLI
    `python ws4_stance.py stances SOURCES_H5 OUT_JSONL --seed 0 --trials 50` around it: per trial
    `rng_place = default_rng([seed, trial])` → `sample_placement(..., "D1")` (exactly as WS3); stance RNG
    `default_rng([seed, trial, 1])`; one JSON row `{"trial", "xy_ref", "yaw_deg", **choose(...)}` per trial.

- [ ] **Step 1: Write the failing tests**

```python
def test_reach_fails_far_and_passes_near(ik, plan_at):
    assert not reach(plan_at(0.75), ik)[0]   # WS3 D1 trial 9 region: all ik failures were past x 0.65
    assert reach(plan_at(0.40), ik)[0]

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

(`plan_at(x)` builds a WS3 plan for a source demo moved to bottle x with the doubles of `test_g1_arena_ws3.py`;
needs pinocchio — skip without it.)

- [ ] **Step 2: Run to verify they fail.** Expected: FAIL (`reach`, `choose` not defined).
- [ ] **Step 3: Implement** `reach`, `choose`, the `stances` CLI.
- [ ] **Step 4: Run the tests.** Expected: PASS; arena set all pass.
- [ ] **Step 5: Offline run in the container** (no GPU; the `check_plans` command of WS3 with
  `python /code/arena_sonic/ws4_stance.py stances /eval/ws2_record/bottle_right.hdf5 /eval/ws4_d1/stances.jsonl --seed 0 --trials 50`).
  Expected: 50 rows; `xy_ref`/`yaw_deg` equal `/eval/ws3_d1/trials.jsonl` per trial; counts per reason printed. A
  trial with x_ref ≤ 0.55 that has no stance is a bug to debug before Task 3.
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
  - `run --stances PATH`: per trial, the row with that trial number. `stance is None` → no simulation; write a
    `trials.jsonl` row with `outcome "no_stance"`, `verdict "no_attach"`, `verdict_no_line "no_attach"`,
    `cause "no_stance"` and the placement. Otherwise set `sim.stance`, use the row's `source` (no `fns.select`
    call), and run the trial as in WS3. Every row gets `"stance"` and `"stance_reason"`.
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
  `bottle_seen_from` within 1 cm (log the root and bottle poses, as WS3 does); the replay passes
  (`labels_identical`, `weld_identical`).
- [ ] **Step 6: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/handover_trials.py examples/g1_dex3_training/arena_sonic/ws3_gen.py tests/datasets/test_g1_arena_ws4.py
git commit -m "g1 arena WS4: teleport stance (case and bottle placed relative to it), run --stances, no_stance rows"
```

### Task 4: Gate run, paired comparison and report

**Files:**
- Modify: `examples/g1_dex3_training/arena_sonic/ws4_stance.py` (`paired`, `compare` CLI)
- Modify: the design doc ("WS4 result"), master plan WS4 line (EN and KO)
- Test: `tests/datasets/test_g1_arena_ws4.py`

**Interfaces:**
- Produces: `paired(ws3_rows, ws4_rows, metric="cause") -> dict` with `n`, `both_ok`, `ws4_only`, `ws3_only`,
  `neither`, `p_exact` (two-sided exact McNemar on the discordant pairs: `min(1, 2 * sum(C(b+c, k) for k <=
  min(b, c)) / 2**(b+c))`; 1.0 when b + c = 0). `metric="no_line"` judges ok by
  `cause_of(outcome, verdict_no_line) == "ok"`. Rows pair by `trial` (last row per trial, as `summarize`); a trial
  missing on either side is an error. CLI `python ws4_stance.py compare WS3_DIR WS4_DIR` prints both metrics and the
  per-x-band split of `summarize`.

- [ ] **Step 1: Write the failing tests**

```python
def test_paired_counts_every_trial():
    ws3 = [_row(t, "ik") for t in range(10)]
    ws4 = [_row(t, "ok") for t in range(8)] + [_row(8, "no_stance"), _row(9, "ik")]
    p = paired(ws3, ws4)
    assert (p["n"], p["both_ok"], p["ws4_only"], p["ws3_only"], p["neither"]) == (10, 0, 8, 0, 2)
    assert p["p_exact"] == pytest.approx(2 / 2**8)

def test_paired_refuses_a_missing_trial():
    with pytest.raises(ValueError):
        paired([_row(0, "ok"), _row(1, "ok")], [_row(0, "ok")])
```

- [ ] **Step 2: Run to verify they fail.** Expected: FAIL (`paired` not defined).
- [ ] **Step 3: Implement** `paired` and `compare`.
- [ ] **Step 4: Run the tests.** Expected: PASS; arena set all pass.
- [ ] **Step 5: Gate run (GPU 1):** trials 0–49, one process each, `--stances /eval/ws4_d1/stances.jsonl --out
  /eval/ws4_d1`, then `check /eval/ws4_d1` and `compare /eval/ws3_d1 /eval/ws4_d1`. Then replay 3 ok trials.
  Expected: 50 rows (no_stance rows included); every cause in {ok, ik, tracking, grasp, lift_shortfall, release, sim,
  no_stance}; replays pass.
- [ ] **Step 6: Write the report** ("WS4 result", same style as "WS3 result"):
  - per placement: stance or no_stance with reason, and both outcomes;
  - the 2x2 paired table and `p_exact` for both metrics; WS4 D1 rates over all 50 next to WS3 D1 (16/50, 32/50) and
    WS3 D0 (27/50, 47/50);
  - the checker's prediction: among accepted stances, the count of `ik` and `tracking` failures;
  - stance distribution (gap, lateral offset, yaw) and reasons for no_stance.
  - Gate: among accepted stances, `ik` ≤ 1 and `ik + tracking` ≤ 3 of 50 (the checker predicts reach; WS3 D0 had 1
    tracking). The next step (WS5 or a checker change) is decided with the user.
  - Master plan WS4 line: `[x]` with the two rates and the paired result, as for WS3.
- [ ] **Step 7: Commit**

```bash
git add examples/g1_dex3_training/arena_sonic/ws4_stance.py tests/datasets/test_g1_arena_ws4.py docs/research/2026-11-25-g1-staged-synthetic-data-design.md docs/superpowers/plans/2026-11-25-g1-momagen-halo-datagen-master-plan*.md
git commit -m "g1 arena WS4: paired comparison with WS3 on the 50 D1 placements, report"
```
