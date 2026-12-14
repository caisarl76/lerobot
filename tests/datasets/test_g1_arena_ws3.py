"""WS3: plan assembly, executor and generator helpers (numpy only; AutoData functions replaced by test doubles)."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from ws3_core import (  # noqa: E402
    CASE_TOP_REF,
    N_CARRY,
    N_START,
    Fns,
    build_plan,
    case_top_ref,
    load_sources,
    sample_placement,
)


def _pose(x, y, yaw, z=0.9):
    m = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:3, 3] = [x, y, z]
    return m


def _h5(tmp_path, demos, name="s.h5"):
    """Tiny file in the WS2 layout: right wrist moving +x, bottle fixed, right index/middle 0 -> 1 from `close`."""
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        for i, d in enumerate(demos):
            t, side = d["T"], d.get("side", "right")
            g = f.create_group(f"data/demo_{i}")
            right = np.stack([_pose(0.2 + 0.001 * k, -0.15, 0) for k in range(t)])
            left = np.stack([_pose(0.2, 0.2 + 0.0005 * k, 0) for k in range(t)])
            dg = g.create_group("obs/datagen_info")
            for s, m in (("left", left), ("right", right)):
                dg.create_dataset(f"target_eef_pose/{s}", data=m)
                dg.create_dataset(f"eef_pose/{s}", data=m)
            dg.create_dataset("object_pose/bottle", data=np.repeat(_pose(0.33, -0.1, 0, 0.8)[None], t, 0))
            sig = np.zeros(t, bool)
            sig[d["term"] :] = True
            dg.create_dataset(f"subtask_term_signals/grasp_{side}", data=sig)
            s78 = np.zeros((t, 78), np.float32)
            s78[:, :64] = np.arange(t)[:, None] * 0.01
            s78[d["close"] :, 64 + 10 : 64 + 14] = 1.0
            g.create_dataset("obs/sonic78", data=s78)
            root = np.tile(
                [0.04, -0.01, 0.787, 1.0, 0.0, 0.0, 0.0], (t, 1)
            )  # position + wxyz, as source_demo
            g.create_dataset("states/articulation/robot/root_pose", data=root)
            g.attrs.update(grasp_side=side, subtask_term_step=d["term"], mp_end_step=d["mp_end"],
                           bottle_xy_ref=[0.33, -0.1])  # fmt: skip
    return path


def _transform(src, obj0, obj):
    return obj @ np.linalg.inv(obj0) @ src


def _interp(a, b, n):
    out = []
    for k in range(n + 1):
        f = (k + 1) / (n + 1)
        m = (a if f < 1 else b).copy()
        m[:3, 3] = (1 - f) * a[:3, 3] + f * b[:3, 3]
        out.append(m)
    return np.stack(out)


def _select(sources, bottle, rng):
    return int(np.argmin([np.linalg.norm(s.bottle[0][:3, 3] - bottle[:3, 3]) for s in sources]))


FNS = Fns(transform=_transform, interp=_interp, select=_select)


def test_load_sources_reads_steps_and_refuses_other_sides(tmp_path):
    s = load_sources(_h5(tmp_path, [{"T": 200, "close": 120, "term": 160, "mp_end": 70}]))[0]
    assert (
        (s.term, s.close, s.pre) == (160, 120, 70)
        and s.right.shape == (200, 4, 4)
        and s.hands.shape == (200, 14)
    )
    with pytest.raises(ValueError):
        load_sources(
            _h5(tmp_path, [{"T": 200, "close": 120, "term": 160, "mp_end": 70, "side": "left"}], name="l.h5")
        )


def test_pre_grasp_is_clamped_before_the_close_and_not_negative(tmp_path):
    assert load_sources(_h5(tmp_path, [{"T": 200, "close": 30, "term": 160, "mp_end": -20}]))[0].pre == 0
    assert (
        load_sources(_h5(tmp_path, [{"T": 200, "close": 60, "term": 160, "mp_end": 80}], name="b.h5"))[0].pre
        == 59
    )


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
    s = load_sources(_h5(tmp_path, [{"T": 200, "close": 120, "term": 160, "mp_end": 70}]))[0]
    bottle = s.bottle[0].copy()
    bottle[:2, 3] += [0.05, 0.02]
    p = build_plan(s, bottle, _pose(0.2, -0.2, 0), _pose(0.2, 0.2, 0), FNS)
    assert len(p.right) == len(p.left) == len(p.hands) == N_START + N_CARRY + 200
    assert (p.pre, p.close, p.lift_end) == (N_START + 70, N_START + 120, N_START + 160)
    assert np.allclose(
        p.right[N_START + 160][:2, 3], s.right[160][:2, 3] + [0.05, 0.02]
    )  # object-relative to term
    assert np.allclose(p.hands[N_START + 160], s.hands[160])
    assert np.allclose(p.right[N_START + 160 + N_CARRY + 1], s.right[161])  # carry: source rows from term + 1
    assert np.allclose(p.right[-1], s.right[-1]) and np.allclose(p.left[-1], s.left[-1])
    assert np.allclose(p.hands[: N_START + 1], s.hands[0]) and np.allclose(p.hands[-1], s.hands[-1])


def test_rotation_error_is_zero_for_identical_float32_poses():
    from ws3_core import _rot_err

    m = _pose(0.3, -0.1, 0.7).astype(np.float32).astype(np.float64)
    m[:3, :3] *= 1 - 3e-7  # float32 storage leaves R slightly off orthonormal
    assert _rot_err(m, m) < 1e-6
    assert _rot_err(_pose(0, 0, 0), _pose(0, 0, 0.01)) == pytest.approx(0.01, rel=1e-3)


# ---- Task 2: executor ------------------------------------------------------------------------------------------
from ws3_core import Plan  # noqa: E402
from ws3_exec import MAX_DQ, MAX_IK_MISS, N_CORR_PRE, execute  # noqa: E402


def _target(step):
    return _pose(0.30 + 0.0002 * step, -0.1, 0)  # _plan's right wrist: x encodes the step


class FakeRobot:
    """palm_off = 0, so the palm is the wrist position. The measured right wrist follows the last solved target
    (+ bias) if correctable, else the uncorrected plan target of the current step (+ bias). A pelvis sway moves the
    measured wrist until the next solve, which is done at the current pelvis and so takes the sway out."""

    def __init__(self, bias, lift=0.0, lift_delay=0, attached=True, correctable=True, fail_steps=(), jump_steps=(),
                 sway_on_hold=None, fixed_pelvis=False):  # fmt: skip
        self.bias, self.lift, self.lift_delay, self.att = np.asarray(bias, float), lift, lift_delay, attached
        self.correctable, self.fail_steps, self.jump_steps = correctable, set(fail_steps), set(jump_steps)
        self.solved, self.step, self.sent, self.finished = _target(0), 0, [], None
        self.sway_on_hold, self.sway, self.sway_solved = sway_on_hold, np.zeros(3), np.zeros(3)
        self.fixed_pelvis = (
            fixed_pelvis  # True: solves never see the sway (ArenaRobot's placement pelvis frame)
        )

    def solve(self, wrists, q_init):
        r = wrists["right"]
        k = round((r[0, 3] - 0.30) / 0.0002)
        if k in self.fail_steps:
            return None
        if k in self.jump_steps:
            return np.asarray(q_init) + 0.5
        self.solved = r.copy()
        if not self.fixed_pelvis:
            self.sway_solved = self.sway.copy()
        return np.asarray(q_init, float).copy()

    def wrist(self, side):
        m = (self.solved if self.correctable else _target(self.step)).copy()
        m[:3, 3] += self.bias + (self.sway - self.sway_solved)
        return m

    def palm(self, side):
        return self.wrist(side)[:3, 3]

    def send(self, q29, hands14, phase, step):
        self.step = step
        if phase == "hold_pre" and self.sway_on_hold is not None:
            self.sway = np.asarray(self.sway_on_hold, float)
        self.sent.append((phase, step, np.asarray(hands14).copy()))

    def lift_m(self):
        return self.lift if sum(ph == "hold_lift" for ph, _, _ in self.sent) >= self.lift_delay else 0.0

    def attached(self):
        return self.att

    def fallen(self):
        return False

    def finish(self, q29, hands14):
        self.finished = (q29, hands14)


def _plan(n=300, pre=100, close=150, lift_end=220):
    hands = np.zeros((n, 14))
    hands[close:, 10:14] = 1.0
    poses = np.stack([_target(k) for k in range(n)])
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
    assert r.finished is not None


def test_tracking_failure_when_corrections_do_not_reach_tolerance():
    r = FakeRobot(bias=[0, 0, 0.03], lift=0.08, attached=True, correctable=False)
    out = execute(_plan(), r, np.zeros(3))
    assert (
        out["outcome"] == "tracking" and out["stop"] == 100 and len(out["corr_cm"]["pre"]) == N_CORR_PRE + 1
    )
    assert not any(h[10] > 0 for _, _, h in r.sent) and r.finished is not None


def test_lift_gate_holds_until_height_or_times_out():
    r = FakeRobot(bias=[0, 0, 0], lift=0.06, lift_delay=30, attached=True)
    assert execute(_plan(), r, np.zeros(3))["outcome"] == "done"
    lift_holds = [i for i, (ph, _, _) in enumerate(r.sent) if ph == "hold_lift"]
    assert len(lift_holds) >= 30 and all(r.sent[i][1] == 220 for i in lift_holds)
    assert next(i for i, (_, st, _) in enumerate(r.sent) if st > 220) > max(lift_holds)
    short = execute(_plan(), FakeRobot(bias=[0, 0, 0], lift=0.02, attached=True), np.zeros(3))
    assert short["outcome"] == "lift_shortfall"


def test_never_welded_bottle_is_a_grasp_failure():
    assert (
        execute(_plan(), FakeRobot(bias=[0, 0, 0], lift=0.0, attached=False), np.zeros(3))["outcome"]
        == "grasp"
    )


def test_single_ik_misses_keep_the_last_solution_and_many_fail():
    r = FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True, fail_steps=range(30, 33))
    out = execute(_plan(), r, np.zeros(3))
    assert out["outcome"] == "done" and out["ik_miss"] == 3
    r = FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True, fail_steps=range(30, 30 + MAX_IK_MISS + 1))
    assert execute(_plan(), r, np.zeros(3))["outcome"] == "ik"


# ---- Task 3: generator helpers (host side) ----------------------------------------------------------------------
from ws3_gen import ArenaRobot, case_clear_min_cm, cause_of, replay_report, summarize  # noqa: E402


class FakeTerm:
    def __init__(self):
        self.label78, self.decoded_token = np.zeros((1, 78)), np.zeros((1, 64))


class FakeEnv:
    """The term's label hands are the hands sent `lag` ticks earlier (the stream's delay)."""

    def __init__(self, term, lag=1):
        self.term, self.lag, self.sent = term, lag, []

    def step(self, act):
        a = np.asarray(act, np.float64)[0]
        self.sent.append(a)
        h = self.sent[-1 - self.lag][29:] if len(self.sent) > self.lag else np.zeros(14)
        self.term.label78 = np.r_[a[:29], np.zeros(35), h][None]


class FakeAssist:
    def __init__(self):
        self.decided, self.applied = [], 0

    def decide(self, touching, hands):
        self.decided.append(np.asarray(hands).copy())

    def apply(self):
        self.applied += 1

    def attached(self, side):
        return False


class FakeSim:
    """Sim's record / record_hold contract: t and phase from record, det_t and the weld decision from record_hold."""

    def __init__(self):
        self.t, self.last_hands, self.assist, self.dev = 0.0, np.zeros(14), FakeAssist(), "cpu"

    def pelvis(self):
        return np.array([0.0, 0.0, 0.78]), np.array([1.0, 0.0, 0.0, 0.0])

    def record(self, rec, phase):
        rec.setdefault("t", []).append(self.t)
        rec.setdefault("phase", []).append(phase)

    def record_hold(self, rec, holds):
        self.assist.decide([False, True], self.last_hands)
        rec.setdefault("det_t", []).append(self.t)
        rec.setdefault("det_attached", []).append([False, False])


def test_send_keeps_one_time_axis_and_rows_aligned():
    term = FakeTerm()
    env, sim, rec = FakeEnv(term, lag=1), FakeSim(), {}
    robot = ArenaRobot(sim, env, term, ik=None, rec=rec)
    for _ in range(3):
        robot.send(np.zeros(29), np.zeros(14), "settle", -1)  # before placement: label78_all only
    robot.place_done(holds=object())
    for k in range(4):
        robot.send(np.zeros(29), np.full(14, k), "track", k)
    assert len(robot.label78_all) == 7 and robot.placed_tick == 3
    assert (
        np.allclose(np.diff(rec["t"]), 0.02)
        and np.allclose(rec["det_t"], rec["t"])
        and len(rec["phase"]) == 4
    )
    assert len(rec["ctl_hands"]) == len(rec["det_t"]) == 4 and rec["step"] == [0, 1, 2, 3]
    for i in range(4):  # ctl_hands[i] is what the term applied on the tick of det_t[i]
        assert np.allclose(rec["ctl_hands"][i], robot.label78_all[3 + i][64:])


def test_send_uses_the_applied_hands_for_weld_and_log():
    term = FakeTerm()
    env, sim, rec = FakeEnv(term, lag=1), FakeSim(), {}
    robot = ArenaRobot(sim, env, term, ik=None, rec=rec)
    robot.place_done(holds=object())
    closed, opened = np.r_[np.zeros(10), np.ones(4)], np.zeros(14)
    robot.send(np.zeros(29), closed, "track", 0)
    robot.send(np.zeros(29), opened, "track", 1)  # the plan opens; the stream still applies closed
    assert np.allclose(sim.assist.decided[-1], closed)  # the weld saw the applied (closed) hands
    assert np.allclose(rec["ctl_hands"][1], closed) and np.allclose(rec["q43"][1][29:], opened)
    assert np.allclose(rec["label78"][1][64:], closed) and sim.assist.applied == 2


def test_cause_of_maps_outcomes_and_verdicts():
    assert cause_of("done", "ok") == "ok"
    assert {cause_of("done", v) for v in ("no_attach", "far_attach", "tilted")} == {"grasp"}
    assert cause_of("done", "no_lift") == "lift_shortfall"
    assert {cause_of("done", v) for v in ("no_release", "reattach")} == {"release"}
    assert cause_of("tracking", None) == "tracking" and cause_of("grasp", "no_attach") == "grasp"


def test_summarize_counts_causes_and_x_band():
    rows = [
        {"mode": "D0", "cause": "ok", "verdict": "ok", "xy_ref": [0.33, 0], "case_clear_min_cm": 4.0},
        {
            "mode": "D0",
            "cause": "grasp",
            "verdict": "far_attach",
            "xy_ref": [0.45, 0],
            "case_clear_min_cm": 1.0,
        },
        {
            "mode": "D1",
            "cause": "ik",
            "verdict": "no_attach",
            "xy_ref": [0.60, 0.1],
            "case_clear_min_cm": None,
        },
    ]
    s = summarize(rows)
    assert s["D0"]["n"] == 2 and s["D0"]["rate"] == 0.5 and s["D0"]["causes"] == {"ok": 1, "grasp": 1}
    assert s["D0"]["by_x"] == {"x<=0.40": [1, 1], "x>0.40": [0, 1]} and s["D1"]["causes"] == {"ik": 1}
    assert s["D0"]["case_clear_min_cm"][1] == pytest.approx(2.5)
    assert s["D0"]["verdicts"] == {"ok": 1, "far_attach": 1}  # grasp is split by its WS2 verdict


def test_replay_report_separates_label_integrity_from_reproduction():
    lab = np.arange(20.0).reshape(5, 4)
    log = {"label78_all": lab, "det_attached": np.array([0, 1, 1, 0, 0], bool), "low_z": np.zeros(5)}
    ok = replay_report(log, {"labels_sent": lab.copy(), "det_attached": log["det_attached"].copy(),
                             "low_z": np.full(5, 0.001)})  # fmt: skip
    assert ok["pass"] and ok["strict_z"] and ok["low_z_max_diff_cm"] == pytest.approx(0.1)
    short = replay_report(
        log, {"labels_sent": lab[:4], "det_attached": log["det_attached"][:4], "low_z": np.zeros(4)}
    )
    assert not short["labels_identical"] and not short["pass"]
    moved = lab.copy()
    moved[3, 2] += 0.5
    m = replay_report(log, {"labels_sent": moved, "det_attached": log["det_attached"], "low_z": np.zeros(5)})
    assert m["labels_first_diff"] == [3, 2] and m["labels_max_abs_diff"] == pytest.approx(0.5)
    weld = replay_report(log, {"labels_sent": lab.copy(), "det_attached": np.array([0, 1, 0, 0, 0], bool),
                               "low_z": np.zeros(5)})  # fmt: skip
    assert weld["labels_identical"] and not weld["weld_identical"] and not weld["pass"]


def test_case_clear_is_the_lowest_palm_over_the_case_footprint():
    c, s = np.cos(0.1), np.sin(0.1)
    case = [0.5, 0.0, 0.4, 0.0, 0.0, np.sin(0.05), np.cos(0.05)]  # xyz + quat xyzw, yaw 0.1 rad
    top = 0.8
    palms = np.array([[0.5, 0.0, top + 0.05], [0.5 + 0.1 * c, 0.1 * s, top + 0.02], [0.9, 0.0, top - 0.1]])
    assert case_clear_min_cm(palms, case, (0.4, 0.3), top) == pytest.approx(2.0)
    assert case_clear_min_cm(palms[2:], case, (0.4, 0.3), top) is None


def test_a_constant_pelvis_shift_is_corrected_once():
    # solves use one fixed pelvis frame: a pelvis shift moves the palm until a correction absorbs it, once
    r = FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True, sway_on_hold=[0, 0, 0.03], fixed_pelvis=True)
    out = execute(_plan(), r, np.zeros(3))
    assert out["outcome"] == "done" and out["corr_cm"]["pre"] == pytest.approx([3.0, 0.9], abs=0.01)


def test_a_joint_jump_counts_as_an_ik_miss():
    r = FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True, jump_steps={50, 51, 52})
    out = execute(_plan(), r, np.zeros(3))
    assert out["outcome"] == "done" and out["ik_miss"] == 3 and MAX_DQ < 0.5


def test_arena_robot_streams_the_ik():
    class FakeIK:
        def solve(self, targets, q_init, **kw):
            self.kw = kw
            return np.asarray(q_init), {}

    ik = FakeIK()
    ArenaRobot(FakeSim(), None, None, ik, {}).solve({"right": _pose(0.3, -0.1, 0)}, np.zeros(29))
    assert ik.kw.get("stream") is True


def test_robot_relative_rows_follow_the_current_root(tmp_path):
    s = load_sources(_h5(tmp_path, [{"T": 200, "close": 120, "term": 160, "mp_end": 70}]))[0]
    root = s.root.copy()
    root[:3, 3] += [0.01, 0.0, -0.02]
    p0 = build_plan(s, s.bottle[0], _pose(0.2, -0.2, 0), _pose(0.2, 0.2, 0), FNS)
    p1 = build_plan(s, s.bottle[0], _pose(0.2, -0.2, 0), _pose(0.2, 0.2, 0), FNS, root=root)
    g = slice(N_START, N_START + 161)
    assert np.allclose(p1.right[g], p0.right[g])  # bottle-relative: unchanged
    assert np.allclose(
        p1.right[-1][:3, 3], s.right[-1][:3, 3] + [0.01, 0, -0.02]
    )  # carry moves with the root
    assert np.allclose(p1.left[N_START + 50][:3, 3], s.left[50][:3, 3] + [0.01, 0, -0.02])


def test_arena_robot_solves_in_the_placement_pelvis_frame():
    class FakeIK:
        def __init__(self):
            self.seen = []

        def solve(self, targets, q_init, **kw):
            self.seen.append(targets["right"].copy())
            return np.asarray(q_init), {}

    sim, ik = FakeSim(), FakeIK()
    robot = ArenaRobot(sim, None, None, ik, {})
    robot.place_done(holds=None)
    target = {"right": _pose(0.3, -0.1, 0)}
    robot.solve(target, np.zeros(29))
    sim.pelvis = lambda: (np.array([0.05, 0.02, 0.78]), np.array([1.0, 0.0, 0.0, 0.0]))  # the robot sways
    robot.solve(target, np.zeros(29))
    assert np.allclose(ik.seen[0], ik.seen[1])  # no sway fed back into the command


def test_received_row_is_a_copy():
    from ws3_gen import received_row

    torch = pytest.importorskip("torch")
    buf = torch.zeros(1, 78)
    row = received_row(buf)
    buf[0, 0] = 1.0  # the action manager reuses its buffer every step
    assert row[0] == 0.0


def test_summarize_counts_a_rerun_trial_once():
    first = {"mode": "D0", "trial": 3, "cause": "ik", "verdict": "no_attach", "xy_ref": [0.5, 0]}
    rerun = {"mode": "D0", "trial": 3, "cause": "ok", "verdict": "ok", "xy_ref": [0.5, 0]}
    other = {"mode": "D0", "trial": 4, "cause": "grasp", "verdict": "far_attach", "xy_ref": [0.3, 0]}
    s = summarize(
        [first, other, rerun]
    )  # trials.jsonl appends: the last row of a trial is the one its npz holds
    assert s["D0"]["n"] == 2 and s["D0"]["ok"] == 1 and s["D0"]["causes"] == {"ok": 1, "grasp": 1}


def test_summarize_reports_the_rate_without_the_attach_line():
    rows = [
        {"mode": "D0", "trial": 0, "outcome": "done", "cause": "ok", "verdict": "ok", "verdict_no_line": "ok",
         "xy_ref": [0.3, 0]},
        {"mode": "D0", "trial": 1, "outcome": "done", "cause": "grasp", "verdict": "far_attach",
         "verdict_no_line": "ok", "xy_ref": [0.3, 0]},
        {"mode": "D0", "trial": 2, "outcome": "done", "cause": "grasp", "verdict": "far_attach",
         "verdict_no_line": "no_lift", "xy_ref": [0.3, 0]},
        {"mode": "D0", "trial": 3, "outcome": "ik", "cause": "ik", "verdict": "no_attach",
         "verdict_no_line": "no_attach", "xy_ref": [0.7, 0]},
    ]  # fmt: skip
    s = summarize(rows)["D0"]
    assert s["ok"] == 1 and s["ok_no_line"] == 2 and s["rate_no_line"] == 0.5
    assert (
        summarize([{k: v for k, v in r.items() if k != "verdict_no_line"} for r in rows])["D0"]["ok_no_line"]
        is None
    )


def test_execute_starts_from_q0():
    from g1_ik import TUCK_Q29

    r = FakeRobot(bias=[0, 0, 0], lift=0.08, attached=True)
    first = []
    solve = r.solve
    r.solve = lambda wrists, q_init: (
        (first.append(np.array(q_init)) if not first else None) or solve(wrists, q_init)
    )
    execute(_plan(), r, np.zeros(3), q0=TUCK_Q29)
    assert np.allclose(first[0], TUCK_Q29)
