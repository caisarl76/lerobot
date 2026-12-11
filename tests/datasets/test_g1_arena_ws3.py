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
from ws3_exec import MAX_IK_MISS, N_CORR_PRE, execute  # noqa: E402


def _target(step):
    return _pose(0.30 + 0.0002 * step, -0.1, 0)  # _plan's right wrist: x encodes the step


class FakeRobot:
    """palm_off = 0, so the palm is the wrist position. The measured right wrist follows the last solved target
    (+ bias) if correctable, else the uncorrected plan target of the current step (+ bias)."""

    def __init__(self, bias, lift=0.0, lift_delay=0, attached=True, correctable=True, fail_steps=()):
        self.bias, self.lift, self.lift_delay, self.att = np.asarray(bias, float), lift, lift_delay, attached
        self.correctable, self.fail_steps = correctable, set(fail_steps)
        self.solved, self.step, self.sent, self.finished = _target(0), 0, [], None

    def solve(self, wrists, q_init):
        r = wrists["right"]
        if round((r[0, 3] - 0.30) / 0.0002) in self.fail_steps:
            return None
        self.solved = r.copy()
        return np.zeros(29)

    def wrist(self, side):
        m = (self.solved if self.correctable else _target(self.step)).copy()
        m[:3, 3] += self.bias
        return m

    def palm(self, side):
        return self.wrist(side)[:3, 3]

    def send(self, q29, hands14, phase, step):
        self.step = step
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
