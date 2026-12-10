"""WS1 acceptance verdict, IK gate count and the closed-loop correction step (numpy only, no Isaac)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training" / "arena_sonic"))
import ik_gate  # noqa: E402
import ws1_accept  # noqa: E402

H, R = 0.155, 0.033


def _log(tmp_path, dip_m=0.0, dip=(345, 350), **extra):
    """400 rows: lift command effective at 100, bottle 10 cm up by 150, window ends at 350 (hold = last 100 rows)."""
    n, lc, w1 = 400, 100, 350
    lift = np.clip((np.arange(n) - lc) / 50, 0, 1) * 0.10
    lift[dip[0] : dip[1]] -= dip_m
    pos = np.zeros((n, 3))
    pos[:, 2] = H / 2 + lift
    info = {"trial": 0, "outcome": "done", "grasp_palm_cm": 1.0, "lift_cmd_tick": lc, "window_end": w1,
            "lift_tick": 145, "support_z": 0.0, "bottle_h": H, "bottle_r": R, **extra}  # fmt: skip
    p = tmp_path / "trial_000.npz"
    np.savez(p, info=json.dumps(info), bottle_pos=pos, bottle_quat=np.tile([1.0, 0, 0, 0], (n, 1)),
             palm=np.stack([pos, pos + [0, -0.05, 0]], 1), wrist_quat_xyzw=np.tile([0.0, 0, 0, 1], (n, 1)),
             det_touching=np.ones((n, 2), bool), det_penetration_m=np.zeros(n))  # fmt: skip
    return p


def test_verdict_passes_a_clean_lift(tmp_path):
    v = ws1_accept.trial_verdict(_log(tmp_path))
    assert v["pass"] and v["failure"] is None and v["lift_tick"] == 145


def test_verdict_fails_on_any_ik_failure_during_the_trial(tmp_path):
    v = ws1_accept.trial_verdict(_log(tmp_path, ik_fail=["grasp_correct 2"]))
    assert not v["pass"] and v["failure"] == "ik"
    v = ws1_accept.trial_verdict(_log(tmp_path, shake_ik_miss=3))
    assert not v["pass"] and v["failure"] == "ik"


def test_verdict_reports_the_lowest_height_in_the_hold(tmp_path):
    v = ws1_accept.trial_verdict(_log(tmp_path, dip_m=0.03))  # the last window rows
    assert v["lift_cm_hold_min"] == 7.0
    assert ws1_accept.trial_verdict(_log(tmp_path))["lift_cm_hold_min"] == 10.0
    # a dip just before the hold window, or at/after its exclusive end, is not part of the hold
    assert ws1_accept.trial_verdict(_log(tmp_path, dip_m=0.03, dip=(240, 250)))["lift_cm_hold_min"] == 10.0
    assert ws1_accept.trial_verdict(_log(tmp_path, dip_m=0.03, dip=(350, 360)))["lift_cm_hold_min"] == 10.0


def test_correct_loop_keeps_a_correction_only_if_it_solves():
    """The windup fix: a failed solve leaves the running correction as it was and stops the loop."""
    corr = {"p": np.zeros(3), "r": np.eye(3)}
    meas = iter([(np.zeros(3), np.eye(3))] * 3)  # the palm stays 10 cm short every time
    target = np.array([0.1, 0.0, 0.0])
    results = iter([1, None, 3])  # second solve fails
    moved, fails, before = [], [], []

    def solve(_target, _q, c):
        q = next(results)
        assert np.allclose(c["p"], corr["p"] + 0.5 * (target - np.zeros(3)))  # tried with the candidate
        return q

    q = ws1_accept.correct_loop(lambda: next(meas), solve, lambda a, b: moved.append((a, b)), corr, target, np.eye(3),
                                q=0, n=3, gain=0.5, before=before, fails=fails, phase="correct")  # fmt: skip
    assert q == 1 and moved == [(0, 1)] and fails == ["correct 2"] and before == [10.0, 10.0]
    assert np.allclose(corr["p"], [0.05, 0, 0])  # only the first (solved) step was kept


def test_corr_step_returns_a_candidate_and_leaves_the_running_correction():
    p0, r0 = np.zeros(3), np.eye(3)
    p, r = ik_gate.corr_step(p0, r0, np.array([0.1, 0, 0]), np.eye(3), np.zeros(3), np.eye(3), 0.5)
    assert np.allclose(p, [0.05, 0, 0]) and np.allclose(r, np.eye(3))
    assert np.allclose(p0, 0) and np.allclose(r0, np.eye(3))


def _gate_rows(tmp_path, conv, tracked):
    """The whole grid once; per side the first `conv` targets converge and the first `tracked` are tracked."""
    rows = []
    for side in ik_gate.SIDES:
        for i, (_, x, y, z) in enumerate(t for t in ik_gate.grid() if t[0] == side):
            ok = i < tracked
            rows.append({"side": side, "x": x, "y": y, "z": z, "converged": i < conv,
                         "palm_cm_env": 1.0 if ok else 5.0, "wrist_deg_env": 1.0, "palm_cm_pelvis_now": 1.0,
                         "elbow_sim_minus_ik_rad": 0.0, "corr1_ik_ok": i != conv - 1})  # fmt: skip
    (tmp_path / "ik_gate.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_ik_gate_counts_tracked_over_all_targets(tmp_path):
    _gate_rows(tmp_path, conv=160, tracked=150)  # 150/160 converged = 94 %, but 150/175 of all targets
    ik_gate.check(tmp_path)
    res = json.loads((tmp_path / "ik_gate.json").read_text())
    assert res["pass"] is False and res["right"]["tracked"] == 150
    assert res["right"]["corrected_ik_failed"] == 1
    _gate_rows(tmp_path, conv=170, tracked=158)  # 158/175 = 90.3 %
    ik_gate.check(tmp_path)
    assert json.loads((tmp_path / "ik_gate.json").read_text())["pass"] is True
