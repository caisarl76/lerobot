"""G1IK (Pink + Pinocchio). Skips without pink/pinocchio or the URDF; runs in the Arena container, or on the host with
`uv run --with pin --with pin-pink==3.3.0 --with daqp==0.8.5 pytest ...` (Isaac Lab's pins)."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training" / "arena_sonic"))
GEAR = Path(os.environ.get("GEAR_ROOT", Path.home() / "work/GR00T-WholeBodyControl"))
URDF = GEAR / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf"
HAVE = all(importlib.util.find_spec(m) for m in ("pink", "pinocchio")) and URDF.exists()


@unittest.skipUnless(HAVE, "needs pink, pinocchio and the G1 URDF")
class G1IKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from g1_ik import DEFAULT_Q29, G1IK

        cls.ik, cls.default = G1IK(URDF), DEFAULT_Q29

    def test_stream_solve_is_continuous_along_a_smooth_path(self):
        """WS3 streams one solve per tick: a 1 mm/tick wrist path must give small joint steps, without a dead band
        (the 5 mm early return repeated q) or full-gain jumps toward DEFAULT (0.7 rad elbow steps in the smoke)."""
        q = self.default.copy()
        start = self.ik.fk(q)
        steps, errs = [], []
        for k in range(1, 121):
            tgt = {s: start[s].copy() for s in ("left", "right")}
            tgt["right"][:3, 3] += [0.0005 * k, 0.001 * k, 0.0005 * k]
            sol, info = self.ik.solve(tgt, q, stream=True)
            self.assertIsNotNone(sol, info)
            steps.append(np.abs(sol - q).max())
            errs.append(np.linalg.norm(self.ik.fk(sol)["right"][:3, 3] - tgt["right"][:3, 3]))
            q = sol
        self.assertLess(max(steps), 0.05)
        self.assertLess(max(errs), 0.0015)
        self.assertEqual(sum(s == 0 for s in steps), 0)

    def test_round_trip(self):
        rng = np.random.default_rng(0)
        lo, hi = self.ik.lower, self.ik.upper  # motor order, 29
        ok = 0
        for _ in range(50):
            q = self.default.copy()
            q[15:] = rng.uniform(lo[15:] * 0.8, hi[15:] * 0.8)  # arms inside their limits
            q[12:15] = rng.uniform(-0.2, 0.2, 3)  # waist
            targets = {s: self.ik.fk(q)[s] for s in ("left", "right")}
            sol, info = self.ik.solve(targets, self.default)
            self.assertIsNotNone(sol, info)
            got = self.ik.fk(sol)
            for s in ("left", "right"):
                self.assertLessEqual(np.linalg.norm(got[s][:3, 3] - targets[s][:3, 3]), 0.005)
                r = got[s][:3, :3].T @ targets[s][:3, :3]
                self.assertLessEqual(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)), 0.05)
            np.testing.assert_array_equal(sol[:12], self.default[:12])  # legs untouched
            ok += 1
        self.assertEqual(ok, 50)

    def test_unreachable_returns_none(self):
        t = self.ik.fk(self.default)["right"].copy()
        t[:3, 3] = [1.5, -0.2, 0.1]
        sol, info = self.ik.solve({"right": t}, self.default)
        self.assertIsNone(sol)
        self.assertGreater(info["pos_err"], 0.5)

    def test_fk_has_palm_points(self):
        f = self.ik.fk(self.default)
        for s in ("left", "right"):
            self.assertEqual(f[f"{s}_palm"].shape, (3,))
            self.assertLess(np.linalg.norm(f[f"{s}_palm"] - f[s][:3, 3]), 0.2)


class PoseFrameTests(unittest.TestCase):
    def test_env_pose_to_pelvis(self):
        from g1_ik import env_pose_to_pelvis

        yaw = np.radians(30)
        pelvis_pos = np.array([1.0, 2.0, 0.78])
        pelvis_q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])  # wxyz
        pos = pelvis_pos + 0.4 * np.array([np.cos(yaw), np.sin(yaw), 0])
        qz = np.radians(50) / 2
        quat_xyzw = np.array([0, 0, np.sin(qz), np.cos(qz)])  # yaw 50 in the env frame
        tf = env_pose_to_pelvis(pos, quat_xyzw, pelvis_pos, pelvis_q)
        np.testing.assert_allclose(tf[:3, 3], [0.4, 0, 0], atol=1e-9)
        c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
        np.testing.assert_allclose(tf[:3, :3], [[c, -s, 0], [s, c, 0], [0, 0, 1]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()


def _gate_rows(targets, palm_cm=1.0):
    return [{"side": s, "x": x, "y": y, "z": z, "converged": True, "palm_cm_env": palm_cm, "wrist_deg_env": 1.0,
             "palm_cm_pelvis_now": palm_cm, "elbow_sim_minus_ik_rad": 0.0} for s, x, y, z in targets]  # fmt: skip


def _check(tmp_path, rows):
    import json

    sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
    from ik_gate import check

    (tmp_path / "ik_gate.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    check(tmp_path)
    return json.loads((tmp_path / "ik_gate.json").read_text())


def test_ik_gate_check_fails_a_partial_run(tmp_path):
    from ik_gate import grid

    g = grid()
    one_each = [t for t in g if t[0] == "right"][:1] + [t for t in g if t[0] == "left"][:1]
    assert _check(tmp_path, _gate_rows(one_each))["pass"] is False  # --only subset: never a gate PASS
    assert _check(tmp_path, _gate_rows(g + g[:1]))["pass"] is False  # a target twice
    assert _check(tmp_path, _gate_rows(g))["pass"] is True


def test_ik_gate_check_fails_a_side_with_nothing_converged(tmp_path):
    from ik_gate import grid

    rows = _gate_rows(grid())
    for r in rows:
        if r["side"] == "left":
            r["converged"] = False
    res = _check(tmp_path, rows)
    assert res["pass"] is False and res["left"]["pass"] is False


def test_ik_gate_goal_has_one_row_per_env_in_a_short_last_batch():
    sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
    from g1_ik import DEFAULT_Q29
    from ik_gate import goal43

    goal = goal43([DEFAULT_Q29 + 0.1, None, None, None])  # 4 envs, 1 target in the batch
    assert goal.shape == (4, 43) and np.allclose(goal[0, :29], DEFAULT_Q29 + 0.1)
    assert np.allclose(goal[1:, :29], DEFAULT_Q29) and not goal[:, 29:].any()
