import dataclasses
import os
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[2] / "examples" / "g1_dex3_training"
sys.path.insert(0, str(EXAMPLES))
from arm_motion_planner import Limits, PlanRequest, RobotState, TableBox, Takeover  # noqa: E402

HAS_SCENE = Path(
    f"{os.environ.get('GEAR_ROOT', '/nonexistent')}/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
).exists()
GATE_CRITERIA = (
    "reached table",
    "self-collision",
    "foot contacts",
    "feet moved",
    "tilt",
    "reached arm speed",
)


def nominal_request(kind, arms, hands, goal, table, held_token, limits=None):
    """R1 nominal state (legs and waist DEFAULT, upright, take-over = same state, hands measured = command)."""
    from sonic_roundtrip_audit import DEFAULT

    body = DEFAULT.copy()
    body[15:29] = arms
    state = RobotState(body, hands, hands, np.array([1.0, 0, 0, 0]), 0.0)
    return PlanRequest(
        1,
        kind,
        state,
        np.asarray(goal, float),
        table,
        Takeover(DEFAULT[:12].copy(), 0.0),
        limits or Limits(),
        held_token=held_token,
    )


@unittest.skipUnless(HAS_SCENE, "needs $GEAR_ROOT with scene_43dof.xml")
class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pytest.importorskip("mink")
        import arm_motion_planner as amp
        import closed_loop_gate as cg
        import make_init_pose as mip
        import sonic_table_startup as sts

        cls.amp, cls.cg, cls.sts = amp, cg, sts
        cls.encoder = cg.load_encoder()
        cls.stance_token = cg.pose_token(sts.STANCE_ARMS, cls.encoder)
        cls.table = TableBox.from_gap(0.15)
        # the Task 5 MuJoCo init pose (gap 0.15, palms 8 cm above the top)
        cls.init_arms, _ = mip.solve_init_pose(
            cls.table, [0.30, 0.20, 0.88], [0.30, -0.20, 0.88], np.zeros(14), Limits()
        )
        cls.req = nominal_request(
            "startup", sts.STANCE_ARMS, np.zeros(14), cls.init_arms, cls.table, cls.stance_token
        )
        cls.res = amp.plan(cls.req, cls.encoder)  # no gate
        assert cls.res.ok, cls.res.reason

    def test_simulate_matches_check(self):
        from sonic_table_startup import Clearance, play

        reached = self.cg.simulate(self.req, self.res.tokens, self.res.hands, finger_pd=False)
        tokens = self.res.tokens.astype(np.float32)  # simulate plays float32 tokens
        sim = self.cg.start(self.req, tokens[0], finger_pd=False)  # same placement, hold and blend
        rob = sim.scene.robot
        clears = {s: Clearance(rob, sim.scene.table_geom, s) for s in ("left", "right")}
        rec = {"t": [], "qpos": [], "clear": []}
        play(rob, sim.dec, sim.scene.table_geom, clears, rec, tokens, 0.0)
        seg = reached.phase == "segment"
        qpos = np.array(rec["qpos"])
        # same harness: the reached motion is the same, tick for tick
        np.testing.assert_array_equal(reached.arms[seg], qpos[:, rob.qadr[15:29]])
        # and so are the reached clearances (check's own number reads geom positions from the start of the last
        # physics substep, 5 ms earlier; computed at the same qpos they are equal)
        cap = self.cg.TABLE_CAP
        mine = np.minimum(reached.table[seg].min(1), cap)
        theirs = np.array([sim.scene.table_distances(q, cap).min() for q in qpos])
        np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-3)
        quiet = np.abs(mine - np.minimum(rec["clear"], cap)) <= 1e-3
        self.assertGreaterEqual(
            quiet.mean(), 0.98
        )  # check's lagged number: within 1 mm except at contact bounces

    def test_gate_refuses_reached_contact(self):
        reached = self.cg.simulate(self.req, self.res.tokens, self.res.hands)
        problems = self.cg.gate_problems(reached, Limits())
        text = "; ".join(problems)
        self.assertIn("reached table", text)
        self.assertRegex(text, r"(hand|wrist|elbow|shoulder)\w*_link/\d+ at -?\d+\.\d+ cm")

    def test_correction_reduces_hold_offset(self):
        out = self.cg.close_loop(self.req, self.res, passes=3, encoder=self.encoder, half_speed=False)
        log = out.stats["gate_log"]
        self.assertGreater(len(log), 1, "pass 0 passed the gate: nothing to correct")
        self.assertLess(log[-1]["hold_err_rad"], log[0]["hold_err_rad"])
        print("hold error per pass (rad):", [round(x["hold_err_rad"], 3) for x in log])

    def test_gated_startup_and_descent(self):
        import make_init_pose as mip

        for gap in (0.15, 0.20):
            table = TableBox.from_gap(gap)
            init, _ = mip.solve_init_pose(
                table, [0.30, 0.20, 0.88], [0.30, -0.20, 0.88], np.zeros(14), Limits()
            )
            up = nominal_request(
                "startup", self.sts.STANCE_ARMS, np.zeros(14), init, table, self.stance_token
            )
            t0 = time.monotonic()
            res = self.amp.plan(up, self.encoder, gate=self.cg.close_loop)
            outcome = [(gap, "startup", res.ok, res.reason, round(time.monotonic() - t0, 1))]
            held = res.tokens[-1] if res.ok else self.cg.pose_token(init, self.encoder)
            down = nominal_request("descent", init, np.zeros(14), self.sts.STANCE_ARMS, table, held)
            t0 = time.monotonic()
            res_d = self.amp.plan(down, self.encoder, gate=self.cg.close_loop)
            outcome.append((gap, "descent", res_d.ok, res_d.reason, round(time.monotonic() - t0, 1)))
            print(outcome)
            for r in (res, res_d):
                if r.ok:
                    self.assertGreaterEqual(r.stats["reached_min_table"], 0.015)
                    self.assertLessEqual(r.stats["reached_max_speed"], 1.5)
                    self.assertEqual(r.stats["gate_log"][-1]["problems"], [])
                else:
                    self.assertTrue(r.reason.startswith("gate:"), r.reason)
                    self.assertTrue(any(c in r.reason for c in GATE_CRITERIA), r.reason)


@unittest.skipUnless(HAS_SCENE, "needs $GEAR_ROOT with scene_43dof.xml")
class ServiceGateTests(unittest.TestCase):
    def test_service_gate_and_held_token(self):
        pytest.importorskip("mink")
        import socket

        import arm_motion_service as svc
        from arm_motion_service import PlanClient
        from sonic_roundtrip_audit import DEFAULT
        from sonic_table_startup import STANCE_ARMS

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        threading.Thread(target=svc.serve, args=(port,), daemon=True).start()  # gate on by default
        client = PlanClient(f"tcp://127.0.0.1:{port}", timeout_s=60.0)
        for _ in range(100):
            if client.ping():
                break
            time.sleep(0.2)
        body = DEFAULT.copy()
        body[15:29] = STANCE_ARMS
        req = {
            "kind": "hands",
            "state": {
                "body_q": body,
                "hands_meas": np.zeros(14),
                "hands_cmd": np.zeros(14),
                "base_quat": np.array([1.0, 0, 0, 0]),
                "age_s": 0.05,
            },  # fmt: skip
            "goal": np.load(EXAMPLES / "ready_pose_261020_ep76.npz")["state"][14:],
            "table": dataclasses.asdict(TableBox.from_gap(0.15)),
            "takeover": {"legs": body[:12], "yaw": 0.0},
            "limits": dataclasses.asdict(Limits()),
        }
        rep = client.plan(**req)
        self.assertFalse(rep["ok"])
        self.assertIn("held_token", rep["reason"])
        import closed_loop_gate as cg

        rep = client.plan(**req, held_token=cg.pose_token(STANCE_ARMS, cg.load_encoder()))
        self.assertIn("reached_min_table", rep["stats"], rep["reason"])
        self.assertIn("passes", rep["stats"])
        print("service hands request:", rep["ok"], rep["reason"], rep["stats"].get("reached_min_table"))


if __name__ == "__main__":
    unittest.main()
