import dataclasses
import os
import sys
import threading
import time
import unittest
from unittest import mock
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
    """R1 nominal state (legs and waist DEFAULT, upright, hands measured = command); the take-over is taken from this
    same state (the measured state at the POSE switch)."""
    from arm_motion_planner import yaw_deg
    from sonic_roundtrip_audit import DEFAULT

    body = DEFAULT.copy()
    body[15:29] = arms
    state = RobotState(body, hands, hands, np.array([1.0, 0, 0, 0]), 0.0)
    takeover = Takeover(state.body_q[:12].copy(), yaw_deg(state.base_quat), np.asarray(hands, float))
    return PlanRequest(
        1, kind, state, np.asarray(goal, float), table, takeover, limits or Limits(), held_token=held_token
    )


def settled_request(kind, arms, hands, goal, table, held_token, limits=None):
    """nominal_request, then measured the way a robot state is: the gate's harness holds the held token for 2 s from the
    nominal pose and the request takes that reached state (SONIC's standing arm offset, ~0.1 rad, moves a hand ~4.6 cm
    from the nominal stance) and the take-over from it. The gate refuses a start the sim moves away from by more than
    2 cm ("sim mismatch", user 12-04), so a nominal pose is no longer a valid gate input."""
    import closed_loop_gate as cg

    return cg.settle_request(nominal_request(kind, arms, hands, goal, table, held_token, limits))


def assert_gate_ok(case, res, label):
    case.assertTrue(res.ok, f"{label}: {res.reason}")
    case.assertGreaterEqual(res.stats["reached_min_table"], 0.015, label)
    case.assertLessEqual(res.stats["reached_max_speed"], 1.5, label)
    case.assertEqual(res.stats["gate_log"][-1]["problems"], [], label)


class GateProblemTests(unittest.TestCase):
    """gate_problems alone (numpy only): clean numbers pass, any NaN fails closed."""

    def test_feet_limit_4cm(self):
        import closed_loop_gate as cg

        self.assertEqual(cg.FEET_MOVED_MAX, 0.04)  # user 12-10
        for moved, ok in ((0.035, True), (0.045, False)):
            r = self.reached(feet_moved=np.full(20, moved))
            self.assertEqual(not any("feet moved" in p for p in cg.gate_problems(r, Limits())), ok)

    def reached(self, **over):
        import closed_loop_gate as cg

        n, g, p = 20, 3, 2
        r = cg.Reached(
            np.arange(1, n + 1) / 50, np.array(["segment"] * n), np.full(n, np.nan), np.zeros((n, 14)),
            np.zeros((n, 14)), np.full((n, g), 0.05), np.full((n, p), 0.05), np.full(n, 8), np.zeros(n),
            np.zeros(n), ["a", "b", "c"], [("x", "y"), ("u", "v")], np.array([0.01, 0.01]), {}, {},
        )  # fmt: skip
        return dataclasses.replace(r, **over)

    def test_sim_start_loosens_only_the_start_check(self):
        """User 12-14, deploy sim only: SIM_START allows a 6-contact, 8 cm-off start; a path may not lose more contacts."""
        import closed_loop_gate as cg

        phase = np.array(["hold"] * 10 + ["blend"] * 5 + ["segment"] * 5)
        six = np.full(20, 6)
        r = self.reached(phase=phase, floor_contacts=six, mismatch=("g", 0.05))
        self.assertEqual(len(cg.gate_problems(r, Limits())), 2)  # mismatch and contacts, robot defaults
        with mock.patch.object(cg, "SIM_START", {"mismatch_m": 0.08, "contacts": 6}):
            self.assertEqual(cg.gate_problems(r, Limits()), [])
            five = six.copy()
            five[15] = 5
            self.assertTrue(any("foot contacts: 5" in p for p in cg.gate_problems(self.reached(phase=phase, floor_contacts=five), Limits())))
            eight_then_six = np.r_[np.full(10, 8), np.full(10, 6)]  # 8 at the start: the path keeps 8
            self.assertTrue(cg.gate_problems(self.reached(phase=phase, floor_contacts=eight_then_six), Limits()))

    def test_nan_fails_closed(self):
        import closed_loop_gate as cg

        self.assertEqual(cg.gate_problems(self.reached(), Limits()), [])
        for field, idx in (
            ("table", (3, 1)),
            ("pairs", (3, 1)),
            ("feet_moved", 3),
            ("tilt", 3),
            ("arms", (3, 2)),
        ):
            x = getattr(self.reached(), field).astype(float).copy()
            x[idx] = np.nan
            self.assertTrue(cg.gate_problems(self.reached(**{field: x}), Limits()), field)

    def test_gate_warmup_not_judged(self):
        """User 12-04: the 2 s warm-up hold is not judged (a dip under 1.5 cm that recovers before the blend passes); a
        warm-up end more than 2 cm from the measured pose refuses ("sim mismatch")."""
        import closed_loop_gate as cg

        phase = np.array(["hold"] * 10 + ["blend"] * 5 + ["segment"] * 5)
        table = np.full((20, 3), 0.05)
        table[3, 1] = 0.009  # the warm-up dip
        arms = np.zeros((20, 14))
        arms[2, 0] = 0.5  # a warm-up jolt: 5 rad/s
        r = self.reached(phase=phase, table=table, arms=arms, mismatch=("left_hand_index_1_link/0", 0.019))
        self.assertEqual(cg.gate_problems(r, Limits()), [])
        dip = table.copy()
        dip[12, 1] = 0.009  # the same dip in the blend is judged
        self.assertIn(
            "reached table", " ".join(cg.gate_problems(dataclasses.replace(r, table=dip), Limits()))
        )
        far = dataclasses.replace(r, mismatch=("left_hand_index_1_link/0", 0.025))
        self.assertEqual(
            cg.gate_problems(far, Limits()),
            [
                "sim mismatch: left_hand_index_1_link/0 2.5 cm from the measured pose at the warm-up end (max 2 cm)"
            ],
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
        cls.table = TableBox.from_gap(0.15)  # outside the supported range (>= 0.20)
        cls.init_arms, _ = mip.solve_init_pose(
            cls.table, [0.30, 0.20, 0.95], [0.30, -0.20, 0.95], np.zeros(14), Limits()
        )
        cls.req = settled_request(
            "startup", sts.STANCE_ARMS, np.zeros(14), cls.init_arms, cls.table, cls.stance_token
        )
        cls.res = amp.plan(cls.req, cls.encoder)  # no gate
        assert cls.res.ok, cls.res.reason
        # from the nominal stance itself (no settling): the sim's arm offset carries a finger into the table
        cls.nominal_req = nominal_request(
            "startup", sts.STANCE_ARMS, np.zeros(14), cls.init_arms, cls.table, cls.stance_token
        )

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

    def test_reached_self_check_uses_the_path_floors(self):
        """User 12-11: the gate judges the reached path against the plan's per-pair path floors (start and goal of the
        request), not the plain R14 floors. Waist pitched 0.15 rad more (as the deploy): pairs come under their R14 floors."""
        body = self.req.state.body_q.copy()
        body[14] += 0.15
        req = dataclasses.replace(self.req, state=dataclasses.replace(self.req.state, body_q=body))
        floors = self.cg.Sim(req).floors
        scene = self.amp.Scene(req.table)
        np.testing.assert_array_equal(floors, self.amp.path_floors(scene, req.limits, *self.amp.request_ends(req, scene)))
        self.assertTrue((floors < scene.pair_floors(req.limits)).any())

    def test_simulate_judges_the_hold_switch(self):
        """User 12-11: with a hold token the reached motion has a judged 1 s "switch" (last token -> hold token), and the
        end hold plays the hold token."""
        tokens, hands = np.asarray(self.res.tokens, np.float32), np.asarray(self.res.hands, float)
        r = self.cg.simulate(self.req, tokens, hands, hold=tokens[0])
        self.assertEqual(int((r.phase == "switch").sum()), round(self.amp.HOLD_SWITCH_S * self.cg.TICK_HZ))
        self.assertIn("switch", set(self.cg.judged(r).phase))
        self.assertEqual(int((r.phase == "end").sum()), round(self.cg.HOLD_S * self.cg.TICK_HZ))

    def test_gate_refuses_reached_contact(self):
        # a straight stance -> init path (no lift path) runs into the table edge in the sim
        arms = self.amp.retime(np.array([self.sts.STANCE_ARMS, self.init_arms]), 1.0, 4.0, 1.0)
        hands = np.zeros((len(arms), 14))
        tokens, _ = self.amp.encode_path(arms, hands, self.encoder)
        reached = self.cg.simulate(self.nominal_req, tokens, hands)
        problems = self.cg.gate_problems(reached, Limits())
        text = "; ".join(problems)
        self.assertIn("reached table", text)
        self.assertRegex(text, r"(hand|wrist|elbow|shoulder)\w*_link/\d+ at -?\d+\.\d+ cm")

    def test_close_loop_refusal_reports_reached_numbers(self):
        """No corrections, no half speed, a reached-table minimum no pass can meet (6 cm > the 5 cm distance cap): a "gate:"
        refusal with the numbers."""
        from unittest import mock

        with mock.patch.object(self.cg, "REACHED_TABLE_MIN", 0.06):
            out = self.cg.close_loop(self.req, self.res, passes=0, encoder=self.encoder, half_speed=False)
        self.assertFalse(out.ok)
        self.assertTrue(out.reason.startswith("gate: reached table"), out.reason)
        self.assertLess(out.stats["reached_min_table"], 0.06)
        self.assertEqual(out.stats["passes"], 0)
        self.assertFalse(out.stats["half_speed"])
        self.assertFalse(out.stats["gated"])
        self.assertEqual(out.tokens.shape, (0, 64))

    def test_gate_fixed_passes(self):
        """User 12-04: a fixed number of passes (full speed 0 and 1, half speed 0 and 1), not a time budget: on a slowed
        clock (3x, as a loaded CPU) the gate runs the same simulations and gives the same verdict."""
        from unittest import mock

        cg = self.cg

        def sims(out):
            return [(x["half_speed"], x["pass"], round(x["reached_min_table"], 5)) for x in out.stats["gate_log"]
                    if "reached_min_table" in x]  # fmt: skip

        real = time.monotonic
        t0 = real()
        with mock.patch.object(
            cg, "REACHED_TABLE_MIN", 0.06
        ):  # no pass can meet it (5 cm cap): every pass runs
            base = cg.close_loop(self.req, self.res, encoder=self.encoder, backstop_s=1000.0)
            with mock.patch.object(cg.time, "monotonic", lambda: t0 + 3 * (real() - t0)):
                slow = cg.close_loop(self.req, self.res, encoder=self.encoder, backstop_s=1000.0)
        print("gate passes:", sims(base), base.ok, base.reason[:120])
        self.assertEqual(sims(base), sims(slow))
        self.assertEqual((base.ok, base.reason), (slow.ok, slow.reason))
        # every pass fails: all four ran, in order
        self.assertEqual([x[:2] for x in sims(base)], [(False, 0), (False, 1), (True, 0), (True, 1)])

    def assert_lift_structure(self, arms, hands, label):
        """No row where the arms and the hands both change (the check of sonic_table_startup.plan's export), the hands
        move between the same two hand sets as planned, and the arms move before and after them."""
        arm_moves = np.abs(np.diff(arms, axis=0)).max(1) > 0
        hand_moves = np.abs(np.diff(hands, axis=0)).max(1) > 0
        self.assertFalse((arm_moves & hand_moves).any(), label)
        k = np.flatnonzero(hand_moves)
        self.assertTrue(len(k) and arm_moves[: k[0]].any() and arm_moves[k[-1] + 1 :].any(), label)
        np.testing.assert_array_equal(hands[0], self.res.hands[0], label)
        np.testing.assert_array_equal(hands[-1], self.res.hands[-1], label)

    def test_correction_and_half_speed_keep_the_lift_structure(self):
        """User 12-10 ruling: corrected() and half_speed_result() re-time a lift plan per segment (arms stop at the
        switch, the hands move alone), never arms and hands together."""
        cg, amp, req, res = self.cg, self.amp, self.req, self.res
        n = len(res.arms)
        reached = res.arms + 0.03 * np.sin(np.arange(n) / 7.0)[:, None]  # a reached offset that varies along the path
        cmd, planned, hands = cg.corrected(
            res.arms, res.arms, reached, amp.Scene(req.table).arm_range, req.limits, res.fps, res.hands
        )
        self.assertGreater(np.abs(cmd - planned).max(), 0.005)  # a real correction
        self.assert_lift_structure(cmd, hands, "commanded")
        self.assert_lift_structure(planned, hands, "planned")
        self.assertLessEqual(np.abs(np.diff(cmd, axis=0)).max() * res.fps, req.limits.v_max)
        lim = dataclasses.replace(req.limits, v_max=0.5, a_max=2.0)
        slow = cg.half_speed_result(req, res, lim, self.encoder)
        self.assertTrue(slow.ok, slow.reason)
        self.assert_lift_structure(slow.arms, slow.hands, "half speed")
        self.assertEqual(slow.tokens.shape, (len(slow.arms), 64))
        self.assertGreater(len(slow.arms), 1.2 * n)
        self.assertLessEqual(slow.stats["max_speed"], 0.5)
        k = slow.stats["lift"]["switch_row"]  # updated to the re-timed rows: arms stop here, the hands then move alone
        self.assertEqual(k, cg.lift_switch_row(slow.arms, slow.hands))
        self.assertTrue((slow.arms[k:] == slow.arms[k]).all(axis=1)[:30].all() and (slow.hands[: k + 1] == slow.hands[0]).all())

    def test_gate_backstop_refuses_time(self):
        out = self.cg.close_loop(self.req, self.res, encoder=self.encoder, backstop_s=0.0)
        self.assertFalse(out.ok)
        self.assertIn("time: 0 s backstop", out.reason)
        self.assertFalse(out.stats["gated"])

    def test_correction_reduces_hold_offset(self):
        """One correction pass (commanded += planned - reached) lowers the end-hold arm error, for a startup at 0.25."""
        import make_init_pose as mip

        cg, amp = self.cg, self.amp
        table = TableBox.from_gap(0.25)
        init, _ = mip.solve_init_pose(table, [0.30, 0.20, 0.95], [0.30, -0.20, 0.95], np.zeros(14), Limits())
        req = nominal_request("startup", self.sts.STANCE_ARMS, np.zeros(14), init, table, self.stance_token)
        res = amp.plan(req, self.encoder)
        self.assertTrue(res.ok, res.reason)
        r0 = cg.simulate(req, res.tokens, res.hands)
        rows0 = cg._reached_rows(r0, len(res.arms))
        err0 = np.abs(rows0[-1] - res.arms[-1]).max()
        cmd, planned = cg.corrected(
            res.arms, res.arms, rows0, amp.Scene(table).arm_range, req.limits, res.fps
        )
        np.testing.assert_array_equal(planned[[0, -1]], res.arms[[0, -1]])  # same path ends
        self.assertLessEqual(np.abs(np.diff(cmd, axis=0)).max() * res.fps, req.limits.v_max)  # caps kept
        hands = np.zeros((len(cmd), 14))
        tokens, _ = amp.encode_path(cmd, hands, self.encoder)
        r1 = cg.simulate(req, tokens, hands)
        err1 = np.abs(cg._reached_rows(r1, len(planned))[-1] - planned[-1]).max()
        print(f"end-hold arm error: {err0:.3f} -> {err1:.3f} rad")
        self.assertLess(err1, err0)

    def startup_then_descent(self, gap):
        """Gated startup to an init pose with the palms at (0.30, +-0.20, 0.95) m, then the gated descent requested from
        the reached sim state after the accepted startup (D2; take-over from the measured state at the path start)."""
        import make_init_pose as mip

        cg, amp = self.cg, self.amp
        table = TableBox.from_gap(gap)
        init, _ = mip.solve_init_pose(table, [0.30, 0.20, 0.95], [0.30, -0.20, 0.95], np.zeros(14), Limits())
        up_req = settled_request(
            "startup", self.sts.STANCE_ARMS, np.zeros(14), init, table, self.stance_token
        )
        t0 = time.monotonic()
        up = amp.plan(up_req, self.encoder, gate=cg.close_loop)
        outcome = [(gap, "startup", up.ok, up.reason[:160], round(time.monotonic() - t0, 1))]
        down = None
        if up.ok:
            reached = cg.simulate(up_req, up.tokens, up.hands)
            self.assertEqual(
                cg.gate_problems(reached, up_req.limits), []
            )  # the returned tokens re-simulate clean
            down_req = cg.request_from_reached(  # descent goal: the arms measured at the take-over (the streamer's)
                reached, up_req, "descent", up_req.state.body_q[15:29], up.tokens[-1]
            )
            down_req = dataclasses.replace(  # the startup ends with the fist, which the descent holds (user 12-10)
                down_req, state=dataclasses.replace(down_req.state, hands_cmd=up.hands[-1])
            )
            t0 = time.monotonic()
            down = amp.plan(down_req, self.encoder, gate=cg.close_loop)
            outcome.append((gap, "descent", down.ok, down.reason[:160], round(time.monotonic() - t0, 1)))
            if down.ok:
                again = cg.simulate(down_req, down.tokens, down.hands)
                self.assertEqual(cg.gate_problems(again, down_req.limits), [])
        print(outcome)
        return up, down

    def test_gated_startup_and_descent_gap20(self):
        up, down = self.startup_then_descent(0.20)
        assert_gate_ok(self, up, "startup gap 0.20")
        assert_gate_ok(self, down, "descent gap 0.20")

    def test_gated_startup_and_descent_gap25(self):
        """The reached state may have hand geoms inside the margin (~7.1 cm): the descent retreats up first, then lifts."""
        up, down = self.startup_then_descent(0.25)
        assert_gate_ok(self, up, "startup gap 0.25")
        assert_gate_ok(self, down, "descent gap 0.25")

    def test_gated_gap15_reported(self):
        """Outside the supported range: reported only (ok, or a refusal naming a criterion)."""
        up, down = self.startup_then_descent(0.15)
        for r in [x for x in (up, down) if x is not None]:
            if not r.ok and r.reason.startswith("gate:"):  # a gate refusal names the failing criterion
                self.assertTrue(any(c in r.reason for c in GATE_CRITERIA), r.reason)
            elif not r.ok:  # a planner refusal (validate / solve) says why
                self.assertTrue(r.reason, "empty refusal reason")


@unittest.skipUnless(HAS_SCENE, "needs $GEAR_ROOT with scene_43dof.xml")
class ServiceGateTests(unittest.TestCase):
    def test_service_gate_and_held_token(self):
        pytest.importorskip("mink")
        import socket

        import arm_motion_service as svc
        from arm_motion_service import PlanClient
        from sonic_table_startup import STANCE_ARMS

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        threading.Thread(target=svc.serve, args=(port,), daemon=True).start()  # gate on by default
        client = PlanClient(f"tcp://127.0.0.1:{port}", timeout_s=40.0)
        for _ in range(100):
            if client.ping():
                break
            time.sleep(0.2)
        import closed_loop_gate as cg

        token = cg.pose_token(STANCE_ARMS, cg.load_encoder())
        settled = settled_request(
            "hands", STANCE_ARMS, np.zeros(14), np.zeros(14), TableBox.from_gap(0.20), token
        )
        body = settled.state.body_q
        req = {
            "kind": "hands",
            "state": {
                "body_q": body,
                "hands_meas": np.zeros(14),
                "hands_cmd": np.zeros(14),
                "base_quat": settled.state.base_quat,
                "age_s": 0.05,
            },  # fmt: skip
            "goal": np.load(EXAMPLES / "ready_pose_261020_ep76.npz")["state"][14:],
            "table": dataclasses.asdict(TableBox.from_gap(0.20)),
            "takeover": {"legs": body[:12], "yaw": settled.takeover.yaw},
            "limits": dataclasses.asdict(Limits()),
        }
        rep = client.plan(**req)
        self.assertFalse(rep["ok"])
        self.assertIn("held_token", rep["reason"])
        rep = client.plan(**req, held_token=token)
        self.assertIn("reached_min_table", rep["stats"], rep["reason"])
        self.assertIn("passes", rep["stats"])
        print("service hands request:", rep["ok"], rep["reason"], rep["stats"].get("reached_min_table"))
        self.assertTrue(rep["ok"], rep["reason"])
        self.assertIs(rep["stats"]["gated"], True)  # R25: the gate ran and passed


if __name__ == "__main__":
    unittest.main()
