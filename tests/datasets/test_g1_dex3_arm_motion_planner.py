import dataclasses
import math
import os
import subprocess
import sys
import unittest
from unittest import mock
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[2] / "examples" / "g1_dex3_training"
sys.path.insert(0, str(EXAMPLES))
from arm_motion_planner import (  # noqa: E402
    FIST_HANDS,
    Limits,
    PlanRequest,
    Refused,
    RobotState,
    TableBox,
    Takeover,
    limits_problems,
    retime,
    state_problems,
    table_rule_violation,
    tilt_deg,
    yaw_deg,
)

# sonic_table_startup.initial_pose arms (median first action of the 3152 Unitree joint28 episodes), recorded 2026-12-03
# by running initial_pose() on a copy of the H100 host's datasets/joint28/data.
UNITREE_INIT_ARMS = np.array(
    [-0.144539, 0.119247, 0.131669, 0.151163, -0.090913, -0.168943, -0.088861]
    + [-0.198478, -0.106022, -0.07918, 0.203915, 0.063689, -0.102715, 0.088909]
)

# Init pose for the 8 cm margin (user 12-04): make_init_pose.solve_init_pose at gap 0.20 with the palms at (0.30, +-0.20,
# 0.92) m, hands 0 (palm error 3.5 mm, table clearance 8.19 cm at gaps 0.20 and 0.25), recorded 2026-12-04.
INIT92_ARMS = np.array(
    [-0.029714, 1.089616, -0.34005, -0.182175, -0.316382, -0.153485, -0.034257]
    + [-0.009846, -1.031164, 0.275435, -0.192508, 1.624695, 0.010959, 0.204924]
)

# Init pose of the saved 20 cm session request (req02_startup, 2026-12-10), measured with open hands and with the fist:
# the left wrist is the closest geom either way (8.20 cm at gaps 0.20 and 0.25). Startup and descent (lift path, fist
# hands) need a pose that clears the margin with the fist as well; INIT92_ARMS (solved with open hands) is 6.4 cm with it.
INIT_LIFT_ARMS = np.array(
    [0.028589, 0.940533, -0.246129, -0.279386, -1.543838, -0.053397, -0.002031]
    + [0.000848, -1.023279, 0.302403, -0.236199, 1.616203, -0.064572, 0.111614]
)

# R14 bent-leg poses (user 12-04): legs + waist (body_q[:15]) reached in the Task 7/7b session recordings (decoder +
# physics harness, 2026-12-04): the session stance (gap 0.20, tick 1004, before the startup) and two init holds (gap 0.15
# tick 1485; gap 0.30 stay-at-init run tick 1338). Of every stance / init-hold tick of those recordings (known arm poses
# put on their legs, and the reached poses themselves), these give the minimum of each ALLOWED_BODY_PAIRS pair.
BENT_LEGS_WAIST = {
    "stance gap20": [-0.194557, -0.014221, -0.016096, 0.590262, -0.410137, 0.002388, -0.372907, 0.044424, 0.000234,
                     0.608971, -0.250876, -0.04121, -0.032999, -0.008804, -0.029224],
    "init hold gap15": [-0.197276, -0.003648, 0.046726, 0.554569, -0.333005, 0.014909, -0.320446, 0.02836, 0.037587,
                        0.545784, -0.200298, -0.01009, -0.00398, -0.006856, 0.003679],
    "init hold gap30": [-0.177894, -0.012517, 0.052493, 0.544473, -0.337251, 0.022102, -0.333875, 0.044138, 0.044959,
                        0.520732, -0.155352, -0.021575, -0.007376, -0.005872, 0.002453],
}  # fmt: skip

# NVIDIA deploy stance (Task 8b, s2_gap20 first request, 12-11): legs bent, waist pitched 0.154 rad, hands closed as
# measured at the POSE switch. right_hand_thumb_1 ~ right_hip_roll is ~0.3 cm here, under its 1 cm R14 floor.
DEPLOY_BODY = np.array([
    -0.025299, 0.100456, 0.013609, 0.339557, -0.246501, -0.076669, 0.000987, -0.053513, -0.313794, 0.292118,
    -0.218290, -0.003487, -0.007883, 0.022097, 0.153538, -0.055459, 0.331266, -0.735350, 0.972391, -0.279448,
    -0.083649, 0.144934, -0.091956, -0.306454, 0.738581, 1.009673, 0.294506, 0.020818, -0.252483,
])  # fmt: skip
DEPLOY_QUAT = np.array([0.999364, -0.009953, -0.031601, -0.013189])
DEPLOY_HANDS = np.array([0.0, 0.01, 1.73, -1.53, -1.72, -1.53, -1.73, -0.01, -0.04, -1.72, 1.53, 1.73, 1.53, 1.72])
THUMB_HIP = ("right_hand_thumb_1_link/0", "right_hip_roll_link/0")

HAS_SCENE = Path(
    f"{os.environ.get('GEAR_ROOT', '/nonexistent')}/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
).exists()


def quat_pitch(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, math.sin(a), 0.0])


def quat_yaw(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])


def make_state(body_q=None, hands_cmd=None, hands_meas=None, quat=None, age_s=0.05):
    from sonic_targets import NOMINAL_BODY

    hands_cmd = np.zeros(14) if hands_cmd is None else np.asarray(hands_cmd, float)
    return RobotState(
        body_q=NOMINAL_BODY.copy() if body_q is None else np.asarray(body_q, float),
        hands_meas=hands_cmd.copy() if hands_meas is None else np.asarray(hands_meas, float),
        hands_cmd=hands_cmd,
        base_quat=np.array([1.0, 0, 0, 0]) if quat is None else quat,
        age_s=age_s,
    )


def nominal_takeover(yaw=0.0):
    from sonic_targets import NOMINAL_BODY

    return Takeover(legs=NOMINAL_BODY[:12].copy(), yaw=yaw, hands=np.zeros(14))  # taken over with open hands


class StateProblemTests(unittest.TestCase):
    def problems(self, state, takeover=None):
        return state_problems(state, Limits(), takeover or nominal_takeover())

    def test_nominal_state_is_clean(self):
        self.assertEqual(self.problems(make_state()), [])

    def test_refuses_stale_state(self):
        self.assertIn("stale", " ".join(self.problems(make_state(age_s=0.3))))

    def test_refuses_tilt(self):
        self.assertAlmostEqual(tilt_deg(quat_pitch(6)), 6.0, places=6)
        self.assertIn("tilt", " ".join(self.problems(make_state(quat=quat_pitch(6)))))

    def test_refuses_waist_and_leg_out_of_range(self):
        from sonic_targets import NOMINAL_BODY

        body = NOMINAL_BODY.copy()
        body[12] += 0.25
        self.assertIn("waist", " ".join(self.problems(make_state(body))))
        body = NOMINAL_BODY.copy()
        body[3] += 0.7
        self.assertIn("leg", " ".join(self.problems(make_state(body))))

    def test_leg_sanity_bound(self):
        """User 12-04: legs may bend (SONIC balances forward arms with 0.17-0.22 rad of ankle); only a 0.6 rad sanity
        bound from nominal stays on the streamer side (the feet-planted check is the service's)."""
        from sonic_targets import NOMINAL_BODY

        body = NOMINAL_BODY.copy()
        body[[4, 10]] += 0.22  # both ankles, as measured at the init pose
        body[3] += 0.3  # and a knee, also differing from the take-over legs
        self.assertEqual(self.problems(make_state(body)), [])
        body[3] = NOMINAL_BODY[3] + 0.7
        self.assertEqual(self.problems(make_state(body)), ["leg: more than 0.6 rad from nominal standing"])

    def test_yaw_limit_15(self):
        self.assertEqual(yaw_deg(quat_yaw(10)), pytest.approx(10.0))
        self.assertEqual(self.problems(make_state(quat=quat_yaw(10))), [])
        self.assertEqual(self.problems(make_state(quat=quat_yaw(-10))), [])
        for yaw in (16, -16):
            self.assertIn(
                "moved since take-over: yaw 16.0 deg", " ".join(self.problems(make_state(quat=quat_yaw(yaw))))
            )

    def test_refuses_hands_not_settled(self):
        cmd = np.zeros(14)
        meas = cmd.copy()
        meas[9] += 0.2
        self.assertIn(
            "hands not settled", " ".join(self.problems(make_state(hands_cmd=cmd, hands_meas=meas)))
        )

    def test_refuses_nonfinite(self):
        from sonic_targets import NOMINAL_BODY

        body = NOMINAL_BODY.copy()
        body[20] = np.nan
        self.assertEqual(self.problems(make_state(body)), ["finite"])

    def test_refuses_malformed_input(self):
        for quat in ([0.0, 0, 0, 0], [0.5, 0, 0, 0]):
            self.assertIn("quaternion", " ".join(self.problems(make_state(quat=np.array(quat)))))
        self.assertIn("shape", " ".join(self.problems(make_state(body_q=np.zeros(20)))))
        self.assertIn("shape", " ".join(self.problems(make_state(quat=np.array([1.0, 0, 0])))))
        self.assertIn("stale", " ".join(self.problems(make_state(age_s=-5))))
        short = Takeover(legs=np.zeros(11), yaw=0.0)
        self.assertIn("shape", " ".join(self.problems(make_state(), short)))

    def test_limits_nan_refused_before_tilt(self):
        bad = Limits(max_tilt_deg=np.nan)
        self.assertTrue(limits_problems(bad))
        text = " ".join(state_problems(make_state(quat=quat_pitch(40)), bad, nominal_takeover()))
        self.assertIn("max_tilt_deg", text)  # refused for the limit, not passed with a 40 deg tilt
        self.assertNotIn("tilt:", text)

    def test_limits_types_and_fields(self):
        base = dataclasses.asdict(Limits())
        self.assertEqual(limits_problems(base), [])
        for bad in (True, "0.03", [0.03], np.array([0.03])):
            self.assertIn("not a real number", " ".join(limits_problems({**base, "margin": bad})), repr(bad))
        self.assertIn("unknown field", " ".join(limits_problems({**base, "speed": 1.0})))
        self.assertIn(
            "missing field", " ".join(limits_problems({k: v for k, v in base.items() if k != "a_max"}))
        )
        self.assertIn("start_min <= margin", " ".join(limits_problems(Limits(margin=0.05, start_min=0.06))))
        self.assertIn("must be > 0", " ".join(limits_problems(Limits(wall_s=0.0))))

    def test_limits_only_stricter_than_defaults(self):
        self.assertEqual(limits_problems(Limits(margin=0.10)), [])
        self.assertIn("looser", " ".join(limits_problems(Limits(margin=0.05))))
        self.assertIn("looser", " ".join(limits_problems(Limits(max_tilt_deg=40.0))))
        self.assertIn("looser", " ".join(limits_problems(Limits(hold_s=0.5))))
        self.assertIn("v_max", " ".join(limits_problems(Limits(v_max=2.0))))
        self.assertEqual(
            limits_problems(Limits(feet_tol_m=0.01, feet_tol_deg=2.0, takeover_yaw_deg=10.0)), []
        )
        for k, v in (
            ("feet_tol_m", 0.05),
            ("feet_tol_deg", 9.0),
            ("hand_table_tol", 0.011),
            ("hand_floor", 0.04),
            ("takeover_yaw_deg", 20.0),
            ("leg_tol", 0.7),
        ):
            self.assertIn(f"{k} {v} is looser", " ".join(limits_problems(Limits(**{k: v}))))
        self.assertIn(
            "unknown field",
            " ".join(limits_problems({**dataclasses.asdict(Limits()), "takeover_leg_tol": 0.1})),
        )
        self.assertEqual(limits_problems(Limits(v_max=2.0), allow_v_max=2.0), [])

    def test_from_msg(self):
        msg = {
            "body_q": list(range(29)),
            "left_hand_q": np.arange(7),
            "right_hand_q": np.arange(7),
            "base_quat": list(quat_yaw(10)),
        }
        state = RobotState.from_msg(msg, np.zeros(14), 0.1)
        self.assertEqual(state.body_q.shape, (29,))
        self.assertEqual(state.hands_meas.shape, (14,))
        self.assertEqual(state.age_s, 0.1)
        self.assertAlmostEqual(Takeover.from_msg(msg).yaw, 10.0)
        np.testing.assert_array_equal(Takeover.from_msg(msg).legs, np.arange(12))

    def test_table_from_gap(self):
        self.assertAlmostEqual(TableBox.from_gap(0.05).near_x, 0.13)
        self.assertEqual(TableBox.from_gap(0.05).top_z, 0.80)

    def test_numpy_only_import(self):
        code = (
            "import sys; sys.modules['mujoco'] = None; sys.modules['mink'] = None\n"
            f"sys.path.insert(0, {str(EXAMPLES)!r})\n"
            "import numpy as np, arm_motion_planner as p\n"
            "from sonic_targets import NOMINAL_BODY\n"
            "s = p.RobotState(NOMINAL_BODY.copy(), np.zeros(14), np.zeros(14), np.array([1., 0, 0, 0]), 0.0)\n"
            "print(p.state_problems(s, p.Limits(), p.Takeover(NOMINAL_BODY[:12].copy(), 0.0)))\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")


class TableRuleTests(unittest.TestCase):
    def check(self, *columns):
        return table_rule_violation(
            np.array(columns).T / 100, margin=0.03, start_min=0.005, names=["elbow", "finger"]
        )

    def test_running_max(self):
        self.assertIsNotNone(self.check([1.5, 2.5, 1.6]))  # rose to 2.5 cm: may not fall back to 1.6
        self.assertIsNotNone(self.check([1.5, 1.45]))  # a drop of the full 0.5 mm tolerance
        self.assertIsNone(self.check([1.5, 1.47]))
        self.assertIsNone(self.check([1.5, 2.0, 3.5, 3.0]))
        self.assertIsNotNone(self.check([1.5, 3.0, 2.99]))  # reached the margin: stays at it
        self.assertIsNotNone(self.check([0.4, 0.6]))  # under start_min

    def test_hand_rule(self):
        from arm_motion_planner import hand_rule

        lim = Limits()  # margin 8 cm, hand tolerance 1 cm, floor 5 cm (user 12-11): never stricter than the 1 cm rule
        for cm, ok in (
            ([5.6, 4.7], True), ([5.6, 4.6], False), ([8.03, 7.1], True), ([9.0, 6.9], True), ([9.0, 5.0], True),
            ([9.0, 4.99], False), ([5.66, 4.99], True), ([3.0, 2.1], True), ([3.0, 1.9], False),
        ):
            d = np.array([cm]).T / 100
            self.assertIsNotNone(table_rule_violation(d, lim.margin, lim.start_min))  # an arm path: refused
            self.assertEqual(table_rule_violation(d, *hand_rule(lim)) is None, ok, cm)
        self.assertIsNotNone(self.check([1.5, np.nan]))

    def test_per_geom(self):
        why = self.check(
            [1.5, 1.5, 1.5], [6.0, 3.0, 1.4]
        )  # an elbow at 1.5 cm lends nothing to a finger at 6 cm
        self.assertIn("finger", why)


class RetimeTests(unittest.TestCase):
    def test_retime_caps_speed_and_acc(self):
        rng = np.random.default_rng(0)
        u = np.linspace(0, 1, 300)[:, None]
        path = 0.6 * np.sin(2 * np.pi * (u * rng.uniform(0.3, 0.8, 14) + rng.uniform(0, 1, 14)))
        out = retime(path, 1.0, 4.0, 1.0)
        self.assertLessEqual(np.abs(np.diff(out, axis=0)).max() * 30, 1.0 + 1e-6)
        self.assertLessEqual(np.abs(np.diff(out, 2, axis=0)).max() * 900, 4.0 * 1.05)
        np.testing.assert_array_equal(out[:30], np.broadcast_to(path[0], (30, 14)))
        np.testing.assert_array_equal(out[-30:], np.broadcast_to(path[-1], (30, 14)))
        tiny = retime(np.array([np.zeros(14), np.full(14, 0.01)]), 1.0, 4.0, 1.0, min_s=1.0)
        moving = np.flatnonzero(np.abs(np.diff(tiny, axis=0)).max(1) > 0)
        self.assertGreaterEqual(moving[-1] - moving[0] + 1, 30)
        np.testing.assert_array_equal(tiny[-1], np.full(14, 0.01))


@unittest.skipUnless(HAS_SCENE, "GEAR_ROOT has no scene_43dof.xml")
class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pytest.importorskip("mink")
        import arm_motion_planner as amp
        import mujoco
        from sonic_roundtrip_audit import DEFAULT
        from sonic_table_startup import STANCE_ARMS

        cls.mujoco, cls.amp, cls.DEFAULT, cls.STANCE = mujoco, amp, DEFAULT, STANCE_ARMS
        ready = np.load(EXAMPLES / "ready_pose_261020_ep76.npz")["state"]
        cls.ready_arms, cls.ready_hands = ready[:14].astype(float), ready[14:].astype(float)
        cls.scene = amp.Scene(TableBox.from_gap(0.05))

    def state(self, arms, hands=None, quat=None):
        body = self.DEFAULT.copy()
        body[15:29] = arms
        return make_state(body, hands_cmd=hands, quat=quat)

    def table_at_clearance(self, state, clearance):
        """A table (from a gap of 0.05 m) whose top is moved until the state's table clearance is `clearance`."""
        top_z = 0.80
        for _ in range(30):  # clearance falls monotonically as the top rises under the hands: bisect
            table = TableBox(near_x=0.13, top_z=top_z)
            scene = self.amp.Scene(table)
            got = scene.clearances(scene.set_state(state, nominal_takeover()))[0]
            if abs(got - clearance) < 2e-4:
                return table
            top_z += (got - clearance) * 0.8
        self.fail(f"no table height gives clearance {clearance}")

    def request(self, state, goal, table, kind="return"):
        return PlanRequest(1, kind, state, np.asarray(goal, float), table, nominal_takeover(), Limits())

    def validate(self, state, goal, table, kind="return"):
        self.amp.validate(self.request(state, goal, table, kind), self.amp.Scene(table))

    def feet_request(self, legs_now):
        """A "return" request holding the ready-pose arms (clear of the thighs), the table far away (gap 0.50)."""
        body = self.DEFAULT.copy()
        body[15:29] = self.ready_arms
        body[:12] = legs_now
        table = TableBox.from_gap(0.50)
        state = make_state(body, hands_cmd=self.ready_hands)
        return PlanRequest(1, "return", state, self.ready_arms, table, nominal_takeover(), Limits()), table

    def test_legs_bend_but_feet_planted_accepted(self):
        """Both legs bend the same way (knees and ankle pitch: the feet stay parallel, side by side): 0.2 rad from
        nominal and from the take-over legs, no refusal."""
        legs = self.DEFAULT[:12].copy()
        legs[[3, 9]] += 0.2
        legs[[4, 10]] -= 0.2
        req, table = self.feet_request(legs)
        scene = self.amp.Scene(table)
        moved_m, moved_deg = scene.feet_moved(legs, self.DEFAULT[:12])
        self.assertLess(moved_m, 1e-6)
        self.assertLess(moved_deg, 1e-3)
        self.amp.validate(req, scene)  # no refusal

    def right_foot_legs(self, shift, turn_deg):
        """Legs (from DEFAULT) whose right ankle sits `shift` (m, pelvis frame) from DEFAULT's and turned turn_deg about
        its own vertical axis; left leg unchanged. Gauss-Newton on the right leg joints."""
        legs = self.DEFAULT[:12].copy()
        scene = self.scene
        _, _, p0, r0 = scene.feet(legs)
        c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
        p_goal, r_goal = p0 + shift, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ r0

        def err(x):
            _, _, p, r = scene.feet(x)
            e = r @ r_goal.T
            return np.r_[
                p - p_goal, 0.5 * np.array([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]])
            ]

        for _ in range(20):
            e = err(legs)
            jac = np.stack([(err(legs + 1e-6 * np.eye(12)[j]) - e) / 1e-6 for j in range(6, 12)], axis=1)
            legs[6:12] -= np.linalg.lstsq(jac, e, rcond=None)[0]
        self.assertLess(np.abs(err(legs)).max(), 1e-6)
        return legs

    def test_one_foot_turning_reads_as_yaw_not_translation(self):
        """A foot turning 10 deg about its own ankle, no translation: < 0.5 cm of translation, 10 deg of relative yaw;
        refused on the yaw only."""
        legs = self.right_foot_legs(np.zeros(3), 10.0)
        req, table = self.feet_request(legs)
        scene = self.amp.Scene(table)
        moved_m, moved_deg = scene.feet_moved(legs, self.DEFAULT[:12])
        self.assertLess(moved_m, 0.005)
        self.assertAlmostEqual(moved_deg, 10.0, places=2)
        with self.assertRaisesRegex(Refused, r"feet moved since take-over: relative yaw 10\.0 deg") as e:
            self.amp.validate(req, scene)
        self.assertNotIn("translation", e.exception.reason)

    def test_step_refused_on_translation(self):
        """One foot moved 4.5 cm (forward, then sideways) relative to the other, no turn: refused on the translation."""
        for shift in ((0.045, 0, 0), (0, -0.045, 0)):
            legs = self.right_foot_legs(np.array(shift), 0.0)
            req, table = self.feet_request(legs)
            scene = self.amp.Scene(table)
            moved_m, moved_deg = scene.feet_moved(legs, self.DEFAULT[:12])
            self.assertAlmostEqual(moved_m, 0.045, places=4)
            self.assertLess(moved_deg, 0.01)
            with self.assertRaisesRegex(Refused, r"feet moved since take-over: translation 4\.5 cm") as e:
                self.amp.validate(req, scene)
            self.assertNotIn("yaw", e.exception.reason)

    def test_body_turn_with_feet_planted_accepted(self):
        """The pelvis turns 4 deg on planted feet and the base yaw reports it: the feet did not move."""
        legs = self.DEFAULT[:12].copy()
        f0 = self.scene.feet(legs)
        c, s = math.cos(math.radians(-4.0)), math.sin(math.radians(-4.0))
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # the feet seen from a pelvis turned +4 deg
        f1 = tuple(rz @ v for v in f0)
        self.assertLess(self.amp.feet_change(f0, f1, 4.0)[0], 1e-6)
        self.assertGreater(self.amp.feet_change(f0, f1, 0.0)[0], 0.015)  # without the base yaw: ~1.7 cm
        self.assertLess(self.amp.feet_change(f0, f1, 4.0)[1], 1e-6)

    def test_nominal_state_frame(self):
        q = self.scene.set_state(make_state(), nominal_takeover())
        np.testing.assert_allclose(q[3:7], [1, 0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(q[:2], 0)
        self.scene.robot.d.qpos[:] = q
        self.mujoco.mj_kinematics(self.scene.m, self.scene.robot.d)
        self.assertLess(abs(self.scene.robot.sole_min_z()), 1e-3)

    def test_yaw_since_takeover_turns_robot_not_table(self):
        state0 = self.state(self.ready_arms, self.ready_hands)
        state4 = replace(state0, base_quat=quat_yaw(4))
        self.assertEqual(state_problems(state4, Limits(), nominal_takeover()), [])
        q0 = self.scene.set_state(state0, nominal_takeover())
        q4 = self.scene.set_state(state4, nominal_takeover())
        np.testing.assert_allclose(q4[3:7], quat_yaw(4), atol=1e-9)
        for takeover_yaw, now in ((30, 34), (178, -178)):  # the second one wraps around +-180
            st = replace(state0, base_quat=quat_yaw(now))
            q = self.scene.set_state(st, nominal_takeover(takeover_yaw))
            np.testing.assert_allclose(q[3:7], quat_yaw(4), atol=1e-9, err_msg=f"{takeover_yaw} -> {now}")

        def palm_and_table(q):
            d = self.mujoco.MjData(self.scene.m)
            d.qpos[:] = q
            self.mujoco.mj_kinematics(self.scene.m, d)
            tid = self.mujoco.mj_name2id(self.scene.m, self.mujoco.mjtObj.mjOBJ_GEOM, "table_top")
            return self.scene.robot.palms(d), d.geom_xpos[tid].copy(), d.geom_xmat[tid].copy()

        p0, t0, m0 = palm_and_table(q0)
        p4, t4, m4 = palm_and_table(q4)
        a = math.radians(4)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        np.testing.assert_allclose(p4[:, :2], p0[:, :2] @ rot.T, atol=1e-6)
        np.testing.assert_allclose(p4[:, 2], p0[:, 2], atol=1e-6)
        np.testing.assert_array_equal(t0, t4)
        np.testing.assert_array_equal(m0, m4)
        table = self.table_at_clearance(state0, 0.03)
        scene = self.amp.Scene(table)
        c0 = scene.clearances(scene.set_state(state0, nominal_takeover()))[0]
        c4 = scene.clearances(scene.set_state(state4, nominal_takeover()))[0]
        self.assertNotAlmostEqual(c0, c4, places=3)

    def test_hand_order_maps_like_streamer(self):
        # measured hand q is already in command order (stream_backends.observation_state); slot i drives ACTION_NAMES[14 + i]
        from sonic_targets import ACTION_NAMES

        for side, names in (("left", ACTION_NAMES[14:21]), ("right", ACTION_NAMES[21:28])):
            raw = np.arange(1, 8) * 0.1 + (0.5 if side == "right" else 0.0)
            msg = {
                "body_q": self.DEFAULT,
                "left_hand_q": raw if side == "left" else np.zeros(7),
                "right_hand_q": raw if side == "right" else np.zeros(7),
                "base_quat": [1, 0, 0, 0],
            }
            state = RobotState.from_msg(msg, np.zeros(14), 0.0)
            state = replace(state, hands_cmd=state.hands_meas.copy())
            q = self.scene.set_state(state, nominal_takeover())
            for name, want in zip(names, raw, strict=True):
                jid = self.mujoco.mj_name2id(self.scene.m, self.mujoco.mjtObj.mjOBJ_JOINT, name)
                self.assertAlmostEqual(q[self.scene.m.jnt_qposadr[jid]], want, places=9, msg=name)

    def test_refuses_table_units(self):
        state = self.state(self.STANCE)
        for table in (
            TableBox(near_x=18, top_z=80),
            TableBox(near_x=18, top_z=0.8),
            TableBox(near_x=0.81, top_z=0.8),
        ):
            with self.assertRaisesRegex(Refused, "table"):
                self.validate(state, self.STANCE, table)
        self.assertEqual(self.amp.table_problems(TableBox.from_gap(0.05)), [])
        self.assertTrue(self.amp.table_problems(TableBox(near_x=0.3, top_z=80)))

    def test_nan_clearance_refuses(self):
        from unittest import mock

        table = TableBox.from_gap(0.15)
        scene = self.amp.Scene(table)
        req = self.request(self.state(self.STANCE), self.STANCE, table)
        with (
            mock.patch.object(scene, "table_distances", return_value=np.full(len(scene.table_geoms), np.nan)),
            self.assertRaises(Refused),
        ):
            self.amp.validate(req, scene)

    def test_scene_must_match_request_table(self):
        req = self.request(self.state(self.STANCE), self.STANCE, TableBox.from_gap(0.15))
        with self.assertRaises(ValueError):
            self.amp.validate(req, self.scene)

    def test_goal_limit_tolerance(self):
        state = self.state(self.ready_arms, self.ready_hands)
        table = self.table_at_clearance(state, 0.04)
        lo = self.amp.Scene(table).hand_range[:, 0]
        j = int(np.argmin(np.abs(lo)))  # a joint whose lower limit is 0: the open hand sits on it
        for delta, ok in ((0.003, True), (0.05, False)):
            goal = np.zeros(14)
            goal[j] = lo[j] - delta
            if ok:
                self.validate(state, goal, table, "hands")
            else:
                with self.assertRaisesRegex(Refused, "joint limit"):
                    self.validate(state, goal, table, "hands")

    def test_hands_goal_may_start_inside_margin(self):
        state = self.state(self.ready_arms, self.ready_hands)
        table = self.table_at_clearance(state, 0.015)
        self.validate(state, np.zeros(14), table, "hands")  # open fingers do not get closer than the start
        with self.assertRaisesRegex(Refused, "goal clearance"):
            self.validate(state, np.zeros(14), table, "return")  # an arm kind still needs the full margin

    def test_refuses_goal_inside_margin(self):
        state = self.state(self.STANCE)
        goal_state = self.state(
            self.ready_arms, self.ready_hands
        )  # hands raised in front, like NVIDIA's standing pose
        table = self.table_at_clearance(goal_state, 0.01)
        with self.assertRaisesRegex(Refused, "goal clearance"):
            self.validate(state, self.ready_arms, table)

    def test_refuses_goal_outside_joint_limits(self):
        goal = self.STANCE.copy()
        goal[3] = 5.0
        with self.assertRaisesRegex(Refused, "joint limit"):
            self.validate(self.state(self.STANCE), goal, TableBox.from_gap(0.3))

    def test_stance_goal_allowed_but_goal_in_torso_refused(self):
        table = TableBox.from_gap(0.15)
        state = self.state(self.STANCE)  # the thumbs overlap the hip-roll hulls (allowed pairs, R14)
        self.validate(state, self.STANCE, table)
        goal = self.STANCE.copy()
        goal[1] = -0.2  # left shoulder roll into the torso: about -3.7 cm
        with self.assertRaisesRegex(Refused, "goal self-collision"):
            self.validate(state, goal, table)
        with self.assertRaisesRegex(Refused, "start self-collision"):
            self.validate(self.state(goal), self.STANCE, table)

    def test_unlisted_pair_under_body_min_refused(self):
        table = TableBox.from_gap(0.15)
        scene = self.amp.Scene(table)
        q0 = scene.set_state(self.state(self.STANCE), nominal_takeover())
        d0 = scene.pair_distances(q0)
        listed = [i for i, n in enumerate(scene.pair_names) if n in self.amp.ALLOWED_BODY_PAIRS]
        self.assertLess(d0[listed].min(), 0.0)  # a listed pair overlaps at the start
        goal = self.STANCE.copy()
        goal[1] -= 0.25  # left shoulder roll: the upper arm comes to about 0.6 cm from the torso (not listed)
        dg = scene.pair_distances(scene.set_state(self.state(goal), nominal_takeover()))
        floors = scene.pair_floors(Limits())
        self.assertTrue((dg[listed] >= floors[listed]).all())  # every listed pair stays above its floor
        i = int(np.argmin(np.where(np.isin(np.arange(len(dg)), listed), np.inf, dg)))
        self.assertTrue(0 < dg[i] < 0.01, dg[i])
        self.validate(self.state(self.STANCE), goal, table)  # user 12-11: per-path floor min(start, goal) - 1 mm
        goal[1] -= 0.07  # about -0.6 cm: the old -2 cm penetration rule would have passed it; under 1 mm is refused
        with self.assertRaisesRegex(Refused, "goal self-collision: left_shoulder_yaw_link/0 to torso_link/0"):
            self.validate(self.state(self.STANCE), goal, table)

    def test_allowed_pairs_are_the_measured_ones(self):
        scene = self.amp.Scene(TableBox.from_gap(0.3))
        poses = [
            (self.DEFAULT[15:29], None),
            (self.STANCE, None),
            (UNITREE_INIT_ARMS, None),
            (self.ready_arms, self.ready_hands),
        ]
        states = [self.state(a, h) for a, h in poses]
        for legs in BENT_LEGS_WAIST.values():  # the same arm poses on the reached bent legs (user 12-04)
            for st in states[: len(poses)]:
                body = st.body_q.copy()
                body[:15] = legs
                states.append(replace(st, body_q=body))
        d = np.stack([scene.pair_distances(scene.set_state(st, nominal_takeover())) for st in states])
        under = {
            scene.pair_names[i]: d[:, i].min() - 0.002 for i in np.flatnonzero(d.min(0) < Limits().body_min)
        }
        self.assertEqual(set(under), set(self.amp.ALLOWED_BODY_PAIRS))
        for name, floor in self.amp.ALLOWED_BODY_PAIRS.items():
            self.assertAlmostEqual(floor, under[name], delta=1e-4, msg=name)

    def test_refuses_unknown_kind(self):
        table = TableBox.from_gap(0.15)
        with self.assertRaisesRegex(Refused, "kind"):
            self.validate(self.state(self.STANCE), self.STANCE, table, kind="dance")

    def test_start_clearance_three_cases(self):
        start = self.state(self.ready_arms, self.ready_hands)
        with self.assertRaisesRegex(Refused, "start clearance"):
            self.validate(start, self.STANCE, self.table_at_clearance(start, 0.003))
        goal = self.DEFAULT[15:29].copy()
        goal[[3, 10]] = (
            1.5  # elbows bent, hands up: >= 11.9 cm from each of these tables (>= the 8 cm margin)
        )
        for c in (0.015, 0.04, 0.09):  # 0.5 cm .. margin: allowed (the start rule); >= margin: normal
            self.validate(start, goal, self.table_at_clearance(start, c))

    def test_distance_prefilter_is_exact(self):
        mj, scene = self.mujoco, self.scene
        k, ft = scene.robot.kin, np.zeros(6)
        for arms, hands in (
            (self.STANCE, None),
            (UNITREE_INIT_ARMS, None),
            (self.ready_arms, self.ready_hands),
        ):
            q = scene.set_state(self.state(arms, hands), nominal_takeover())
            for distmax in (0.5, 0.02):
                got = np.r_[scene.table_distances(q, distmax), scene.pair_distances(q, distmax)]
                pairs = [(g, scene.table_geom) for g in scene.table_geoms] + scene.self_pairs
                k.qpos[:] = q
                mj.mj_kinematics(scene.m, k)
                want = [mj.mj_geomDistance(scene.m, k, a, b, distmax, ft) for a, b in pairs]
                np.testing.assert_array_equal(got, want)

    def test_verify_catches_table_crossing(self):
        scene = self.scene  # gap 0.05
        q0 = scene.set_state(self.state(self.STANCE), nominal_takeover())
        arms = retime(np.linspace(self.STANCE, UNITREE_INIT_ARMS, 50), 1.0, 4.0, 1.0)
        with self.assertRaisesRegex(Refused, "^verify"):
            self.amp.verify(scene, q0, arms, np.zeros((len(arms), 14)), Limits())

    def test_verify_refuses_caps_start_and_nan(self):
        scene = self.scene
        q0 = scene.set_state(self.state(self.STANCE), nominal_takeover())
        arms, hands = np.tile(self.STANCE, (60, 1)), np.zeros((60, 14))
        self.amp.verify(scene, q0, arms, hands, Limits())

        def refused(a, h, why):
            with self.assertRaisesRegex(Refused, f"^verify.*{why}"):
                self.amp.verify(scene, q0, a, h, Limits())

        jump = arms.copy()
        jump[30:, 3] += 0.05  # 1.5 rad/s for one row
        refused(jump, hands, "speed")
        other = hands.copy()
        other[:, 9] = 0.3  # not the measured hands
        refused(arms, other, "start")
        nan = arms.copy()
        nan[40, 0] = np.nan
        refused(nan, hands, "finite")

    def test_verify_checks_hands_of_every_sample(self):
        open_hands = np.zeros(14)
        state = self.state(UNITREE_INIT_ARMS, open_hands)
        scene = self.amp.Scene(
            TableBox(near_x=0.25, top_z=0.80)
        )  # hands over the top: palm geoms 3.45 cm above it
        q0 = scene.set_state(state, nominal_takeover())
        rng = np.random.default_rng(0)
        touch = None
        for _ in range(3000):  # a finger configuration that reaches the table, with no self-collision
            hands = rng.uniform(*scene.hand_range.T)
            q = q0.copy()
            q[scene.hand_qadr] = hands
            if scene.table_distances(q).min() < 0 and scene.self_collision(q, Limits()) is None:
                touch = hands
                break
        self.assertIsNotNone(touch, "no finger configuration touches the table")
        arms = np.tile(UNITREE_INIT_ARMS, (150, 1))
        self.amp.verify(scene, q0, arms, np.zeros((150, 14)), Limits())  # open hands everywhere: passes
        hands = retime(
            np.array([open_hands, touch, open_hands]), 1.0, 4.0, 1.0
        )  # fingers reach down mid-path
        arms = np.tile(UNITREE_INIT_ARMS, (len(hands), 1))
        with self.assertRaisesRegex(Refused, "^verify.*table"):
            self.amp.verify(scene, q0, arms, hands, Limits())

    def test_plan_arm_ok_end_to_end(self):
        table = TableBox.from_gap(0.20)
        res = self.amp.plan(self.request(self.state(self.STANCE), INIT_LIFT_ARMS, table, "startup"))
        self.assertTrue(res.ok, res.reason)
        n = len(res.arms)
        self.assertEqual(res.arms.shape, (n, 14))
        self.assertEqual(res.tokens.shape, (n, 64))
        np.testing.assert_array_equal(res.hands[0], np.zeros(14))
        np.testing.assert_array_equal(res.hands[-1], FIST_HANDS)
        self.assertGreaterEqual(res.stats["min_table"], Limits().margin - 1e-3)
        self.assertLessEqual(res.stats["max_speed"], 1.0 + 1e-6)
        self.assertLessEqual(res.stats["plan_s"], Limits().wall_s)
        np.testing.assert_array_equal(res.arms[:30], np.broadcast_to(self.STANCE, (30, 14)))
        np.testing.assert_array_equal(res.arms[-30:], np.broadcast_to(INIT_LIFT_ARMS, (30, 14)))
        self.assertEqual(res.fps, 30)

    def test_plan_hands_path(self):
        table = TableBox.from_gap(0.20)
        lo, hi = self.amp.Scene(table).hand_range.T
        closed = np.where(
            hi >= -lo, np.minimum(0.5, hi), np.maximum(-0.5, lo)
        )  # 0.5 rad toward each joint's wide side
        state = self.state(INIT92_ARMS, closed)
        res = self.amp.plan(self.request(state, np.zeros(14), table, "hands"))
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(res.tokens.shape, (0, 64))
        np.testing.assert_array_equal(res.arms, np.broadcast_to(INIT92_ARMS, res.arms.shape))
        np.testing.assert_array_equal(res.hands[0], closed)
        np.testing.assert_array_equal(res.hands[-1], np.zeros(14))
        moving = np.flatnonzero(np.abs(np.diff(res.hands, axis=0)).max(1) > 0)
        self.assertGreaterEqual((moving[-1] - moving[0] + 1) / 30, 1.0)
        self.assertGreaterEqual(res.stats["n_checked"], 200)
        with mock.patch.object(self.amp, "table_rule_violation", wraps=table_rule_violation) as rule:
            self.assertTrue(self.amp.plan(self.request(state, np.zeros(14), table, "hands")).ok)
        rules = {c.args[1:5] for c in rule.call_args_list}
        self.assertEqual(rules, {self.amp.hand_rule(Limits())})  # validate and verify both use the hand rule

    def test_verify_checks_between_rows(self):
        # both rows clear the table board by > margin; the straight motion between them passes through it
        mj = self.mujoco
        arms = {}
        for name, delta in (("up", -0.9), ("mid", 0.0), ("down", 0.9)):  # far enough to clear the 8 cm margin
            a = UNITREE_INIT_ARMS.copy()
            a[[3, 10]] += delta  # both elbows: the hands swing up or down
            arms[name] = a
        probe = self.amp.Scene(TableBox(near_x=0.25, top_z=0.80))

        def palm_z(a):
            k = probe.robot.kin
            k.qpos[:] = probe.set_state(self.state(a), nominal_takeover())
            mj.mj_kinematics(probe.m, k)
            return probe.robot.palms(k)[:, 2].mean()

        scene = self.amp.Scene(
            TableBox(near_x=0.25, top_z=palm_z(arms["mid"]) + 0.015)
        )  # 3 cm board at mid palms
        q0 = scene.set_state(self.state(arms["up"]), nominal_takeover())
        rows = np.array([arms["up"]] * 3 + [arms["down"]] * 3)
        d = np.array(
            [scene.table_distances(scene.set_state(self.state(a), nominal_takeover())) for a in rows]
        )
        self.assertGreater(d.min(), Limits().margin)
        self.assertIsNone(table_rule_violation(d, Limits().margin, 0.005))  # every row passes on its own
        q_mid = scene.set_state(self.state(arms["mid"]), nominal_takeover())
        self.assertLess(scene.table_distances(q_mid).min(), 0)
        with self.assertRaisesRegex(
            Refused, "^verify.*table"
        ):  # fps 0.5: 1.8 rad per row = 0.9 rad/s, within the caps
            self.amp.verify(scene, q0, rows, np.zeros((6, 14)), Limits(), fps=0.5)

    def test_descent_init_to_stance_plans(self):
        for gap in (0.20, 0.25):
            req = PlanRequest(
                1,
                "descent",
                self.state(INIT_LIFT_ARMS, FIST_HANDS),
                self.STANCE,
                TableBox.from_gap(gap),
                nominal_takeover(),
                Limits(),
            )
            res = self.amp.plan(req)
            self.assertTrue(res.ok, f"gap {gap}: {res.reason}")
            n = len(res.arms)
            self.assertEqual(res.tokens.shape, (n, 64))
            np.testing.assert_array_equal(res.hands[0], FIST_HANDS)
            np.testing.assert_array_equal(res.hands[-30:], np.zeros((30, 14)))
            np.testing.assert_array_equal(res.arms[:30], np.broadcast_to(INIT_LIFT_ARMS, (30, 14)))
            np.testing.assert_array_equal(res.arms[-30:], np.broadcast_to(self.STANCE, (30, 14)))
            self.assertGreaterEqual(
                res.stats["min_table"], Limits().margin
            )  # start and goal both over the margin
            self.assertLessEqual(res.stats["max_speed"], 1.0)
            self.assertLessEqual(res.stats["max_acc"], 4.0)
            self.assertLessEqual(res.stats["plan_s"], Limits().wall_s)

    def test_arm_paths_not_wiggly(self):
        """R19 for the posture-search kind ("return"); the lift path is a fixed detour (see the lift tests)."""
        straight = np.abs(INIT92_ARMS - self.STANCE).max()
        for start, goal in ((self.STANCE, INIT92_ARMS), (INIT92_ARMS, self.STANCE)):
            for gap in (0.20, 0.25):
                res = self.amp.plan(self.request(self.state(start), goal, TableBox.from_gap(gap), "return"))
                self.assertTrue(res.ok, f"gap {gap}: {res.reason}")
                self.assertLessEqual(res.stats["path_rad"], 3.0 * straight, f"gap {gap}")  # R19
                self.assertLessEqual(res.stats["duration_s"] - 2 * Limits().hold_s, 12.0, f"gap {gap}")

    def test_plan_falls_back_to_unsmoothed_path(self):
        from unittest import mock

        def bad_shortcut(scene, path, limits, deadline, **kw):
            return path[[0, -1]]  # straight start -> goal: through the margin at the table edge at gap 0.20

        req = self.request(self.state(self.STANCE), INIT92_ARMS, TableBox.from_gap(0.20), "return")
        with mock.patch.object(self.amp, "_shortcut", side_effect=bad_shortcut) as patched:
            res = self.amp.plan(req)
        self.assertTrue(patched.called)
        self.assertTrue(res.ok, res.reason)
        self.assertFalse(res.stats["smoothed"])
        self.assertIn("verify", res.stats["smoothed_refused"])
        self.assertGreater(res.stats["path_rad"], 1.5 * np.abs(INIT92_ARMS - self.STANCE).max())

    def test_verify_rotation_bound_subdivides(self):
        scene = self.amp.Scene(TableBox(near_x=0.6, top_z=0.8))  # far from the hands
        q0 = scene.set_state(self.state(UNITREE_INIT_ARMS), nominal_takeover())
        arms = retime(
            np.array([UNITREE_INIT_ARMS, UNITREE_INIT_ARMS + np.eye(14)[4] * 0.3]), 1.0, 4.0, 1.0
        )  # left wrist roll
        hands = np.zeros((len(arms), 14))
        plain = self.amp.verify(scene, q0, arms, hands, Limits())["n_checked"]
        self.assertEqual(plain, math.ceil((len(arms) - 1) / 30 * 200) + 1)  # no subdivision: < 5 mm per check
        g = scene.table_names.index("left_wrist_roll_link/0")
        scene.m.geom_rbound[scene.table_geoms[g]] = 2.0  # same centre travel, a far larger rotating radius
        bigger = self.amp.verify(scene, q0, arms, hands, Limits())["n_checked"]
        self.assertGreater(bigger, plain)  # centre + rbound * angle over 5 mm: subdivided

    def test_verify_refuses_motion_without_rest(self):
        scene = self.amp.Scene(TableBox(near_x=0.6, top_z=0.8))  # far from the hands
        ramp = UNITREE_INIT_ARMS + np.outer(
            np.arange(20) / 30 * 0.5, np.eye(14)[4]
        )  # 0.5 rad/s from the first row on
        for arms in (ramp, ramp[::-1]):  # starts at speed; ends at speed
            q = scene.set_state(self.state(arms[0]), nominal_takeover())
            with self.assertRaisesRegex(Refused, "^verify: joint acceleration"):
                self.amp.verify(scene, q, arms, np.zeros((20, 14)), Limits())

    def test_backward_solve_respects_start_rule(self):
        from unittest import mock

        scene = self.scene  # gap 0.05: the stance wrists start under the margin
        q0 = scene.set_state(self.state(self.STANCE), nominal_takeover())
        d0 = scene.table_distances(q0)
        self.assertLess(d0.min(), Limits().margin)
        dip = None
        for j in range(14):  # an arm joint step that brings a geom closer to the table than at the start
            for step in (0.05, -0.05):
                q = q0.copy()
                q[scene.arm_qadr[j]] += step
                if table_rule_violation(
                    np.stack([d0, scene.table_distances(q)]), Limits().margin, 0.005
                ) and (scene.self_collision(q, Limits()) is None):
                    dip = q
        self.assertIsNotNone(dip)
        q_goal = q0.copy()
        q_goal[scene.arm_qadr] = UNITREE_INIT_ARMS
        calls = []

        def fake_solve(scene_, q_from, goal, limits, vias, deadline, **kw):
            calls.append(q_from)
            if len(calls) == 1:
                raise Refused("stalled")  # forward stalls
            return np.stack([q_goal, dip, q0])  # backward: goal -> dip -> start

        with (
            mock.patch.object(self.amp, "_solve_one", side_effect=fake_solve),
            mock.patch.object(
                self.amp, "_retreat", lambda scene, q, limits, deadline, **kw: q[None]
            ),  # the solve only (R23)
            self.assertRaisesRegex(Refused, "start rule"),
        ):
            self.amp.solve_path(scene, q0, UNITREE_INIT_ARMS, Limits())
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[1], q_goal)  # the backward solve starts at the goal

    def test_r22_floors_follow_a_start_inside_the_margin(self):
        """R22: a table geom under the margin at the real path start gets the mink floor d_start - 0.5 mm (never lower),
        every other geom margin + SOLVER_PAD; a path where that geom comes closer than that is refused (R15, verify)."""
        lim = Limits()
        pad = lim.margin + self.amp.SOLVER_PAD
        table = TableBox.from_gap(0.20)
        scene = self.amp.Scene(table)
        arms = INIT92_ARMS.copy()
        arms[6] += 0.32  # left wrist yaw: the left thumb comes to ~7.1 cm, inside the 8 cm margin
        q0 = scene.set_state(self.state(arms), nominal_takeover())
        d0 = scene.table_distances(q0)
        under = d0 < pad
        self.assertTrue(((d0 < 0.072) & (d0 > 0.07)).any())
        floors = self.amp.table_floors(scene, q0, lim)
        np.testing.assert_allclose(floors[under], d0[under] - 0.0005, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(floors[~under], pad)
        # never looser than min(margin + pad, start - the R15 tolerance)
        self.assertTrue((floors >= np.minimum(pad, d0 - 0.0005) - 1e-12).all())
        _, mink_limits, _ = self.amp._ik_problem(scene, q0, lim, floors)
        _, plain, _ = self.amp._ik_problem(scene, q0, lim)
        self.assertEqual(len(mink_limits) - len(plain), int(under.sum()))  # one extra limit per relaxed geom
        g = int(np.argmin(d0))
        closer = None
        for j in range(14):  # an arm step that brings that geom 1 mm or more closer than its start
            for step in (0.02, -0.02):
                q = q0.copy()
                q[scene.arm_qadr[j]] += step
                if scene.table_distances(q)[g] < d0[g] - 0.001 and scene.self_collision(q, lim) is None:
                    closer = q[scene.arm_qadr]
        self.assertIsNotNone(closer)
        path = retime(np.array([arms, closer]), lim.v_max, lim.a_max, lim.hold_s)
        with self.assertRaisesRegex(Refused, "^verify: table rule"):
            self.amp.verify(scene, q0, path, np.zeros((len(path), 14)), lim)

    def test_r23_retreat_from_a_start_inside_the_margin(self):
        """R23: starts with a hand geom at 6.9-7.1 cm (margin 8 cm) retreat straight up first, then plan a return that
        passes verify (representative cases of the 34 constructed starts: one arm joint moved from INIT92)."""
        for gap, joint, delta in ((0.20, 6, 0.32), (0.25, 3, 0.06), (0.30, 12, 0.12)):
            arms = INIT92_ARMS.copy()
            arms[joint] += delta
            table = TableBox.from_gap(gap)
            scene = self.amp.Scene(table)
            d0 = scene.table_distances(scene.set_state(self.state(arms), nominal_takeover()))
            self.assertTrue(0.069 < d0.min() < 0.0715, f"gap {gap}: start {d0.min()}")
            res = self.amp.plan(self.request(self.state(arms), self.STANCE, table, "return"))
            self.assertTrue(res.ok, f"gap {gap} joint {joint}: {res.reason}")
            self.assertGreater(res.stats["retreat_rows"], 0)
            np.testing.assert_array_equal(res.arms[0], arms)  # starts at the real start
            np.testing.assert_array_equal(res.arms[-1], self.STANCE)
        # the gap-0.05 stance has a wrist under the table edge: straight up cannot clear it -> refused, not planned
        scene = self.amp.Scene(TableBox.from_gap(0.05))
        q0 = scene.set_state(self.state(self.STANCE), nominal_takeover())
        with self.assertRaisesRegex(Refused, "^retreat: "):
            self.amp.solve_path(scene, q0, INIT92_ARMS, Limits())

    def test_plan_refusal_is_result_not_exception(self):
        state = replace(self.state(self.STANCE), age_s=0.5)
        res = self.amp.plan(self.request(state, INIT92_ARMS, TableBox.from_gap(0.20), "startup"))
        self.assertFalse(res.ok)
        self.assertIn("stale", res.reason)
        self.assertEqual(res.arms.shape, (0, 14))
        self.assertEqual(res.hands.shape, (0, 14))
        self.assertEqual(res.tokens.shape, (0, 64))

    def test_plan_unexpected_error_is_result(self):
        from unittest import mock

        req = self.request(self.state(self.STANCE), INIT92_ARMS, TableBox.from_gap(0.20), "return")
        with mock.patch.object(self.amp, "solve_path", side_effect=RuntimeError("boom")):
            res = self.amp.plan(req)
        self.assertFalse(res.ok)
        self.assertTrue(res.reason.startswith("error: "), res.reason)
        self.assertEqual(res.arms.shape, (0, 14))


    # --- lift path for startup and descent (user 12-10) ---

    def lift_plan(self, kind, gap=0.20, takeover_hands=np.zeros(14)):
        """takeover_hands: a descent ends with them (user 12-14); open hands at the straight-leg stance clear the hips."""
        table = TableBox.from_gap(gap)
        arms, goal, hands = (self.STANCE, INIT_LIFT_ARMS, None) if kind == "startup" else (INIT_LIFT_ARMS, self.STANCE, FIST_HANDS)
        req = self.request(self.state(arms, hands), goal, table, kind)
        req = dataclasses.replace(req, takeover=dataclasses.replace(req.takeover, hands=takeover_hands))
        res = self.amp.plan(req)
        self.assertTrue(res.ok, res.reason)
        return res, self.amp.Scene(table), table

    def rows(self, scene, res, deg=0.0, shift=0.0):
        """Full qpos rows of a plan, the whole robot turned deg about the pelvis and moved shift forward."""
        q0 = scene.set_state(self.state(self.STANCE), nominal_takeover())
        out = []
        for a, h in zip(res.arms, res.hands):
            q = q0.copy()
            q[scene.arm_qadr], q[scene.hand_qadr] = a, h
            q[3:7] = self.amp._qmul(self.amp._qz(deg), q[3:7])
            q[0] += shift
            out.append(q)
        return out

    def test_fist_hands_in_range(self):
        scene = self.scene
        lo, hi = scene.hand_range.T
        self.assertTrue(((FIST_HANDS >= lo) & (FIST_HANDS <= hi)).all())
        q = scene.set_state(self.state(INIT_LIFT_ARMS), nominal_takeover())
        palm = scene.robot.palm["left"]

        def reach(hands):
            qq = q.copy()
            qq[scene.hand_qadr] = hands
            scene.robot.kin.qpos[:] = qq
            self.mujoco.mj_kinematics(scene.m, scene.robot.kin)
            k = scene.robot.kin
            hand_geoms = [g for g in scene.arm_geoms["left"] if "hand" in scene.geom_key(g)]
            return max(np.linalg.norm(k.geom_xpos[g] - k.xpos[palm].mean(0)) for g in hand_geoms)

        self.assertLess(reach(FIST_HANDS), reach(np.zeros(14)))

    def test_lift_startup_turn_robust(self):
        """The whole robot turned +-8 deg and 3 cm forward (SONIC turns in place): the path keeps >= 6 cm from the
        table on every row (spike 8.9 cm; the posture-search path went 1.9 cm into the table)."""
        res, scene, _ = self.lift_plan("startup")
        self.assertLessEqual(res.stats["plan_s"], Limits().wall_s)
        for deg in (8.0, -8.0):
            d = [scene.table_distances(q).min() for q in self.rows(scene, res, deg, 0.03)]
            self.assertGreaterEqual(min(d), 0.06, f"turned {deg} deg")

    def test_lift_hands_change_alone(self):
        for kind, first, last in (("startup", np.zeros(14), FIST_HANDS), ("descent", FIST_HANDS, np.zeros(14))):
            res, _, _ = self.lift_plan(kind)
            arm_moves = np.abs(np.diff(res.arms, axis=0)).max(1) > 0
            hand_moves = np.abs(np.diff(res.hands, axis=0)).max(1) > 0
            self.assertFalse((arm_moves & hand_moves).any(), kind)
            np.testing.assert_array_equal(res.hands[0], first)
            np.testing.assert_array_equal(res.hands[-1], last)
            k = np.flatnonzero(hand_moves)
            self.assertTrue((k[-1] - k[0] + 1) / 30 >= Limits().hand_path_s - 1e-9, kind)
            self.assertTrue(arm_moves[: k[0]].any() and arm_moves[k[-1] + 1 :].any(), kind)  # arms move on both sides
            np.testing.assert_array_equal(res.hands[: k[0] + 1], np.broadcast_to(first, (k[0] + 1, 14)))
            np.testing.assert_array_equal(res.hands[k[-1] + 1 :], np.broadcast_to(last, (len(res.hands) - k[-1] - 1, 14)))
            self.assertIn("switch_row", res.stats["lift"])

    def test_lift_stats_marks_and_switch_row(self):
        for kind in ("startup", "descent"):
            res, _, _ = self.lift_plan(kind)
            lift = res.stats["lift"]
            self.assertEqual([m[0] for m in lift["marks"]][:1], ["out"])
            self.assertEqual(lift["marks"][-1][0], "posture")
            self.assertTrue(all(len(m) == 3 for m in lift["marks"]))  # name, row, residual
            k = lift["switch_row"]  # the first row of the hands-only segment in the played rows
            self.assertTrue((res.hands[: k + 1] == res.hands[0]).all() and (res.hands[k:] != res.hands[0]).any())
            self.assertTrue((res.arms[k : k + 31] == res.arms[k]).all())  # arms held while the hands move

    def test_descent_from_inside_the_margin_retreats_then_lifts(self):
        """A trial-end start 5 cm from the table (margin 8 cm): straight up first (R23), then the lift path; the joined
        path passes verify as one path."""
        state = self.state(INIT_LIFT_ARMS, FIST_HANDS)
        table = TableBox(near_x=0.28, top_z=0.83)  # gap 0.20, top 3 cm higher: the start is ~5 cm from it
        d0 = self.amp.Scene(table).table_distances(self.amp.Scene(table).set_state(state, nominal_takeover())).min()
        self.assertTrue(0.04 < d0 < 0.06, d0)
        res = self.amp.plan(self.request(state, self.STANCE, table, "descent"))
        self.assertTrue(res.ok, res.reason)
        np.testing.assert_array_equal(res.arms[0], INIT_LIFT_ARMS)
        np.testing.assert_array_equal(res.arms[-1], self.STANCE)
        np.testing.assert_array_equal(res.hands[-1], np.zeros(14))
        arm_moves = np.abs(np.diff(res.arms, axis=0)).max(1) > 0
        hand_moves = np.abs(np.diff(res.hands, axis=0)).max(1) > 0
        self.assertFalse((arm_moves & hand_moves).any())
        scene = self.amp.Scene(table)
        q0 = scene.set_state(state, nominal_takeover())
        d = []
        for a, h in zip(res.arms, res.hands):
            q = q0.copy()
            q[scene.arm_qadr], q[scene.hand_qadr] = a, h
            d.append(scene.table_distances(q).min())
        self.assertGreater(max(d[:60]), d[0])  # it rose first
        self.assertGreaterEqual(min(d) , 0.005)

    def test_lift_no_shortcut(self):
        with mock.patch.object(self.amp, "_shortcut", side_effect=AssertionError("shortcut")):
            self.lift_plan("startup")
            self.lift_plan("descent")

    def test_descent_needs_fist(self):
        table = TableBox.from_gap(0.20)
        req = self.request(self.state(INIT_LIFT_ARMS), self.STANCE, table, "descent")  # open hands held
        with self.assertRaisesRegex(Refused, "^descent: hands not closed"):
            self.amp.validate(req, self.amp.Scene(table))
        res = self.amp.plan(req)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "descent: hands not closed")

    def test_feet_limits_4cm(self):
        for shift, ok in ((0.035, True), (0.045, False)):
            req, table = self.feet_request(self.right_foot_legs(np.array([shift, 0, 0]), 0.0))
            if ok:
                self.amp.validate(req, self.amp.Scene(table))
            else:
                with self.assertRaisesRegex(Refused, "feet moved since take-over"):
                    self.amp.validate(req, self.amp.Scene(table))
        self.assertEqual((Limits().feet_tol_m, Limits().wall_s), (0.04, 6.0))

    # --- per-path self floors (user 12-11) ---

    def deploy_request(self, kind, goal, body=DEPLOY_BODY, gap=0.20):
        state = make_state(body, hands_cmd=DEPLOY_HANDS, quat=DEPLOY_QUAT)
        takeover = Takeover(np.asarray(body[:12], float), yaw_deg(DEPLOY_QUAT))
        return PlanRequest(1, kind, state, np.asarray(goal, float), TableBox.from_gap(gap), takeover, Limits())

    def test_path_floors_accept_the_deploy_stance(self):
        """A pair under its R14 floor at the path start or goal gets min(start, goal) - 1 mm on that path. From the
        deploy stance (thumb_1 ~ hip roll at ~0.3 cm) a hand path (both thumb_1 joints +0.3 rad) and a return path
        (closed hands held; gap 0.30: at 0.20 the closed hands at the init pose are 7.97 cm from the table) plan, and no
        row brings the pair under 0.2 cm."""
        thumbs = DEPLOY_HANDS.copy()
        thumbs[[1, 8]] += 0.3
        req = self.deploy_request("hands", thumbs)
        scene = self.amp.Scene(req.table)
        q0 = scene.set_state(req.state, req.takeover)
        i = scene.pair_names.index(THUMB_HIP)
        d0 = scene.pair_distances(q0)[i]
        self.assertTrue(0.002 < d0 < 0.004, d0)
        self.assertEqual(scene.pair_floors(Limits())[i], 0.01)
        for r in (req, self.deploy_request("return", INIT_LIFT_ARMS, gap=0.30)):
            res = self.amp.plan(r)
            self.assertTrue(res.ok, f"{r.kind}: {res.reason}")
            for a, h in zip(res.arms, res.hands, strict=True):
                q = q0.copy()
                q[scene.arm_qadr], q[scene.hand_qadr] = a, h
                self.assertGreaterEqual(scene.pair_distances(q)[i], 0.002, r.kind)

    def test_path_floor_stays_r14_for_a_pair_clear_at_both_ends(self):
        """A pair at ~3 cm at the start and the goal keeps its 1 cm floor: a path that dips it to ~0.5 cm is refused."""
        scene = self.amp.Scene(TableBox.from_gap(0.50))
        i = scene.pair_names.index(("left_shoulder_yaw_link/0", "torso_link/0"))

        def arms_at(d):  # left shoulder roll toward the torso until the pair is at d (bisection)
            lo, hi = 0.0, 0.4
            for _ in range(40):
                arms = self.STANCE.copy()
                arms[1] -= (lo + hi) / 2
                got = scene.pair_distances(scene.set_state(self.state(arms), nominal_takeover()))[i]
                lo, hi = ((lo + hi) / 2, hi) if got > d else (lo, (lo + hi) / 2)
            return arms

        end, dip = arms_at(0.03), arms_at(0.005)
        q0 = scene.set_state(self.state(end), nominal_takeover())
        self.assertAlmostEqual(scene.pair_distances(q0)[i], 0.03, delta=1e-4)
        self.assertEqual(self.amp.path_floors(scene, Limits(), q0, q0)[i], 0.01)
        path = retime(np.array([end, dip, end]), 1.0, 4.0, 1.0)
        with self.assertRaisesRegex(
            Refused, r"^verify: self-collision .*left_shoulder_yaw_link/0 to torso_link/0 at 0\.\d+ cm \(floor 1\.00 cm\)"
        ):
            self.amp.verify(scene, q0, path, np.zeros((len(path), 14)), Limits())

    def _deploy_pitched(self, scene, i, target):
        """A hand path that keeps the deploy hands (goal = start), the waist pitched until pair i is at target (m)."""
        lo, hi = DEPLOY_BODY[14] - 0.15, DEPLOY_BODY[14] + 0.15
        for _ in range(40):
            body = DEPLOY_BODY.copy()
            body[14] = (lo + hi) / 2
            req = self.deploy_request("hands", DEPLOY_HANDS, body)
            got = scene.pair_distances(scene.set_state(req.state, req.takeover))[i]
            lo, hi = ((lo + hi) / 2, hi) if got > target else (lo, (lo + hi) / 2)
        return req

    def test_hand_hip_contact_at_start_allowed(self):
        """User 12-11/12-14: NVIDIA's stance rests the hands on the hips. A hand~hip pair at 0.05 cm or 0.7 cm at the start
        may touch, 1 mm in (floor -1 mm); a pair of another kind under 1 mm keeps the 1 mm floor."""
        scene = self.amp.Scene(TableBox.from_gap(0.20))
        i = scene.pair_names.index(THUMB_HIP)
        req = self._deploy_pitched(scene, i, 0.0005)
        self.amp.validate(req, scene)
        q0, qg = self.amp.request_ends(req, scene)
        f = self.amp.path_floors(scene, req.limits, q0, qg)
        self.assertAlmostEqual(f[i], -0.001, places=6)
        other = ~scene.hand_hip & (scene.pair_distances(q0) < 0.001)
        self.assertTrue((f[other] == 0.001).all())
        req = self._deploy_pitched(scene, i, 0.007)
        q0, qg = self.amp.request_ends(req, scene)
        self.assertAlmostEqual(scene.pair_distances(q0)[i], 0.007, places=4)
        self.assertAlmostEqual(self.amp.path_floors(scene, req.limits, q0, qg)[i], -0.001, places=6)
        req = self._deploy_pitched(scene, i, 0.012)  # beyond HIP_NEAR: start - 1 mm as before
        q0, qg = self.amp.request_ends(req, scene)
        self.assertGreater(scene.pair_distances(q0)[i], 0.011)
        self.assertGreater(self.amp.path_floors(scene, req.limits, q0, qg)[i], 0.005)

    def test_start_hand_hip_deeper_than_5mm_refused(self):
        """A hand~hip pair at -0.6 cm at the start: its floor stops at -0.5 cm (HIP_CONTACT_MIN), so the start is refused."""
        scene = self.amp.Scene(TableBox.from_gap(0.20))
        i = scene.pair_names.index(THUMB_HIP)
        req = self._deploy_pitched(scene, i, -0.006)
        with self.assertRaisesRegex(
            Refused, r"^start self-collision: right_hand_thumb_1_link/0 to right_hip_roll_link/0 at -0\.60 cm \(floor -0\.50 cm\)"
        ):
            self.amp.validate(req, scene)

    def test_descent_goal_may_touch_the_hips_like_the_start(self):
        """User 12-14: a descent back to NVIDIA's stance ends with the take-over hands resting on the hips: a hand~hip
        pair within 1 cm at the goal gets min(d_goal, 0) - 1 mm with goal_contact; without it the goal is refused."""
        scene = self.amp.Scene(TableBox.from_gap(0.20))
        i = scene.pair_names.index(THUMB_HIP)
        req = self._deploy_pitched(scene, i, 0.0005)
        q_touch = self.amp.request_ends(req, scene)[0]
        q_high = q_touch.copy()
        q_high[scene.arm_qadr] = INIT_LIFT_ARMS
        self.assertGreater(self.amp.path_floors(scene, req.limits, q_high, q_touch)[i], 0.0)
        self.assertAlmostEqual(self.amp.path_floors(scene, req.limits, q_high, q_touch, goal_contact=True)[i], -0.001, places=6)


@unittest.skipUnless(HAS_SCENE, "GEAR_ROOT has no scene_43dof.xml")
class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pytest.importorskip("mink")
        import arm_motion_planner as amp
        from sonic_roundtrip_audit import DEFAULT
        from sonic_table_startup import STANCE_ARMS

        cls.amp = amp
        body = DEFAULT.copy()
        body[15:29] = STANCE_ARMS
        cls.stance = make_state(body)
        cls.scenes = {gap: amp.Scene(TableBox.from_gap(gap)) for gap in (0.05, 0.20)}
        cls.q0 = {gap: s.set_state(cls.stance, nominal_takeover()) for gap, s in cls.scenes.items()}
        cls.path = amp.solve_path(cls.scenes[0.20], cls.q0[0.20], INIT92_ARMS, Limits())

    def assert_clear(self, gap, path, limits=Limits()):
        """R15 per-geom table rule and R14 per-pair self-collision floors at every sample, with no tolerance."""
        scene = self.scenes[gap]
        d = np.array([scene.table_distances(q) for q in path])
        self.assertIsNone(table_rule_violation(d, limits.margin, limits.start_min, names=scene.table_names))
        for k, q in enumerate(path):
            self.assertIsNone(scene.self_collision(q, limits), f"sample {k}")
        return d

    def test_stance_to_raised_goal_clears_table(self):
        path = self.path
        self.assertGreater(len(path), 1)
        self.assertEqual(path.shape[1], self.scenes[0.20].m.nq)
        np.testing.assert_array_equal(path[0], self.q0[0.20])
        self.assertGreaterEqual(
            self.assert_clear(0.20, path).min(), Limits().margin
        )  # R12: SOLVER_PAD keeps it >= margin
        arm_qadr = self.scenes[0.20].arm_qadr
        self.assertLess(np.abs(path[-1, arm_qadr] - INIT92_ARMS).max(), 0.02)

    def test_non_arm_dofs_exactly_frozen(self):
        keep = np.ones(self.scenes[0.20].m.nq, bool)
        keep[self.scenes[0.20].arm_qadr] = False
        np.testing.assert_allclose(
            self.path[:, keep],
            np.broadcast_to(self.q0[0.20][keep], self.path[:, keep].shape),
            rtol=0,
            atol=1e-9,
        )

    def test_freeze_task_holds_non_arm_dofs(self):
        import mink

        scene, q0 = self.scenes[0.20], self.q0[0.20]
        m, mink_limits, freeze = self.amp._ik_problem(scene, q0, Limits())
        posture = mink.PostureTask(m, cost=1.0)
        target = q0.copy()
        target[7:] += 0.1  # every hinge joint, legs and waist included
        posture.set_target(target)
        v = mink.solve_ik(
            mink.Configuration(m, q0.copy()),
            [posture],
            self.amp.IK_DT,
            "daqp",
            limits=mink_limits,
            constraints=freeze,
        )
        non_arm = np.setdiff1d(np.arange(m.nv), scene.robot.vadr[15:29])
        np.testing.assert_allclose(v[non_arm], 0, atol=1e-9)
        self.assertGreater(np.abs(v[scene.robot.vadr[15:29]]).max(), 0.01)

    def test_solver_failure_refused(self):
        from unittest import mock

        import mink

        with (
            mock.patch.object(mink, "solve_ik", side_effect=mink.NoSolutionFound("daqp")),
            self.assertRaises(Refused) as ctx,
        ):
            self.amp.solve_path(self.scenes[0.20], self.q0[0.20], INIT92_ARMS, Limits())
        self.assertEqual(ctx.exception.reason, "solver")

    def test_nan_goal_refused(self):
        goal = INIT92_ARMS.copy()
        goal[3] = np.nan
        with self.assertRaises(Refused):  # never a success: NaN errors must not end the search as "reached"
            self.amp.solve_path(self.scenes[0.20], self.q0[0.20], goal, Limits())

    def test_steps_respect_speed_cap(self):
        arm = self.path[:, self.scenes[0.20].arm_qadr]
        self.assertLessEqual(np.abs(np.diff(arm, axis=0)).max(), Limits().v_max / 200 + 1e-6)  # QP tolerance

    def test_stall_without_vias_refuses(self):
        try:
            # the stance clears the margin at 0.20: no retreat (R23), only the solve
            path = self.amp.solve_path(self.scenes[0.20], self.q0[0.20], INIT92_ARMS, Limits(), vias=False)
        except Refused as e:
            self.assertEqual(e.reason, "stalled")
        else:
            self.assert_clear(0.20, path)

    def test_timeout(self):
        with self.assertRaisesRegex(Refused, "timeout"):
            self.amp.solve_path(self.scenes[0.20], self.q0[0.20], INIT92_ARMS, Limits(wall_s=1e-4))


if __name__ == "__main__":
    unittest.main()


def test_encoder_inputs_hold_the_take_over_lower_body():
    """User 12-11: planned tokens hold the take-over legs (nominal legs turned the planted robot in place) and an upright
    waist; the hold token takes the given (measured) waist; the arms and hands are unchanged."""
    import arm_motion_planner as amp
    from sonic_targets import ISAAC_FROM_MOTOR, NOMINAL_BODY, build_encoder_inputs

    body = NOMINAL_BODY.copy()
    body[:12] += np.linspace(-0.3, 0.3, 12)
    body[12:15] = [-0.01, 0.0, 0.15]
    state = amp.RobotState(body, np.zeros(14), np.zeros(14), np.array([1.0, 0, 0, 0]), 0.0)
    req = amp.PlanRequest(1, "return", state, np.zeros(14), None, amp.Takeover(body[:12].copy(), 0.0), amp.Limits())
    np.testing.assert_allclose(amp.stance_lower(req), np.r_[body[:12], NOMINAL_BODY[12:15]])
    lower = amp.stance_lower(req, body[12:15])
    np.testing.assert_allclose(lower, body[:15])
    actions = np.tile(np.r_[body[15:29], np.zeros(14)], (5, 1))
    lim = np.c_[np.full(28, -10.0), np.full(28, 10.0)]
    nom, _, _ = build_encoder_inputs(actions, lim, arm_speed_limit=None, hand_speed_limit=None)
    held, _, _ = build_encoder_inputs(actions, lim, arm_speed_limit=None, hand_speed_limit=None, lower=lower)
    first = lambda x: x[0, 4:33]  # noqa: E731 - frame 0 joint positions, Isaac order
    np.testing.assert_allclose(first(held), body[ISAAC_FROM_MOTOR], atol=1e-6)
    np.testing.assert_allclose(first(nom), np.r_[NOMINAL_BODY[:15], body[15:29]][ISAAC_FROM_MOTOR], atol=1e-6)


def test_hold_token_for_uses_the_request_token_or_encodes_the_measured_waist():
    """User 12-11: a startup with no hold_token encodes the last row with the take-over legs and the measured waist; a
    return reuses the request's token (the startup's); a bad one is refused."""
    import arm_motion_planner as amp

    from sonic_targets import NOMINAL_BODY

    body = NOMINAL_BODY.copy()
    body[12:15] = [-0.01, 0.0, 0.15]
    state = amp.RobotState(body, np.zeros(14), np.zeros(14), np.array([1.0, 0, 0, 0]), 0.0)
    take = amp.Takeover(body[:12].copy(), 0.0)
    arms, hands = np.tile(body[15:29], (3, 1)), np.zeros((3, 14))
    calls = []

    def fake_encode(a, h, enc, lower):
        calls.append(lower)
        return np.full((len(a), 64), 7.0, np.float32), {}

    req = amp.PlanRequest(1, "startup", state, np.zeros(14), None, take, amp.Limits())
    orig = amp.encode_path
    amp.encode_path = fake_encode
    try:
        assert np.all(amp.hold_token_for(req, arms, hands, None) == 7.0)
        np.testing.assert_allclose(calls[0], body[:15])
        given = np.arange(64, dtype=np.float32)
        req.hold_token = given
        assert np.array_equal(amp.hold_token_for(req, arms, hands, None), given) and len(calls) == 1
        req.hold_token = np.full(64, np.nan)
        with pytest.raises(amp.Refused, match="hold_token"):
            amp.hold_token_for(req, arms, hands, None)
    finally:
        amp.encode_path = orig
