import math
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[2] / "examples" / "g1_dex3_training"
sys.path.insert(0, str(EXAMPLES))
from arm_motion_planner import (  # noqa: E402
    Limits,
    PlanRequest,
    Refused,
    RobotState,
    TableBox,
    Takeover,
    state_problems,
    tilt_deg,
    yaw_deg,
)

# sonic_table_startup.initial_pose arms (median first action of the 3152 Unitree joint28 episodes), recorded 2026-12-03
# by running initial_pose() on a copy of the H100 host's datasets/joint28/data.
UNITREE_INIT_ARMS = np.array(
    [-0.144539, 0.119247, 0.131669, 0.151163, -0.090913, -0.168943, -0.088861]
    + [-0.198478, -0.106022, -0.07918, 0.203915, 0.063689, -0.102715, 0.088909]
)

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

    return Takeover(legs=NOMINAL_BODY[:12].copy(), yaw=yaw)


class StateProblemTests(unittest.TestCase):
    def problems(self, state, takeover=None):
        return state_problems(state, Limits(), takeover or nominal_takeover())

    def test_nominal_state_is_clean(self):
        self.assertEqual(self.problems(make_state()), [])

    def test_refuses_stale_state(self):
        self.assertIn("stale", " ".join(self.problems(make_state(age_s=0.3))))

    def test_refuses_tilt(self):
        self.assertAlmostEqual(tilt_deg(quat_pitch(4)), 4.0, places=6)
        self.assertIn("tilt", " ".join(self.problems(make_state(quat=quat_pitch(4)))))

    def test_refuses_waist_and_leg_out_of_range(self):
        from sonic_targets import NOMINAL_BODY

        body = NOMINAL_BODY.copy()
        body[12] += 0.2
        self.assertIn("waist", " ".join(self.problems(make_state(body))))
        body = NOMINAL_BODY.copy()
        body[3] += 0.2
        self.assertIn("leg", " ".join(self.problems(make_state(body))))

    def test_refuses_moved_since_takeover(self):
        from sonic_targets import NOMINAL_BODY

        body = NOMINAL_BODY.copy()
        body[3] += 0.12  # inside the 0.15 nominal tolerance, outside the 0.1 take-over one
        text = " ".join(self.problems(make_state(body)))
        self.assertIn("moved since take-over", text)
        self.assertNotIn("leg", text.replace("take-over", ""))
        self.assertEqual(yaw_deg(quat_yaw(6)), pytest.approx(6.0))
        self.assertIn("moved since take-over", " ".join(self.problems(make_state(quat=quat_yaw(6)))))
        self.assertEqual(self.problems(make_state(quat=quat_yaw(4))), [])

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

    def test_refuses_nonfinite_limits(self):
        self.assertEqual(state_problems(make_state(), Limits(margin=np.nan), nominal_takeover()), ["finite"])
        self.assertEqual(state_problems(make_state(), Limits(wall_s=np.inf), nominal_takeover()), ["finite"])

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

    def request(self, state, goal, table, kind="descent"):
        return PlanRequest(1, kind, state, np.asarray(goal, float), table, nominal_takeover(), Limits())

    def validate(self, state, goal, table, kind="descent"):
        self.amp.validate(self.request(state, goal, table, kind), self.amp.Scene(table))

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
            mock.patch.object(scene, "clearances", return_value=(np.nan, np.nan, np.nan)),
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
            self.validate(state, np.zeros(14), table, "descent")  # an arm kind still needs the full margin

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
        state = self.state(self.STANCE)  # stance sits at about -1 cm body clearance in the hull model
        self.validate(state, self.STANCE, table)
        goal = self.STANCE.copy()
        goal[1] = -0.2  # left shoulder roll into the torso: about -3.7 cm
        with self.assertRaisesRegex(Refused, "goal body clearance"):
            self.validate(state, goal, table)
        with self.assertRaisesRegex(Refused, "start body clearance"):
            self.validate(self.state(goal), self.STANCE, table)

    def test_refuses_unknown_kind(self):
        table = TableBox.from_gap(0.15)
        with self.assertRaisesRegex(Refused, "kind"):
            self.validate(self.state(self.STANCE), self.STANCE, table, kind="dance")

    def test_body_floor(self):
        table = TableBox.from_gap(0.15)
        scene = self.amp.Scene(table)
        q = scene.set_state(self.state(self.STANCE), nominal_takeover())
        stance_body = scene.clearances(q)[1]
        self.assertLess(stance_body, 0.0)
        self.assertAlmostEqual(self.amp.body_floor(scene, q, q, Limits()), stance_body - 0.001)
        q2 = scene.set_state(self.state(self.ready_arms, self.ready_hands), nominal_takeover())
        want = min(0.01, stance_body, scene.clearances(q2)[1]) - 0.001
        self.assertAlmostEqual(self.amp.body_floor(scene, q, q2, Limits()), want)
        self.assertAlmostEqual(self.amp.body_floor(scene, q, q2, Limits(body_min=-0.5)), -0.501)

    def test_start_clearance_three_cases(self):
        start = self.state(self.ready_arms, self.ready_hands)
        with self.assertRaisesRegex(Refused, "start clearance"):
            self.validate(start, self.STANCE, self.table_at_clearance(start, 0.003))
        for c in (0.015, 0.04):
            self.validate(start, self.DEFAULT[15:29], self.table_at_clearance(start, c))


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
        cls.scenes = {gap: amp.Scene(TableBox.from_gap(gap)) for gap in (0.05, 0.10)}
        cls.q0 = {gap: s.set_state(cls.stance, nominal_takeover()) for gap, s in cls.scenes.items()}
        cls.goal_q = {}
        for gap, q in cls.q0.items():
            cls.goal_q[gap] = q.copy()
            cls.goal_q[gap][cls.scenes[gap].arm_qadr] = UNITREE_INIT_ARMS
        cls.path = amp.solve_path(cls.scenes[0.10], cls.q0[0.10], UNITREE_INIT_ARMS, Limits())

    def assert_clear(self, gap, path, limits=Limits(), table_tol=1e-3):
        scene = self.scenes[gap]
        floor = self.amp.body_floor(scene, self.q0[gap], self.goal_q[gap], limits)
        table_min = min(
            limits.margin, scene.clearances(self.q0[gap])[0]
        )  # a start inside the margin may not close in
        for k, q in enumerate(path):
            table, body, arms = scene.clearances(q)
            self.assertGreaterEqual(table, table_min - table_tol, f"table, sample {k}")
            # R5: the stance sits at about -1 cm body clearance in the hull model, so the floor is body_floor, not 1 cm
            self.assertGreaterEqual(body, floor - 1e-3, f"body, sample {k}")
            self.assertGreaterEqual(arms, limits.body_min - 1e-3, f"arm to arm, sample {k}")

    def test_stance_to_raised_goal_clears_table(self):
        path = self.path
        self.assertGreater(len(path), 1)
        self.assertEqual(path.shape[1], self.scenes[0.10].m.nq)
        np.testing.assert_array_equal(path[0], self.q0[0.10])
        self.assert_clear(0.10, path, table_tol=0.0)  # R12: SOLVER_PAD keeps the table at >= margin exactly
        arm_qadr = self.scenes[0.10].arm_qadr
        self.assertLess(np.abs(path[-1, arm_qadr] - UNITREE_INIT_ARMS).max(), 0.02)

    def test_non_arm_dofs_exactly_frozen(self):
        keep = np.ones(self.scenes[0.10].m.nq, bool)
        keep[self.scenes[0.10].arm_qadr] = False
        np.testing.assert_allclose(
            self.path[:, keep],
            np.broadcast_to(self.q0[0.10][keep], self.path[:, keep].shape),
            rtol=0,
            atol=1e-9,
        )

    def test_steps_respect_speed_cap(self):
        arm = self.path[:, self.scenes[0.10].arm_qadr]
        self.assertLessEqual(np.abs(np.diff(arm, axis=0)).max(), Limits().v_max / 200 + 1e-6)  # QP tolerance

    def test_stall_without_vias_refuses(self):
        try:
            path = self.amp.solve_path(
                self.scenes[0.05], self.q0[0.05], UNITREE_INIT_ARMS, Limits(), vias=False
            )
        except Refused as e:
            self.assertEqual(e.reason, "stalled")
        else:
            self.assert_clear(0.05, path)

    def test_timeout(self):
        with self.assertRaisesRegex(Refused, "timeout"):
            self.amp.solve_path(self.scenes[0.10], self.q0[0.10], UNITREE_INIT_ARMS, Limits(wall_s=1e-4))


if __name__ == "__main__":
    unittest.main()
