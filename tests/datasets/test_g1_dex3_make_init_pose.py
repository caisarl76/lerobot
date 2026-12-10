import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).parents[2] / "examples" / "g1_dex3_training"
sys.path.insert(0, str(EXAMPLES))
from arm_motion_planner import Limits, Refused, RobotState, TableBox, Takeover  # noqa: E402
from make_init_pose import load_init_pose, save_init_pose  # noqa: E402

HAS_SCENE = Path(
    f"{os.environ.get('GEAR_ROOT', '/nonexistent')}/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
).exists()
READY = EXAMPLES / "ready_pose_261020_ep76.npz"


class LoadTests(unittest.TestCase):
    def test_load_init_pose_roundtrip(self):
        import tempfile

        arms, hands = np.linspace(-0.5, 0.5, 14), np.linspace(0.0, 0.3, 14)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "init.npz"
            save_init_pose(path, arms, hands, {"source": "test"})
            got_arms, got_hands = load_init_pose(path)
            np.testing.assert_array_equal(got_arms, arms)
            np.testing.assert_array_equal(got_hands, hands)
            self.assertEqual(got_arms.shape, (14,))
            # numpy only: loads with mujoco and mink unavailable
            code = (
                "import sys; sys.modules['mujoco'] = None; sys.modules['mink'] = None\n"
                f"sys.path.insert(0, {str(EXAMPLES)!r})\n"
                f"from make_init_pose import load_init_pose; print(load_init_pose({str(path)!r})[1][-1])\n"
            )
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertAlmostEqual(float(out.stdout), 0.3)

    def test_load_refuses_bad_shape(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "init.npz"
            np.savez(path, arms=np.zeros(13), hands=np.zeros(14), meta="{}")
            with self.assertRaises(ValueError):
                load_init_pose(path)


@unittest.skipUnless(HAS_SCENE, "needs $GEAR_ROOT with scene_43dof.xml")
class InitPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pytest.importorskip("mink")
        import arm_motion_planner as amp
        import make_init_pose as mip
        from sonic_roundtrip_audit import DEFAULT

        cls.amp, cls.mip, cls.DEFAULT = amp, mip, DEFAULT

    def scene_q(self, table, arms, hands):
        body = self.DEFAULT.copy()
        body[15:29] = arms
        scene = self.amp.Scene(table)
        state = RobotState(body, hands, hands, np.array([1.0, 0, 0, 0]), 0.0)
        return scene, scene.set_state(state, Takeover(self.DEFAULT[:12].copy(), 0.0))

    def test_init_pose_reaches_targets(self):
        table = TableBox.from_gap(0.20)
        # 15 cm above the top: clears the 8 cm margin with open hands and with the fist (0.92 m clears it with open
        # hands only, see test_init_pose_must_clear_with_the_fist; 0.88 m is refused, next test)
        left, right = np.array([0.30, 0.20, 0.95]), np.array([0.30, -0.20, 0.95])
        hands = np.zeros(14)
        arms, err = self.mip.solve_init_pose(table, left, right, hands, Limits())
        self.assertLessEqual(err, 0.01)
        scene, q = self.scene_q(table, arms, hands)
        self.assertGreaterEqual(scene.clearances(q)[0], Limits().margin)
        self.assertIsNone(scene.self_collision(q, Limits()))
        fist = self.mip.check_pose(scene, arms, hands, Limits())["table_min_fist_m"]
        self.assertGreaterEqual(fist, Limits().margin)
        scene.robot.kin.qpos[:] = q
        scene._mj.mj_kinematics(scene.m, scene.robot.kin)
        palms = scene.robot.palms(scene.robot.kin)
        self.assertLessEqual(np.linalg.norm(palms - [left, right], axis=1).max(), 0.01)

    def test_init_pose_must_clear_with_the_fist(self):
        """User 12-10: open hands at 0.92 m clear the margin (8.2 cm) but the fist does not (5.7 cm): refused."""
        table = TableBox.from_gap(0.20)
        with self.assertRaisesRegex(Refused, "with the fist hands: goal clearance"):
            self.mip.solve_init_pose(table, [0.30, 0.20, 0.92], [0.30, -0.20, 0.92], np.zeros(14), Limits())

    def test_init_pose_refuses_target_in_table(self):
        table = TableBox.from_gap(0.20)
        with self.assertRaisesRegex(Refused, "not reached"):  # 8 cm above the top: inside the 8 cm margin
            self.mip.solve_init_pose(table, [0.30, 0.20, 0.88], [0.30, -0.20, 0.88], np.zeros(14), Limits())
        with self.assertRaisesRegex(Refused, "not reached"):  # 2 cm under the top
            self.mip.solve_init_pose(table, [0.35, 0.20, 0.78], [0.35, -0.20, 0.78], np.zeros(14), Limits())

    def test_from_ready_clips_hands(self):
        table = TableBox.from_gap(0.15)
        arms, hands, info = self.mip.pose_from_ready(READY)
        state = np.load(READY)["state"].astype(float)
        np.testing.assert_array_equal(arms, state[:14])
        lo, hi = self.amp.Scene(table).hand_range.T
        np.testing.assert_array_equal(hands, np.clip(state[14:28], lo, hi))
        self.assertAlmostEqual(info["hands_clipped_rad"], float(np.abs(hands - state[14:28]).max()))


@unittest.skipUnless(HAS_SCENE, "needs $GEAR_ROOT with scene_43dof.xml")
class StartupConcatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pytest.importorskip("mink")
        import sonic_table_startup

        cls.sts = sonic_table_startup

    def test_hands_rows_hold_the_last_token(self):
        from arm_motion_planner import PlanResult

        arm = PlanResult(
            1, True, "ok", np.zeros((4, 14)), np.zeros((4, 14)), np.arange(4 * 64.0).reshape(4, 64), 30, {}
        )
        hand = PlanResult(2, True, "ok", np.zeros((3, 14)), np.ones((3, 14)), np.zeros((0, 64)), 30, {})
        arms, hands, tokens, segs = self.sts.concat([("startup", arm), ("hands", hand)], held=None)
        self.assertEqual(tokens.shape, (7, 64))
        np.testing.assert_array_equal(tokens[4:], np.repeat(arm.tokens[-1:], 3, 0))
        np.testing.assert_array_equal(hands[4:], np.ones((3, 14)))
        self.assertEqual([s["rows"] for s in segs], [[0, 4], [4, 7]])
        self.assertEqual([s["hands_only"] for s in segs], [False, True])
        # a hands segment first holds the given token (the streamer's rest token)
        _, _, tokens, _ = self.sts.concat([("hands", hand), ("descent", arm)], held=np.full(64, 7.0))
        np.testing.assert_array_equal(tokens[:3], np.full((3, 64), 7.0))
        with self.assertRaises(ValueError):
            self.sts.concat([("hands", hand)], held=None)


if __name__ == "__main__":
    unittest.main()
