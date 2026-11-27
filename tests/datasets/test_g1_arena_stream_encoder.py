import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training" / "arena_sonic"))
from sonic_targets import ACTION_NAMES, ISAAC_FROM_MOTOR, NOMINAL_BODY, build_encoder_inputs
from stream_encoder import (
    AUTODATA_HAND_ORDER,
    LOOKAHEAD,
    StreamEncoderInputs,
    anchor_heading_6d,
    autodata_to_dataset_hands,
    dataset_to_autodata_hands,
)

HANDS = list(ACTION_NAMES[14:])  # dataset order, as sim_scene.HANDS
ID4 = np.array([1.0, 0, 0, 0])
REF10 = np.tile(ID4, (10, 1))


def quat(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """wxyz of Rz(yaw) * Ry(pitch) * Rx(roll)."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg]) / 2
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    return np.array([cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                     cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr])  # fmt: skip


def rz_6d(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.tile([c, -s, s, c, 0, 0], 10)


def body_from_actions(actions):
    body = np.tile(NOMINAL_BODY, (len(actions), 1))
    body[:, 15:] = actions[:, :14]
    return body


def sweep_actions(n=150):
    t = np.arange(n) / 50
    actions = np.zeros((n, 28))
    actions[:, :14] = 0.5 * np.sin(np.pi * t / 3)[:, None] * np.linspace(0.3, 1.0, 14)
    actions[:, 14:] = np.linspace(0, 1, n)[:, None] * np.linspace(0.2, 0.9, 14)
    return actions


class AnchorTests(unittest.TestCase):
    def test_anchor_identity_when_heading_unchanged(self):
        q = quat(30, 5)
        np.testing.assert_allclose(
            anchor_heading_6d(q, q, REF10, ID4), np.tile([1, 0, 0, 1, 0, 0], 10), atol=1e-9
        )

    def test_anchor_after_robot_turned(self):
        np.testing.assert_allclose(anchor_heading_6d(quat(10), quat(0), REF10, ID4), rz_6d(-10), atol=1e-9)

    def test_anchor_ignores_pitch_roll(self):
        a = anchor_heading_6d(quat(20, 8, 4), quat(20), REF10, ID4)
        np.testing.assert_allclose(a, np.tile([1, 0, 0, 1, 0, 0], 10), atol=1e-9)

    def test_anchor_yaw_wrap(self):
        np.testing.assert_allclose(anchor_heading_6d(quat(-179), quat(179), REF10, ID4), rz_6d(-2), atol=1e-9)


class StreamTests(unittest.TestCase):
    def drain(self, s, q=ID4):
        out = []
        while s.pending():
            out.append(s.pop(q))
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def test_matches_offline_inputs(self):
        actions = sweep_actions()
        body = body_from_actions(actions)
        s = StreamEncoderInputs()
        s.reset(body[0], ID4)
        for b, a in zip(body, actions, strict=True):
            s.push(b, a[14:])
        s.finish()
        inputs, hands = self.drain(s)
        self.assertEqual(len(inputs), LOOKAHEAD + len(actions))
        limits = np.tile([-10.0, 10.0], (28, 1))
        ref, ref_hands, _ = build_encoder_inputs(
            actions, limits, arm_speed_limit=None, hand_speed_limit=None, fps=50
        )
        np.testing.assert_allclose(inputs[LOOKAHEAD + 1 :], ref[1:], atol=1e-6)
        np.testing.assert_allclose(hands[LOOKAHEAD:], ref_hands, atol=1e-6)

    def test_short_demo_drains(self):
        actions = sweep_actions(30)
        actions[:, 14:] = 0
        actions[-5:, 14:] = 1.0
        body = body_from_actions(actions)
        s = StreamEncoderInputs()
        s.reset(body[0], ID4)
        for b, a in zip(body, actions, strict=True):
            s.push(b, a[14:])
        s.finish()
        self.assertEqual(s.pending(), LOOKAHEAD + 30)
        inputs, hands = self.drain(s)
        self.assertEqual(len(inputs), LOOKAHEAD + 30)
        last = inputs[-1]
        np.testing.assert_allclose(last[4:33], body[-1][ISAAC_FROM_MOTOR], atol=1e-6)
        np.testing.assert_array_equal(last[294:323], 0)
        np.testing.assert_array_equal(hands[-1], 1.0)
        self.assertEqual(s.pending(), 0)

    def test_fill_holds_first_target(self):
        q0 = body_from_actions(np.full((1, 28), 0.1))[0]
        s = StreamEncoderInputs()
        s.reset(q0, ID4)
        first, _ = s.pop(ID4)  # works before any push
        np.testing.assert_allclose(
            first[4:294].reshape(10, 29), np.tile(q0[ISAAC_FROM_MOTOR], (10, 1)), atol=1e-6
        )
        q1 = body_from_actions(np.full((1, 28), 0.3))[0]
        allowed = np.stack([q0[ISAAC_FROM_MOTOR], q1[ISAAC_FROM_MOTOR]])
        for _ in range(LOOKAHEAD - 1):
            s.push(q1, np.zeros(14))
            x, _ = s.pop(ID4)
            frames = x[4:294].reshape(10, 29)
            np.testing.assert_allclose(frames[0], q0[ISAAC_FROM_MOTOR], atol=1e-6)
            for f in frames:
                self.assertTrue(np.any(np.all(np.abs(allowed - f) < 1e-6, axis=1)))

    def test_reset_drops_old_targets(self):
        a = body_from_actions(np.full((1, 28), 0.7))[0]
        b = body_from_actions(np.full((1, 28), -0.2))[0]
        s = StreamEncoderInputs()
        s.reset(a, ID4)
        for _ in range(60):
            s.push(a, np.zeros(14))
        s.reset(b, ID4)
        for _ in range(80):
            s.push(b, np.zeros(14))
            x, _ = s.pop(ID4)
            frames = x[4:294].reshape(10, 29)
            self.assertFalse(np.any(np.all(np.abs(frames - a[ISAAC_FROM_MOTOR]) < 1e-6, axis=1)))

    def test_anchor_uses_reset_heading(self):
        q0 = body_from_actions(np.zeros((1, 28)))[0]
        s = StreamEncoderInputs()
        s.reset(q0, quat(40))
        x, _ = s.pop(quat(50))
        np.testing.assert_allclose(x[584:644], rz_6d(-10), atol=1e-6)


class HandOrderTests(unittest.TestCase):
    def test_autodata_hand_order_roundtrip(self):
        self.assertEqual(sorted(AUTODATA_HAND_ORDER), sorted(HANDS))
        h = np.arange(14, dtype=float)  # value = index in AutoData order
        d = autodata_to_dataset_hands(h)
        for i, name in enumerate(AUTODATA_HAND_ORDER):
            self.assertEqual(d[HANDS.index(name)], i)
        self.assertEqual(
            d[HANDS.index("left_hand_thumb_0_joint")], AUTODATA_HAND_ORDER.index("left_hand_thumb_0_joint")
        )
        np.testing.assert_array_equal(dataset_to_autodata_hands(d), h)
        np.testing.assert_array_equal(autodata_to_dataset_hands(np.tile(h, (3, 1)))[1], d)  # batched


if __name__ == "__main__":
    unittest.main()
