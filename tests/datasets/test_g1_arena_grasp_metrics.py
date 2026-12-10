import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training" / "arena_sonic"))
from grasp_metrics import lift_tick, palm_slip_m


def yaw_xyzw(deg):
    h = np.radians(deg) / 2
    return np.array([0, 0, np.sin(h), np.cos(h)])


class PalmSlipTests(unittest.TestCase):
    def test_moving_and_turning_together_is_zero(self):
        t = np.arange(100)
        palm = np.c_[0.3 + 0.001 * t, 0.002 * t, 0.8 + 0.001 * t]
        quat = np.stack([yaw_xyzw(d) for d in t * 0.9])
        offset = np.array([0.05, 0.02, -0.03])  # bottle in the palm frame
        rot = np.stack(
            [[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] for a in np.radians(t * 0.9)]
        )
        obj = palm + np.einsum("tij,j->ti", rot, offset)
        self.assertAlmostEqual(palm_slip_m(obj, palm, quat, 0, 99), 0.0, places=9)

    def test_sideways_slide_at_constant_distance_is_measured(self):
        palm = np.zeros((50, 3))
        quat = np.tile(yaw_xyzw(30), (50, 1))
        a = np.radians(np.linspace(0, 1, 50) * np.degrees(0.02 / 0.05))  # arc of 2 cm at radius 5 cm
        local = np.c_[0.05 * np.cos(a), 0.05 * np.sin(a), np.zeros(50)]
        c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
        obj = local @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        chord = 2 * 0.05 * np.sin(0.02 / 0.05 / 2)
        self.assertAlmostEqual(palm_slip_m(obj, palm, quat, 0, 49), chord, places=9)
        self.assertGreater(palm_slip_m(obj, palm, quat, 0, 49), 0.019)


class LiftTickTests(unittest.TestCase):
    def test_lift_that_stops_at_3cm_is_shortfall(self):
        z = np.r_[np.zeros(10), np.linspace(0, 0.03, 30), np.full(60, 0.03)]
        self.assertIsNone(lift_tick(z, 0.0, from_tick=10, deadline_ticks=50))

    def test_lift_reaching_9p5cm(self):
        z = np.r_[np.zeros(10), np.linspace(0, 0.085, 30), np.full(60, 0.095)]  # 8.5 cm at tick 39, 9.5 at 40
        self.assertEqual(lift_tick(z, 0.0, from_tick=10, deadline_ticks=50), 40)
        self.assertEqual(
            lift_tick(z + 0.7, 0.7, from_tick=10, deadline_ticks=50), 40
        )  # height above the support

    def test_deadline_and_from_tick(self):
        z = np.r_[
            np.full(5, 0.2), np.zeros(20), np.full(20, 0.1)
        ]  # high before from_tick, reached at tick 25
        self.assertEqual(lift_tick(z, 0.0, from_tick=5, deadline_ticks=20), 25)
        self.assertIsNone(lift_tick(z, 0.0, from_tick=5, deadline_ticks=19))


if __name__ == "__main__":
    unittest.main()
