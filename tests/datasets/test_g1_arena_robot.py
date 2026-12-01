"""g1_robot pure helpers (no Isaac): finger filter order, cylinder lowest point, hold counting."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training" / "arena_sonic"))
from g1_robot import (  # noqa: E402
    FINGERS,
    HAND_LINKS,
    cylinder_low_z,
    finger_columns,
    hand_filter_exprs,
    hold_count,
)


def test_filter_paths_follow_fingers_order():
    exprs = hand_filter_exprs("/R")
    assert len(FINGERS) == 14 and len(exprs) == len(HAND_LINKS) == 16
    assert all(e.endswith("/" + n) for e, n in zip(exprs, HAND_LINKS, strict=True))
    assert exprs[2].endswith(
        "left_wrist_yaw_link/left_hand_thumb_0_link/left_hand_thumb_1_link/left_hand_thumb_2_link"
    )
    thumb, fingers = finger_columns("right")
    assert [FINGERS[m] for m in thumb] == [f"right_hand_thumb_{i}_link" for i in range(3)]
    assert len(fingers) == 4 and all(
        "right_hand_" in FINGERS[m] and "thumb" not in FINGERS[m] for m in fingers
    )


def test_cylinder_low_z_upright_and_lying():
    up = torch.tensor([[0.0, 0, 0, 1]])
    assert torch.allclose(cylinder_low_z(torch.tensor([1.0]), up, 0.033, 0.155), torch.tensor([1.0 - 0.0775]))
    h = math.sin(math.pi / 4)
    lying = torch.tensor([[h, 0, 0, h]])  # 90 deg about x
    assert torch.allclose(
        cylinder_low_z(torch.tensor([1.0]), lying, 0.033, 0.155), torch.tensor([1.0 - 0.033]), atol=1e-6
    )


def test_hold_count_needs_thumb_and_finger_each_tick():
    c = torch.zeros(3, dtype=torch.long)
    thumb = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]])
    finger = torch.tensor([[0.0, 0.6, 0, 0], [0.0, 0.4, 0, 0], [2.0, 0, 0, 0]])
    c = hold_count(c, thumb, finger, 0.5)
    assert c.tolist() == [1, 0, 0]
    c = hold_count(c, thumb, finger, 0.5)
    assert c.tolist() == [2, 0, 0]
    c = hold_count(c, thumb * 0, finger, 0.5)
    assert c.tolist() == [0, 0, 0]
