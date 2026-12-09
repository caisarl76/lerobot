"""WS2 Task 3: closing hand, bottle estimate and the reference-world transform (numpy only)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from ws2_sources import arena_to_ref, bottle_estimate, close_tick, ref_to_arena  # noqa: E402


def _ramp(cols, t0=100, t1=150, top=1.2, n=300):
    h = np.zeros((n, 14))
    h[t0:t1, cols] = np.linspace(0, top, t1 - t0, endpoint=False)[:, None]
    h[t1:, cols] = top
    return h


def test_close_tick_picks_closing_hand():
    assert close_tick(_ramp([10, 11, 12, 13])) == ("right", 125)
    assert close_tick(_ramp([3, 4, 5, 6])) == ("left", 125)


def test_close_tick_none_when_flat():
    assert close_tick(_ramp([10, 11, 12, 13], top=0.2)) is None  # rise below 0.3 rad


def test_bottle_estimate_mirrors_left():
    off = np.array([0.02, -0.05, 0.03])
    palm_r, yaw = np.array([0.35, -0.10, 0.9]), 0.3
    right = bottle_estimate(palm_r, yaw, "right", off)
    # mirror the scene about the pelvis xz plane (yaw -> -yaw, y -> -y): the left estimate mirrors the right one
    left = bottle_estimate(palm_r * [1, -1, 1], -yaw, "left", off)
    assert np.allclose(left, right * [1, -1])
    assert np.allclose(
        right, palm_r[:2] - (np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ off[:2])
    )


def test_ref_arena_roundtrip():
    ref_root = (0.010, -0.009, np.radians(1.5))  # handover_trials.REF_ROOT (the spike ran without --ref_root)
    root = (0.0503, -0.0096, np.radians(2.82))
    xy = np.array([0.312, -0.05])
    a = ref_to_arena(xy, ref_root, root)
    assert np.allclose(arena_to_ref(a, ref_root, root), xy)
    # the placement of the spike run: reference (0.312, -0.05) -> arena (0.3532, -0.0436)
    assert np.allclose(a, [0.3532, -0.0436], atol=2e-4)


def _record_npz(path, segments, n=300):
    """Right hand closed and welded on each (attach, release) segment; bottle lifted 10 cm while welded."""
    att, hands, low_z = np.zeros((n, 2), bool), np.zeros((n, 14)), np.zeros(n)
    for a, r in segments:
        att[a:r, 1], hands[a:r, 10:14], low_z[a:r] = True, 1.0, 0.10
    t = np.arange(n) * 0.02
    np.savez(path, t=t, det_t=t, det_attached=att, ctl_hands=hands, det_bottle_low_z=low_z,
             palm=np.zeros((n, 2, 3)), bottle_pos=np.full((n, 3), [0.0, 0.0, 0.05]),
             bottle_quat=np.tile([1.0, 0, 0, 0], (n, 1)))  # fmt: skip
    return path


def test_record_verdict_ok_for_one_grasp(tmp_path):
    from ws2_sources import record_verdict

    v = record_verdict(_record_npz(tmp_path / "a.npz", [(100, 200)]), 0.0, 0.03, 0.2)
    assert v["verdict"] == "ok" and v["attach_row"] == 100 and v["release_row"] == 200


def test_record_verdict_rejects_a_weld_after_the_release(tmp_path):
    from ws2_sources import record_verdict

    # the operator opens and closes again (ep 19): a demo cut at the first release would end welded
    v = record_verdict(_record_npz(tmp_path / "b.npz", [(100, 200), (212, 280)]), 0.0, 0.03, 0.2)
    assert v["verdict"] == "reattach"
