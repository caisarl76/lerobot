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


def _record_npz(path, segments, n=300, quat=(1.0, 0, 0, 0)):
    """Right hand closed and welded on each (attach, release) segment; bottle lifted 10 cm while welded."""
    att, hands, low_z = np.zeros((n, 2), bool), np.zeros((n, 14)), np.zeros(n)
    for a, r in segments:
        att[a:r, 1], hands[a:r, 10:14], low_z[a:r] = True, 1.0, 0.10
    t = np.arange(n) * 0.02
    np.savez(path, t=t, det_t=t, det_attached=att, ctl_hands=hands, det_bottle_low_z=low_z,
             palm=np.zeros((n, 2, 3)), bottle_pos=np.full((n, 3), [0.0, 0.0, 0.05]),
             bottle_quat=np.tile(quat, (n, 1)))  # fmt: skip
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


def test_record_verdict_needs_a_release(tmp_path):
    from ws2_sources import record_verdict

    # held to the end of the episode: no handover happened
    v = record_verdict(_record_npz(tmp_path / "c.npz", [(100, 300)]), 0.0, 0.03, 0.2)
    assert v["verdict"] == "no_release"


def test_record_verdict_upside_down_bottle_is_tilted(tmp_path):
    from ws2_sources import record_verdict

    v = record_verdict(_record_npz(tmp_path / "d.npz", [(100, 200)], quat=(0.0, 1.0, 0, 0)), 0.0, 0.03, 0.2)
    assert v["tilt_deg_at_attach"] == 180.0 and v["verdict"] == "tilted"


def _bounds(n_right=2, n_left=1, lengths=(300, 280)):
    right = [[[0, 150], [150, n]][:n_right] for n in lengths]
    left = [[[0, n]][:n_left] for n in lengths]
    return {"right": right, "left": left}


def test_load_check_accepts_two_right_one_left_ending_at_the_demo_length():
    from ws2_sources import load_check

    assert load_check(_bounds(), [300, 280]) == [True, True]


def test_load_check_rejects_wrong_count_order_or_end():
    from ws2_sources import load_check

    assert load_check(_bounds(n_right=1), [300, 280]) == [False, False]  # one subtask on the grasping arm
    assert load_check(_bounds(), [300, 281]) == [True, False]  # last boundary is not the demo end
    b = _bounds()
    b["right"][0] = [[0, 150], [140, 300]]  # not contiguous
    assert load_check(b, [300, 280]) == [False, True]
    assert load_check({"right": _bounds()["right"]}, [300, 280]) == [False, False]  # left arm missing
    assert load_check(_bounds(), [300, 280, 250]) == [False, False, False]  # loader skipped a demo
    b = _bounds()
    b["left"][1] = []  # no subtask at all: that demo fails, the others are still checked
    assert load_check(b, [300, 280]) == [True, False]


def test_gate_verdict_counts_demos_that_pass_both():
    from ws2_sources import gate_verdict

    replay = {f"demo_{i}": {"pass": i != 3} for i in range(11)}
    load = {f"demo_{i}": True for i in range(11)}
    assert gate_verdict(replay, load) == {"n_replay_run": 11, "n_replay_pass": 10, "n_both": 10, "pass": True}
    load["demo_0"] = False
    assert gate_verdict(replay, load)["pass"] is False


def test_record_verdict_attach_line_is_a_parameter(tmp_path):
    from ws2_sources import record_verdict

    npz = _record_npz(tmp_path / "far.npz", [(100, 200)])  # palm 5 cm from the bottle at the attach
    assert record_verdict(npz, 0.0, 0.03, 0.2, far_attach_m=0.04)["verdict"] == "far_attach"
    assert record_verdict(npz, 0.0, 0.03, 0.2, far_attach_m=float("inf"))["verdict"] == "ok"
