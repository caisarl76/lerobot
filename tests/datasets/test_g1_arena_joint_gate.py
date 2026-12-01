"""joint_gate scoring on synthetic records (numpy only): the checks the 2026-12-01 checkpoint review asked for."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training" / "arena_sonic"))
from joint_gate import g2a, init_quat_err, kick_scores  # noqa: E402


def yaw_q(deg):
    h = np.radians(deg) / 2
    return np.array([np.cos(h), 0, 0, np.sin(h)])


def queue_record(n=10, reset_at=5, with_flag=True):
    lab = np.arange(n * 78, dtype=np.float32).reshape(n, 78)
    dec = np.r_[lab[:1, :64], lab[:-1, :64]]
    # the decoder uses the sent token on an env's first tick after its reset
    dec[reset_at] = lab[reset_at, :64]
    j = {"label78": lab, "decoded_token": dec, "applied_hands": lab[:, 64:].copy()}
    if with_flag:
        j["stream_reset"] = np.isin(np.arange(n), [0, reset_at])
    return j


def test_g2a_honours_recorded_stream_resets():
    assert g2a(queue_record())["pass"]
    assert g2a(queue_record())["token_rows_off"] == 0


def test_g2a_without_flag_counts_only_row_zero_as_first_tick():
    assert g2a(queue_record(with_flag=False))["token_rows_off"] == 1  # old records: a mid-run reset shows up


def test_init_quat_must_be_the_quat_at_stream_start():
    used = np.stack([yaw_q(d) for d in np.linspace(0, 3, 8)])
    good = {
        "root_quat_used": used,
        "init_quat": np.tile(used[0], (8, 1)),
        "stream_reset": np.eye(8, dtype=bool)[0],
    }
    assert init_quat_err(good) == 0.0
    recaptured = dict(good, init_quat=used.copy())  # a bug that re-captures the init quat every tick
    assert init_quat_err(recaptured) > 1e-3
    two = dict(good, stream_reset=np.isin(np.arange(8), [0, 4]))
    two["init_quat"] = np.r_[np.tile(used[0], (4, 1)), np.tile(used[4], (4, 1))]
    assert init_quat_err(two) == 0.0


def kick_record(back_deg, z=0.75, kick=60, n=140):
    yaw = np.where(np.arange(n) < kick - 1, 0.0, 10.0)
    yaw[kick:] = 10.0 - back_deg * np.minimum(np.arange(n - kick) / 50, 1)
    pelvis = np.zeros((n, 7))
    pelvis[:, 2] = z
    pelvis[:, 3:7] = np.stack([yaw_q(d) for d in yaw])
    enc = np.zeros((n, 1751))
    a = np.radians(np.where(np.arange(n) < kick, 0.0, -10.0))
    enc[:, 584], enc[:, 586] = np.cos(a), np.sin(a)  # m00, m10 of the first anchor frame
    return {"pelvis": pelvis, "enc_input": enc, "yaw_kick_tick": np.array(kick)}


def test_kick_requires_the_robot_to_turn_back():
    assert kick_scores(kick_record(back_deg=5.4))["pass"]
    stuck = kick_scores(kick_record(back_deg=0.0))
    assert not stuck["pass"] and stuck["yaw_back_deg_50_ticks"] < 3


def test_kick_height_is_measured_against_the_run_before_the_kick():
    s = kick_scores(kick_record(back_deg=5.4, z=0.75))  # 3.7 cm below 0.787, steady: standing
    assert s["pass"] and s["pelvis_z_max_dev_m"] < 1e-9
    sag = kick_record(back_deg=5.4, z=0.75)
    sag["pelvis"][80:, 2] -= 0.05
    assert not kick_scores(sag)["pass"]


# ---- external checkpoint review (2026-12-01)
from joint_gate import (  # noqa: E402
    compare_same_rows,
    initial_yaw_diff_deg,
    sent_token_err,
    stream_starts,
    yaw_dev_max_deg,
)


def palm_record(n=100, seed=0):
    rng = np.random.default_rng(seed)
    pelvis = np.zeros((n, 7))
    pelvis[:, 3] = 1.0
    return {"pelvis": pelvis, "palm": rng.normal(size=(n, 2, 3)) * 0.1}


def test_same_rows_compare_rejects_a_truncated_replay():
    a = palm_record()
    b = {k: v[:11] for k, v in a.items()}
    ok, *_ = compare_same_rows(a, b, need=100)
    assert not ok


def test_same_rows_compare_sees_a_corrupted_tail_and_tests_every_shift():
    a = palm_record()
    b = {k: v.copy() for k, v in a.items()}
    ok, fixed, best, by = compare_same_rows(a, b, need=100)
    assert ok and fixed["max"] == 0.0 and best == 0 and sorted(by) == list(range(-3, 4))
    b["palm"][-2:] += 1.0
    _, fixed, _, _ = compare_same_rows(a, b, need=100)
    assert fixed["max"] > 100  # cm


def test_sent_tokens_must_be_the_encoding_of_the_recorded_inputs():
    class Enc:
        def encode(self, x):
            return x[:, :64] * 2

    x = np.random.default_rng(0).normal(size=(5, 1751)).astype(np.float32)
    j = {"enc_input": x, "label78": np.c_[x[:, :64] * 2, np.zeros((5, 14))]}
    assert sent_token_err(j, Enc()) == 0.0
    j["label78"][3, 7] += 1 / 16  # one token component changed before sending
    assert sent_token_err(j, Enc()) > 0


def test_initial_yaw_difference_is_measured_from_the_records():
    a = {"pelvis": np.r_[[[0, 0, 0, *yaw_q(0.3)]]]}
    b = {"pelvis": np.r_[[[0, 0, 0, *yaw_q(90.2)]]]}
    assert abs(initial_yaw_diff_deg(a, b) - 89.9) < 1e-6
    assert abs(initial_yaw_diff_deg(a, a)) < 1e-9


def test_stream_starts_requires_the_first_row():
    j = {"stream_reset": np.isin(np.arange(30), [20]), "root_quat_used": np.zeros((30, 4))}
    try:
        stream_starts(j)
    except ValueError:
        return
    raise AssertionError("a record whose first row is not a stream start must be rejected")


def test_yaw_deviation_wraps_and_sees_the_middle():
    pel = np.zeros((5, 7))
    pel[:, 3:7] = np.stack([yaw_q(d) for d in (179.0, -178.0, -170.0, -178.0, 179.0)])
    assert abs(yaw_dev_max_deg({"pelvis": pel}) - 11.0) < 1e-6  # 179 -> -170 is 11 deg, end equals start


def test_kick_turn_back_wraps_at_180():
    k = kick_record(back_deg=5.4)
    rot = np.stack([yaw_q(175.0)] * len(k["pelvis"]))  # turn the whole run by 175 deg about z
    w1, x1, y1, z1 = rot.T
    w2, x2, y2, z2 = k["pelvis"][:, 3:7].T
    k["pelvis"][:, 3:7] = np.stack([w1 * w2 - z1 * z2, 0 * w1, 0 * w1, w1 * z2 + z1 * w2], -1)
    assert abs(kick_scores(k)["yaw_back_deg_50_ticks"] - 5.4) < 1e-6
