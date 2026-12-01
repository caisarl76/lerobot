"""eval_session.py: the operator verdict per trial and the session files of sonic_policy_streamer.py --trials."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
import eval_session as es


def answers(*replies):
    it = iter(replies)
    return lambda prompt="": next(it)


def test_parse_reasons():
    assert es.parse_reasons(None) == list(es.DEFAULT_FAILURE_REASONS)
    assert es.parse_reasons(" a , b,,c ") == ["a", "b", "c"]
    with pytest.raises(ValueError):
        es.parse_reasons(" , ")


def test_ask_verdict_success_redo_and_fail():
    reasons = ["x", "y", es.SAFETY_STOP]
    assert es.ask_verdict(reasons, "completed", answers("S")) == {
        "verdict": "success",
        "reason": "",
        "note": "",
    }
    assert es.ask_verdict(reasons, "completed", answers("r")) is None
    # invalid inputs are asked again: "q" verdict, "0" / "9" / "" reason (no default without a watchdog stop)
    got = es.ask_verdict(reasons, "operator stop", answers("q", "f", "0", "9", "", "2", " slipped "))
    assert got == {"verdict": "fail", "reason": "y", "note": "slipped"}


def test_ask_verdict_watchdog_preselects_safety_stop():
    reasons = ["x", "y", es.SAFETY_STOP]
    got = es.ask_verdict(reasons, "watchdog: arm joint 3 measured at 7.0 rad/s > 6", answers("f", "", ""))
    assert got == {"verdict": "fail", "reason": es.SAFETY_STOP, "note": ""}


def test_gate_verdict_consumes_the_file(tmp_path):
    (tmp_path / "verdict.1").write_text(json.dumps({"verdict": "fail", "reason": 2, "note": "n"}))
    assert es.gate_verdict(tmp_path, 1, ["a", "b"]) == {"verdict": "fail", "reason": "b", "note": "n"}
    assert not (tmp_path / "verdict.1").exists()
    (tmp_path / "verdict.2").write_text(json.dumps({"verdict": "redo"}))
    assert es.gate_verdict(tmp_path, 2, ["a"]) is None


def test_stale_stop_file_is_cleared_and_stop_is_consumed(tmp_path):
    (tmp_path / "stop.0").touch()
    es.start_trial_input(tmp_path, 0)  # left over from before the trial: must not end it
    assert not es.stop_requested(tmp_path, 0)
    (tmp_path / "stop.0").touch()
    assert es.stop_requested(tmp_path, 0)
    assert not (tmp_path / "stop.0").exists()


def fake_log(n=20, episode=slice(5, 15), t0=1000.0):
    phase = ["planner token"] * n
    phase[episode] = ["episode"] * (episode.stop - episode.start)
    return {
        "wall": list(t0 + 0.02 * np.arange(n)),
        "phase": phase,
        "state": [np.full(28, i, np.float32) for i in range(n)],
    }


def test_write_trial_files_resume_and_summary(tmp_path):
    assert es.next_trial(tmp_path / "s") == 0
    frames = [(1000.1, "egocentric", b"\xff\xd8a"), (1000.2, "egocentric", b"\xff\xd8bb")]
    extra = {"episode_end": "operator stop", "args": "{}", "verdict": "fail", "reason": "y", "note": ""}
    line = es.write_trial(tmp_path / "s", 0, fake_log(), extra, frames)
    assert line["trial"] == 0 and line["verdict"] == "fail" and line["frames"] == 2
    assert line["wall_start"] == pytest.approx(1000.1) and line["wall_stop"] == pytest.approx(1000.28)
    npz = np.load(tmp_path / "s/trial_000.npz")
    assert str(npz["verdict"]) == "fail" and npz["state"].shape == (20, 28)
    t, names, jpegs = es.load_frames(tmp_path / "s/trial_000_frames.npz")
    assert (
        list(t) == [1000.1, 1000.2]
        and list(names) == ["egocentric"] * 2
        and jpegs == [b"\xff\xd8a", b"\xff\xd8bb"]
    )
    no_episode = fake_log(episode=slice(0, 0))
    line = es.write_trial(tmp_path / "s", 1, no_episode, {**extra, "verdict": "success", "reason": ""}, [])
    assert math.isnan(line["wall_start"])
    assert es.next_trial(tmp_path / "s") == 2  # a restarted session continues at trial 2
    assert not list((tmp_path / "s").glob("*.tmp*"))
    # an empty episode is no evidence for the operator's success
    assert (
        es.summarize(tmp_path / "s") == "success 1/2; first attempt 0/2 (1 unknown, review trial_001); y: 1"
    )


def right_hand_log(*segments):
    """A 50 Hz episode whose right Dex3 hand (mean |q| over its 7 joints) holds each (value, seconds) in turn."""
    hand = np.concatenate([np.full(round(s * 50), v, np.float32) for v, s in segments])
    log = fake_log(n=len(hand), episode=slice(0, len(hand)))
    log["state"] = [np.r_[np.zeros(21), np.full(7, h)].astype(np.float32) for h in hand]
    return log


HAND_OPEN, HAND_HOLD, HAND_AIR = (
    (0.01, 1.0),
    (0.55, 2.0),
    (0.9, 1.0),
)  # bottle 0.51-0.63, air 0.86-0.93 (s01-s08)
HANDOVER = (HAND_OPEN, HAND_HOLD, (0.01, 1.5))


@pytest.mark.parametrize(
    ("segments", "operator_success", "expected"),
    [
        (HANDOVER, True, "success"),
        (HANDOVER, False, "unknown"),  # a release looks the same as a drop
        ((*HANDOVER, HAND_AIR, HAND_OPEN), False, "unknown"),  # a later attempt missed (s17 trial 2)
        ((*HANDOVER, HAND_AIR, HAND_OPEN), True, "unknown"),  # the success may come from the later attempt
        ((*HANDOVER, *HANDOVER), True, "unknown"),  # a drop, then a handover on the second attempt
        ((*HANDOVER, (0.55, 0.3), HAND_OPEN), True, "success"),  # a flick after the release is not an attempt
        (
            (HAND_OPEN, HAND_HOLD, (0.01, 1.02), HAND_HOLD),
            True,
            "unknown",
        ),  # a grasp right after the release fires
        ((HAND_OPEN, HAND_AIR, HAND_OPEN, *HANDOVER), True, "fail"),  # missed, then regrasped (s03 trial 4)
        (
            (HAND_OPEN, HAND_HOLD, HAND_AIR, HAND_OPEN),
            False,
            "fail",
        ),  # dropped while carrying: the hand closed further
        (
            (HAND_OPEN, HAND_HOLD, (0.01, 0.3)),
            True,
            "success",
        ),  # the operator stopped right after the release
        ((HAND_AIR, *HANDOVER), True, "success"),  # the startup fist is not a miss
        ((HAND_OPEN, HAND_HOLD), False, "fail"),  # still holding at the end
        ((HAND_OPEN, HAND_HOLD), True, "unknown"),  # the recording contradicts the operator
        ((HAND_OPEN,), False, "fail"),
        ((HAND_OPEN, (np.nan, 0.5), *HANDOVER), True, "unknown"),  # a gap could hide a miss
    ],
)
def test_first_attempt(tmp_path, segments, operator_success, expected):
    extra = {"episode_end": "completed", "args": "{}", "verdict": "", "reason": "", "note": ""}
    es.write_trial(tmp_path, 0, right_hand_log(*segments), extra, [])
    assert es.first_attempt(tmp_path / "trial_000.npz", operator_success) == expected


def _gate_after(tmp_path, first, second, trial=3, delay=0.2):
    """Run gate_verdict while a thread writes `first` now and `second` after `delay` seconds."""
    import threading
    import time

    path = tmp_path / f"verdict.{trial}"
    path.write_text(first)
    threading.Timer(delay, lambda: path.write_text(second)).start()
    t0 = time.time()
    got = es.gate_verdict(tmp_path, trial, ["a", "b"])
    return got, time.time() - t0


@pytest.mark.parametrize(
    "bad",
    [
        {"verdict": "fail", "reason": 0},
        {"verdict": "fail", "reason": 3},
        {"verdict": "fail"},
        {"verdict": "s"},
    ],
)
def test_gate_verdict_rejects_invalid_files_and_keeps_waiting(tmp_path, bad):
    good = json.dumps({"verdict": "fail", "reason": 1})
    got, waited = _gate_after(tmp_path, json.dumps(bad), good)
    assert got == {"verdict": "fail", "reason": "a", "note": ""}
    assert waited >= 0.15


def test_gate_verdict_does_not_consume_a_half_written_file(tmp_path):
    good = json.dumps({"verdict": "success"})
    got, waited = _gate_after(tmp_path, "", good)
    assert got == {"verdict": "success", "reason": "", "note": ""}
    assert waited >= 0.15


def test_ended_roundtrip_and_clear(tmp_path):
    es.write_ended(tmp_path, 3, "watchdog: arm speed")
    assert es.read_ended(tmp_path, 2) is None
    assert es.read_ended(tmp_path, 3) == "watchdog: arm speed"
    assert es.read_ended(tmp_path, 3) is None  # consumed


def test_clear_trial_files(tmp_path):
    for name in ("ended.4", "stop.4", "settled.4", "verdict.4", "ended.5"):
        (tmp_path / name).write_text("x")
    es.clear_trial_files(tmp_path, 4)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ended.5"]


# --end-on-handover: one pick-and-handover attempt per trial (s17, 2026-10-23: second attempts in a trial are slower and
# less accurate because the training episodes end ~2 s after the release)
OPEN, CLOSED = 0.0, 0.38  # mean of the 7 measured right-hand joints, open vs closed around the bottle


def run_detector(samples, **kw):
    """samples: [(t, right_hand_mean)] -> first t at which the detector fires, or None."""
    d = es.HandoverDetector(**kw)
    for t, h in samples:
        if d.update(h, now=t):
            return t
    return None


def ticks(t0, t1, value):
    return [(round(t, 2), value) for t in np.arange(t0, t1, 0.02)]


def test_handover_fires_after_grasp_then_release():
    s = ticks(0, 2, OPEN) + ticks(2, 4, CLOSED) + ticks(4, 6, OPEN)  # reach, grasp 2 s, release
    assert run_detector(s, open_s=1.0) == pytest.approx(5.0, abs=0.03)


def test_startup_fist_that_opens_is_not_a_handover():
    s = ticks(0, 1.5, CLOSED) + ticks(1.5, 5, OPEN)  # the hand starts closed and only opens: no grasp yet
    assert run_detector(s, open_s=1.0) is None


def test_brief_close_is_not_a_grasp():
    s = ticks(0, 1, OPEN) + ticks(1, 1.3, CLOSED) + ticks(1.3, 4, OPEN)  # 0.3 s flick < min hold 0.5 s
    assert run_detector(s, open_s=1.0) is None


def test_short_reopen_during_a_regrasp_does_not_end_the_trial():
    s = (
        ticks(0, 1, OPEN)
        + ticks(1, 2, CLOSED)
        + ticks(2, 2.5, OPEN)
        + ticks(2.5, 4, CLOSED)
        + ticks(4, 6, OPEN)
    )
    assert run_detector(s, open_s=1.0) == pytest.approx(5.0, abs=0.03)  # the 0.5 s reopen is a regrasp


def test_missing_state_is_ignored():
    s = ticks(0, 1, OPEN) + ticks(1, 2, CLOSED) + [(2.0, float("nan"))] + ticks(2.02, 4, OPEN)
    assert run_detector(s, open_s=1.0) == pytest.approx(3.02, abs=0.03)


def test_handover_uses_real_elapsed_time_not_caught_up_ticks(monkeypatch):
    """PR #47 review: ticks() catches up late ticks without sleeping, so after a 0.7 s stall the scheduled episode
    time races ahead. A hand closed for only ~0.08 s of real time must not count as a 0.5 s grasp."""
    import stream_backends as sb

    clock = [0.0]
    monkeypatch.setattr(sb.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(sb.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    monkeypatch.setattr(es.time, "monotonic", lambda: clock[0])
    d = es.HandoverDetector(open_s=1.0)
    fired = False
    for i in sb.ticks(200):
        if i == 1:
            clock[0] += 0.7  # the process was descheduled; the hand closes as execution resumes
        closed = i > 0 and clock[0] < 0.80  # ~0.08 s of real time closed, during the catch-up burst
        fired = fired or d.update(0.38 if closed else 0.0)
    assert not d.held and not fired


def test_handover_real_clock_still_detects_a_real_grasp(monkeypatch):
    import stream_backends as sb

    clock = [0.0]
    monkeypatch.setattr(sb.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(sb.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    monkeypatch.setattr(es.time, "monotonic", lambda: clock[0])
    d = es.HandoverDetector(open_s=1.0)
    fired_at = None
    for _ in sb.ticks(400):
        h = 0.38 if 1.0 <= clock[0] < 2.0 else 0.0  # open, closed 1 s, open
        if d.update(h):
            fired_at = clock[0]
            break
    assert fired_at == pytest.approx(3.0, abs=0.03)
