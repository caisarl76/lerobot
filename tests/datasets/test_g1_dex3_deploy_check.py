"""scripted_policy_server._commanded: the commanded arms the deploy-sim analysis rebuilds from the streamer's phase log
(the same model as sonic_table_startup.Commanded; pure)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
import scripted_policy_server as sps  # noqa: E402


def test_commanded_follows_the_session_phases():
    stance, init, reached = np.zeros(14), np.full(14, 0.4), np.full(14, 0.05)
    rows = np.linspace(0, 1, 31)[:, None] * np.full(14, 0.4)  # 1 s path at 30 Hz, 0 -> init
    phases = (
        ["planner token"] * 3
        + ["startup blend"] * 25
        + ["startup"] * 51
        + ["blend in"] * 50
        + ["episode"] * 5
    )
    phases += ["handback blend"] * 100
    ticks = [(0.02 * k, p) for k, p in enumerate(phases)]
    replies = [{"w": 0.05, "reply": "startup", "arms": rows.tolist(), "fps": 30}]
    chunk = [np.full((61, 14), 0.4) + np.linspace(0, 0.2, 61)[:, None]]
    cmd = sps._commanded(ticks, replies, stance, init, chunk, lambda w: reached)
    assert np.isnan(cmd[:3]).all()  # PLANNER mode before the POSE switch
    np.testing.assert_allclose(cmd[3], reached + (rows[0] - reached) / 25)  # blend starts at the reached arms
    np.testing.assert_allclose(cmd[27], rows[0])
    np.testing.assert_allclose(cmd[28 + 50], rows[-1])  # path ends on its last row
    np.testing.assert_allclose(cmd[79 + 49], init)  # blend in ends on the chunk's first row
    np.testing.assert_allclose(
        cmd[129 + 3], chunk[0][0] + 0.2 * 3 / 50 * 30 / 60, atol=1e-9
    )  # episode at t = 0.06 s
    np.testing.assert_allclose(cmd[-1], stance)  # hand back ends on the stance


def test_takeover_legs_reads_the_last_plan_request(tmp_path):
    """User 12-11: the scripted trials are encoded with the take-over legs of the session's last plan request."""
    assert sps.takeover_legs(None) is None and sps.takeover_legs(tmp_path) is None
    log = tmp_path / "stream_log.jsonl"
    log.write_text('{"w": 1, "p": "x"}\n{"req": "startup", "takeover_legs": [1, 2]}\n{"req": "hands", "takeover_legs": [3, 4]}\n')
    np.testing.assert_array_equal(sps.takeover_legs(tmp_path), [3.0, 4.0])
