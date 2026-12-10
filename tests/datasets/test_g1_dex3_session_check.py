"""sonic_table_startup.session_criteria: the whole-session pass criteria on a synthetic recorded timeline (pure; the
session run itself is the integration check)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "g1_dex3_training"))
import sonic_table_startup as sts  # noqa: E402

# PLANNER (no command yet), a hold, arm blend + path (moving 0.5 rad over 60 ticks), a 1.2 s hold, policy blend in +
# episode, the operator hold after it
PHASES = ["PLANNER"] * 10 + ["holding"] * 50 + ["startup blend"] * 25 + ["startup"] * 60 + ["holding"] * 60
PHASES += ["blend in"] * 50 + ["episode"] * 20 + ["hold for operator"] * 60


def first(phase, after=0):
    return PHASES.index(phase, after)


def timeline():
    n = len(PHASES)
    cmd = np.zeros((n, 14))
    cmd[: first("holding")] = np.nan
    move = np.arange(first("startup"), first("blend in") - 60)
    cmd[move, 0] = np.linspace(0, 0.5, len(move))
    cmd[move[-1] :, 0] = 0.5
    return {
        "phase": list(PHASES),
        "arms": np.nan_to_num(cmd),  # perfect tracking
        "cmd": cmd,
        "table": np.full((n, 3), 0.10),
        "table_names": ["a", "b", "c"],
        "contact": [""] * n,
        "floor": np.full(n, 8),
        "feet": np.zeros(n),
        "tilt": np.ones(n),
    }


def test_clean_timeline_passes():
    res = sts.session_criteria(timeline())
    assert res["pass"], res["criteria"]
    c = res["criteria"]
    assert c["boundary_err_rad"]["n"] == 3  # startup blend, after startup, blend in
    assert c["hold_end_err_rad"]["n"] == 2  # before the blend, after the path
    assert len(res["policy_holds"]) == 1  # the operator hold after the trial: on the policy's command


def test_policy_hold_error_not_judged():
    tl = timeline()
    tl["arms"][first("hold for operator") :, 5] += (
        0.2  # SONIC short of the policy's end pose (constant, no jump)
    )
    tl["arms"][first("hold for operator") - 5 : first("hold for operator"), 5] += np.linspace(0.03, 0.2, 5)
    res = sts.session_criteria(tl)
    assert res["pass"], res["criteria"]
    assert res["policy_holds"][0]["err_rad"] == pytest.approx(0.2)


@pytest.mark.parametrize("phase, judged", [("holding", True), ("episode", False), ("PLANNER", True)])
def test_contact_tick_fails_outside_the_trial(phase, judged):
    tl = timeline()
    tl["contact"][first(phase) + 3] = "right_hand_index_1_link/0"
    c = sts.session_criteria(tl)["criteria"]["table_contact_ticks"]
    assert c["pass"] is not judged
    if judged:
        assert c["geom"] == "right_hand_index_1_link/0" and c["phase"] == phase


def test_trial_clearance_not_judged_but_hold_clearance_is():
    tl = timeline()
    tl["table"][first("episode") + 5, 1] = 0.005
    assert sts.session_criteria(tl)["pass"]
    tl["table"][first("hold for operator") + 5, 2] = 0.014
    c = sts.session_criteria(tl)["criteria"]["reached_clearance_cm"]
    assert not c["pass"] and c["geom"] == "c" and c["value"] == 1.4


def test_boundary_jump_fails():
    tl = timeline()
    k = first("startup blend")
    tl["arms"][k + 2 :, 3] += 0.06  # reached jump, commanded unchanged
    c = sts.session_criteria(tl)["criteria"]["boundary_err_rad"]
    assert not c["pass"] and c["value"] == pytest.approx(0.06)
    worst = max(c["each"], key=lambda e: e["err_rad"])
    assert worst["boundary"] == "startup blend"


def test_hold_end_error_fails():
    tl = timeline()
    tl["arms"][first("blend in") - 20 : first("blend in"), 5] += (
        0.11  # drifts away from the goal during the hold
    )
    c = sts.session_criteria(tl)["criteria"]
    assert not c["hold_end_err_rad"]["pass"]
    assert c["hold_end_err_rad"]["value"] == pytest.approx(0.11)


def test_speed_feet_tilt():
    tl = timeline()
    k = first("holding", first("startup"))
    tl["arms"][k + 10 :, 6] += 0.2  # 0.2 rad in one tick: 2 rad/s over 0.1 s
    tl["feet"][k + 20] = 0.045  # over the 4 cm limit (user 12-10)
    tl["tilt"][k + 30] = 5.0
    tl["floor"][k + 40] = 7
    c = sts.session_criteria(tl)["criteria"]
    assert not c["reached_arm_speed_rad_s"]["pass"] and c["reached_arm_speed_rad_s"][
        "value"
    ] == pytest.approx(2.0)
    assert (
        not c["feet_moved_cm"]["pass"]
        and not c["tilt_max_deg"]["pass"]
        and not c["foot_contacts_min"]["pass"]
    )


def test_handback_blend_boundary_not_judged():
    """The hand-back blend (straight after the descent) moves the arms toward the planner token's own reference, which
    the commanded-arm model does not know: no boundary there, and no false fail."""
    tl = timeline()
    n = len(PHASES)
    extra = ["descent"] * 30 + ["handback blend"] * 100
    tl["phase"] += extra
    for k in ("arms", "cmd"):
        tl[k] = np.vstack([tl[k], np.repeat(tl[k][-1:], len(extra), 0)])
    tl["arms"][n + 30 :, 2] += np.linspace(
        0, 0.1, 100
    )  # reached drifts with the token blend, command unchanged
    for k, v in (("table", tl["table"][-1:]), ("floor", tl["floor"][-1:]), ("feet", tl["feet"][-1:]),
                 ("tilt", tl["tilt"][-1:])):  # fmt: skip
        tl[k] = np.concatenate([tl[k], np.repeat(v, len(extra), 0)])
    tl["contact"] += [""] * len(extra)
    c = sts.session_criteria(tl)["criteria"]["boundary_err_rad"]
    assert c["pass"] and not [
        e for e in c["each"] if "handback" in e["boundary"] or "descent" in e["boundary"]
    ]


def test_plan_blend_starts_at_reached_arms():
    """After a policy hold the arm sits off the held command; the plan's blend is modelled from the reached arms."""
    from types import SimpleNamespace

    qadr = np.arange(29)
    reached, held, row0 = np.full(14, 0.1), np.full(14, 0.4), np.full(14, 0.1)
    rec = {"phase": [], "cmd": [], "qpos": []}
    pub = SimpleNamespace(n=0, cmd_arms=held.copy(), robot=SimpleNamespace(qadr=qadr), rec=rec)
    tr = sts.Commanded(pub)
    tr.rep = {"arms": [row0], "fps": 30}
    for phase in ("holding", "return blend", "return blend"):
        pub.n += 1
        q = np.zeros(29)
        q[15:29] = reached
        pub.rec["qpos"].append(q)
        pub.rec["phase"].append(None)
        pub.rec["cmd"].append(None)
        tr(None, None, phase)
    np.testing.assert_allclose(pub.rec["cmd"][-1], reached)  # not a step from 0.4 toward 0.1


def test_plan_blend_after_unreached_hold_passes():
    """The held command before a plan blend sits 0.3 rad off the still arm: no boundary error (the plan starts there)."""
    tl = timeline()
    k = first("startup blend")
    tl["cmd"][first("holding") : k, 1] = 0.3  # held, never reached; the blend model starts at the reached arms (0)
    assert sts.session_criteria(tl)["criteria"]["boundary_err_rad"]["pass"]
    tl["arms"][k + 3 :, 1] = 0.2  # the arm itself jumps at the switch: still caught
    assert not sts.session_criteria(tl)["criteria"]["boundary_err_rad"]["pass"]


def test_lift_switch_hold_not_judged():
    """A hold inside a startup path (arms held while the hands close, then the path moves on) has no goal: its end error
    goes to switch_holds; the hold after the path is still judged."""
    tl = timeline()
    a, b = first("startup"), first("blend in") - 60  # the moving rows
    mid = (a + b) // 2
    tl["phase"] = tl["phase"][:mid] + ["startup"] * 60 + tl["phase"][mid:]
    for key in ("arms", "cmd", "table", "floor", "feet", "tilt"):
        x = tl[key]
        tl[key] = np.concatenate([x[:mid], np.repeat(x[mid : mid + 1], 60, 0), x[mid:]])
    tl["contact"] = tl["contact"][:mid] + [""] * 60 + tl["contact"][mid:]
    # SONIC lags during the switch hold (rises to 0.2 rad at its last row mid + 60), then catches up
    tl["arms"][mid + 1 : mid + 61, 2] += np.linspace(0, 0.2, 60)
    tl["arms"][mid + 61 : mid + 91, 2] += np.linspace(0.2, 0, 31)[1:]
    res = sts.session_criteria(tl)
    assert res["pass"], res["criteria"]
    assert len(res["switch_holds"]) == 1 and res["switch_holds"][0]["err_rad"] == pytest.approx(0.2)
    assert res["criteria"]["hold_end_err_rad"]["n"] == 2
