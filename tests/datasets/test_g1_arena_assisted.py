"""WS2 Task 1: the assisted grasp's release rule (numpy only)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from assisted_grasp import closure, release_row  # noqa: E402


def _hands(right_closure):
    h = np.zeros((len(right_closure), 14))
    h[:, 10:14] = np.asarray(right_closure)[:, None]
    return h


def test_closure_uses_index_middle_of_the_side():
    h = np.zeros((1, 14))
    h[0, 3:7], h[0, 10:14] = -0.4, 0.8  # left closes negative in some orders: magnitude counts
    assert np.allclose(closure(h, 0), [0.4]) and np.allclose(closure(h, 1), [0.8])


def test_release_when_closure_falls_3pct_below_its_max_since_attach():
    c = [0.0] * 5 + [1.0] * 5 + [1.2] * 5 + [1.17] * 3 + [1.1] * 3  # attach at 5, peak 1.2, 1.17 = 97.5 %
    assert release_row(_hands(c), 1, 5) == 18


def test_no_release_while_hand_stays_closed():
    assert release_row(_hands([0.0, 1.0, 1.0, 0.99]), 1, 1) is None


def test_quat_matrix_roundtrip_including_180_deg():
    from assisted_grasp import _quat_xyzw, _rot

    rng = np.random.default_rng(0)
    qs = list(rng.normal(size=(50, 4))) + [np.array([1.0, 0, 0, 0]), np.array([0, 0.6, 0.8, 0])]
    for q in qs:
        q = q / np.linalg.norm(q)
        assert np.allclose(_rot(_quat_xyzw(_rot(q))), _rot(q), atol=1e-9)


class _Obj:
    class data:  # noqa: N801
        root_link_pos_w = np.array([0.3, -0.05, 0.9])
        root_link_quat_w = np.array([0.0, 0.0, 0.0, 1.0])


def _grasp():
    from assisted_grasp import AssistedGrasp

    g = object.__new__(AssistedGrasp)  # no Isaac: the wrist and object reads are stubbed
    g.obj, g._np = _Obj, (lambda x: x)
    g._wrist = lambda side: (np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3))
    g.reset()
    return g


def test_no_reattach_after_release_until_contact_ends():
    g, closed, opening = _grasp(), _hands([1.0])[0], _hands([0.9])[0]
    g.decide([False, True], closed)
    assert g.attached(1)
    g.decide([False, True], opening)  # closure 10 % below its peak: release
    assert not g.attached(1)
    g.decide([False, True], opening)  # the fingers still push: no new weld
    assert not g.attached(1)
    g.decide([False, False], opening)  # contact ends
    g.decide([False, True], closed)  # a new grasp may attach
    assert g.attached(1)


def test_park_releases_a_weld_left_from_the_previous_trial(monkeypatch):
    import types

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training"))
    from handover_trials import Sim

    monkeypatch.setitem(
        sys.modules, "arena_sonic.handover", types.SimpleNamespace(PARK_BOTTLE=0, PARK_CASE=0)
    )
    sim = object.__new__(Sim)  # no Isaac: the pose write is stubbed
    sim.case = sim.bottle = None
    sim._pose = lambda obj, pose: None
    sim.assist = _grasp()
    sim.assist.decide([False, True], _hands([1.0])[0])  # the trial ends holding the bottle
    assert sim.assist.attached(1)
    sim.park()  # run_trial: env.reset(), park(), then 250 settle ticks that call assist.apply()
    assert not sim.assist.attached(1)


def test_no_attach_on_contact_with_an_open_hand():
    g, closed, open_ = _grasp(), _hands([1.0])[0], _hands([0.0])[0]
    g.decide([False, True], open_)  # the hand never closed: a touch is not a grasp
    assert not g.attached(1)
    g.decide([False, True], closed)
    g.decide([False, True], open_)  # release
    g.decide([False, False], open_)  # contact ends
    g.decide([False, True], open_)  # re-contact while open: closure 0 < 50 % of the max so far (1.0)
    assert not g.attached(1)
    g.decide([False, True], _hands([0.6])[0])  # closing again past 50 %: a grasp
    assert g.attached(1)


def _spot(root, name, att, closure_right, lift_m=0.15):
    """A fake assisted grid run: right hand attached on rows `att`, bottle lifted from row 3."""
    n = len(closure_right)
    a = np.zeros((n, 2), bool)
    a[att, 1] = True
    low = np.where(np.arange(n) >= 3, lift_m, 0.0)
    (root / name).mkdir()
    np.savez(root / name / "trial_000_sim.npz", det_attached=a, det_bottle_low_z=low,
             ctl_hands=_hands(closure_right))  # fmt: skip


def test_grid_check_needs_a_release_on_lifted_and_heavy_spots(tmp_path):
    import json

    from assisted_check import main

    closed, released = [1.0] * 10, [1.0] * 6 + [0.0] * 4
    for name in ("x1", "heavy5kg_x1"):
        _spot(tmp_path, name, slice(2, 10), closed)  # never released, welded to the end
    main(tmp_path)
    res = json.loads((tmp_path / "assisted_check.json").read_text())
    assert res["x1"]["pass"] is False and res["heavy5kg_x1"]["pass"] is False
    for name in ("x1", "heavy5kg_x1"):
        (tmp_path / name / "trial_000_sim.npz").unlink()
        (tmp_path / name).rmdir()
        _spot(tmp_path, name, slice(2, 7), released)  # released at row 6, detached within 2 rows
    main(tmp_path)
    res = json.loads((tmp_path / "assisted_check.json").read_text())
    assert res["x1"]["pass"] is True and res["heavy5kg_x1"]["pass"] is True


def test_grid_check_needs_an_observed_detach_and_no_reattach(tmp_path):
    import json

    from assisted_check import main

    _spot(tmp_path, "x1", slice(2, 10), [1.0] * 9 + [0.0])  # opens on the last row: never seen detached
    a = np.zeros((10, 2), bool)
    a[2:7, 1], a[8:, 0] = True, True  # right released at 6 and detached, then the left hand welds
    (tmp_path / "x2").mkdir()
    np.savez(tmp_path / "x2" / "trial_000_sim.npz", det_attached=a,
             det_bottle_low_z=np.where(np.arange(10) >= 3, 0.15, 0.0),
             ctl_hands=_hands([1.0] * 6 + [0.0] * 4))  # fmt: skip
    main(tmp_path)
    res = json.loads((tmp_path / "assisted_check.json").read_text())
    assert res["x1"]["pass"] is False and res["x2"]["pass"] is False
