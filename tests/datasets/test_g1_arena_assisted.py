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

    monkeypatch.setitem(sys.modules, "arena_sonic.handover", types.SimpleNamespace(PARK_BOTTLE=0, PARK_CASE=0))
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
