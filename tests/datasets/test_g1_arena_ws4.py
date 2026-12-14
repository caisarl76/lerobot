"""WS4: stance sampling and feasibility checks (numpy; the IK tests need pink, pinocchio and the G1 URDF)."""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from handover_trials import REF_ROOT  # noqa: E402
from ws3_core import sample_placement  # noqa: E402
from ws4_stance import (  # noqa: E402
    GAP_MAX_M,
    GAP_MIN_M,
    N_CAND,
    TORSO_FRONT_M,
    YAW_MAX_DEG,
    candidates,
    case_rect_ref,
    footprint_clear,
    in_fov,
    rank,
    seen_from,
)

GEAR = Path(os.environ.get("GEAR_ROOT", Path.home() / "work/GR00T-WholeBodyControl"))
URDF = GEAR / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf"
HAVE_IK = all(importlib.util.find_spec(m) for m in ("pink", "pinocchio")) and URDF.exists()


@pytest.fixture(scope="module")
def ik():
    if not HAVE_IK:
        pytest.skip("needs pink, pinocchio and the G1 URDF")
    from g1_ik import G1IK

    return G1IK(URDF)


def _sources_stub():
    return [SimpleNamespace(xy_ref=np.array([0.4, 0.0]))]


def _ahead(dist, side=0.0):
    return np.array([dist, side, 0.0])


def test_d1_placements_match_ws3():
    # recorded WS3 D1 rows (seed 0): trial -> (x_ref, y_ref, yaw_deg)
    want = {0: (0.4228, -0.1605, 4.109), 9: (0.7482, -0.0964, 2.013), 49: (0.5802, 0.132, -0.854)}
    for t, (x, y, yaw) in want.items():
        px, py, pyaw = sample_placement(np.random.default_rng([0, t]), _sources_stub(), "D1")
        assert (round(px, 4), round(py, 4), round(float(np.degrees(pyaw)), 3)) == (x, y, yaw)


def test_candidates_stay_on_the_band():
    c = candidates(np.random.default_rng(0), (0.6, 0.05))
    edge = case_rect_ref()[0]
    gap = edge - TORSO_FRONT_M - c[:, 0]
    assert c.shape == (N_CAND, 3) and gap.min() >= GAP_MIN_M - 1e-9 and gap.max() <= GAP_MAX_M + 1e-9
    assert np.abs(np.degrees(c[:, 2])).max() <= YAW_MAX_DEG + 1e-9


def test_footprint_rejects_a_stance_inside_the_case():
    x0 = case_rect_ref()[0]
    assert footprint_clear((x0 - TORSO_FRONT_M - 0.10, 0.0, 0.0))
    assert not footprint_clear((x0 - TORSO_FRONT_M + 0.02, 0.0, 0.0))
    assert not footprint_clear(
        (x0 - TORSO_FRONT_M - 0.06, 0.0, np.radians(30))
    )  # turned: the box corner reaches in


def test_stance_closer_moves_bottle_closer():
    ref = tuple(REF_ROOT)
    a = seen_from(ref, (0.6, 0.0, 0.2), ref)
    b = seen_from((ref[0] + 0.10, ref[1], ref[2]), (0.6, 0.0, 0.2), ref)
    assert (
        np.allclose(a, (0.6, 0.0, 0.2))
        and b[0] == pytest.approx(0.5, abs=1e-9)
        and b[2] == pytest.approx(0.2)
    )


@pytest.mark.parametrize("deg", [-30.0, 30.0])
def test_turned_stance_turns_the_bottle(deg):
    ref = tuple(REF_ROOT)
    st = (ref[0], ref[1], ref[2] + np.radians(deg))
    s = seen_from(st, (0.6, 0.1, 0.2), ref)
    assert s[2] == pytest.approx(0.2 - np.radians(deg))  # bottle_yaw_ref + ref_yaw - stance_yaw
    assert np.hypot(*(s[:2] - np.array(ref[:2]))) == pytest.approx(np.hypot(0.6 - ref[0], 0.1 - ref[1]))


def test_rank_prefers_the_source_like_view():
    srcs = [SimpleNamespace(xy_ref=np.array([0.40, 0.0]))]
    near = (REF_ROOT[0] + 0.20, REF_ROOT[1], REF_ROOT[2])  # bottle at 0.6 seen at 0.4: matches the source
    assert list(rank(np.array([REF_ROOT, near]), (0.6, 0.0), srcs)) == [1, 0]


def test_in_fov_rejects_points_behind_or_outside():
    t = np.eye(4)
    assert (
        in_fov(t, [_ahead(1.0)]) and not in_fov(t, [_ahead(-1.0)]) and not in_fov(t, [_ahead(1.0, side=5.0)])
    )


def test_frame_torso_moves_with_the_waist(ik):
    from g1_ik import DEFAULT_Q29

    q = DEFAULT_Q29.copy()
    a = ik.frame(q, "torso_link")
    q[12] += 0.3  # waist yaw
    assert not np.allclose(ik.frame(q, "torso_link")[:3, :3], a[:3, :3])
