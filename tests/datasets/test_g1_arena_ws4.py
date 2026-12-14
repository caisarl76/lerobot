"""WS4: stance sampling and feasibility checks (numpy; the IK tests need pink, pinocchio and the G1 URDF)."""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from handover_trials import REF_ROOT  # noqa: E402
from ws3_core import Fns, Source, build_plan, planar, sample_placement  # noqa: E402
from ws4_stance import (  # noqa: E402
    BOTTLE_Z,
    FOOT_BOX,
    GAP_MAX_M,
    GAP_MIN_M,
    N_CAND,
    PELVIS_TF,
    PELVIS_Z,
    REACH_STRIDE,
    TORSO_FRONT_M,
    VIS_MARGIN_PX,
    YAW_MAX_DEG,
    bottle_pose_seen,
    candidates,
    case_rect_ref,
    choose,
    footprint_clear,
    in_fov,
    points_clear,
    rank,
    reach,
    reach_rows,
    seen_from,
    start_wrists,
    write_stances,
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


# ---- Task 2: reach, chooser, stances file
FNS = Fns(
    transform=lambda src, obj0, obj: obj @ np.linalg.inv(obj0) @ src,
    interp=lambda a, b, n: np.stack(
        [np.r_[np.c_[(a if k < n else b)[:3, :3], a[:3, 3] + (k + 1) / (n + 1) * (b[:3, 3] - a[:3, 3])], [[0, 0, 0, 1]]]
         for k in range(n + 1)]
    ),
    select=lambda sources, bottle, rng: 0,
)  # fmt: skip


def _pose4(x, y, z, yaw=0.0):
    m = np.eye(4)
    m[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    m[:3, 3] = [x, y, z]
    return m


@pytest.fixture(scope="module")
def source(ik):
    """A right-hand grasp whose pre-grasp wrist is the FK of a raised arm (reachable by construction): start wrist ->
    pre-grasp over 60 rows (FK of a joint-space path), hold 20 (close at 60), lift 8 cm over 40; bottle 6 cm ahead of the wrist."""
    from g1_ik import DEFAULT_Q29

    r0, l0 = start_wrists(ik)
    q = DEFAULT_Q29.copy()
    q[22], q[25] = -0.7, 0.4  # right shoulder pitch forward, elbow less bent
    pel = planar(
        np.r_[REF_ROOT[0], REF_ROOT[1], PELVIS_Z, 0, 0, np.sin(REF_ROOT[2] / 2), np.cos(REF_ROOT[2] / 2)]
    )
    wpre = pel @ ik.fk(q)["right"]
    bottle0 = _pose4(wpre[0, 3] + 0.06, wpre[1, 3], BOTTLE_Z)
    path = [pel @ ik.fk(DEFAULT_Q29 + f * (q - DEFAULT_Q29))["right"] for f in np.linspace(0.0, 1.0, 60)]
    rows = [np.stack(path)]  # smooth approach (FK along a joint-space path)
    rows.append(np.repeat(wpre[None], 20, 0))
    lift = wpre.copy()
    lift[2, 3] += 0.08
    rows.append(FNS.interp(wpre, lift, 39))
    term = sum(len(r) for r in rows) - 1  # last lift row; 20 carry rows follow
    rows.append(np.repeat(lift[None], 20, 0))
    right = np.concatenate(rows)
    t = len(right)
    hands = np.zeros((t, 14))
    hands[60:, 10:14] = 1.0
    return Source(name="demo_x", right=right, left=np.repeat(l0[None], t, 0), bottle=np.repeat(bottle0[None], t, 0),
                  hands=hands, term=term, pre=55, close=60, xy_ref=bottle0[:2, 3].copy(), root=pel)  # fmt: skip


def _plan_at(source, x, y=None, yaw=0.0, ik=None):
    r0, l0 = start_wrists(ik)
    b = source.bottle[0]
    bottle = _pose4(x, b[1, 3] if y is None else y, BOTTLE_Z, yaw)
    return build_plan(source, bottle, r0, l0, FNS, root=source.root)


def test_reach_fails_far_and_passes_near(ik, source):
    assert not reach(_plan_at(source, 0.75, ik=ik), ik, REACH_STRIDE)[
        0
    ]  # WS3 D1: all ik failures past x 0.65
    assert reach(_plan_at(source, source.bottle[0][0, 3], ik=ik), ik, 1)[0]


def test_reach_always_checks_the_stop_rows(ik, source):
    plan = _plan_at(source, source.bottle[0][0, 3], ik=ik)
    rows = reach_rows(plan, REACH_STRIDE)
    assert {plan.pre, plan.close - 1, plan.close, plan.lift_end} <= set(rows) and rows == sorted(rows)
    assert max(rows) == plan.lift_end and len(reach_rows(plan, 1)) == plan.lift_end + 1


@pytest.mark.parametrize("deg", [-30.0, 30.0])
def test_wrist_targets_follow_the_turned_bottle(deg, ik, source):
    # the bottle given to build_plan carries the stance yaw; the pre-grasp target in the bottle frame is unchanged
    r0, l0 = start_wrists(ik)
    xy, yaw = (0.45, 0.0), np.radians(5.0)
    st = (REF_ROOT[0], REF_ROOT[1], REF_ROOT[2] + np.radians(deg))
    b = bottle_pose_seen(st, xy, yaw)
    assert np.arctan2(b[1, 0], b[0, 0]) == pytest.approx(yaw - np.radians(deg))
    p = build_plan(source, b, r0, l0, FNS, root=source.root)
    got = np.linalg.inv(b) @ p.right[p.pre]  # plan row pre = N_START + source row pre
    want = np.linalg.inv(source.bottle[0]) @ source.right[source.pre]
    assert np.allclose(got, want, atol=1e-9)


def test_choose_reports_no_stance_for_an_unreachable_bottle(ik, source):
    out = choose((10.0, 0.0), 0.0, [source], FNS, ik, np.random.default_rng(0))
    assert out["stance"] is None and out["source"] is None and out["reason"] in {"no_clear", "no_reach"}
    assert out["n_tried"] >= 1


def test_stances_rows_keep_the_ws3_placement(tmp_path):
    seen = []

    def fake_choose(bottle_xy, bottle_yaw, rng):
        seen.append(rng.random())  # the stance RNG is separate: drawing from it must not move the placement
        return {
            "stance": None,
            "source": None,
            "reason": "no_clear",
            "n_clear": 0,
            "n_tried": 0,
            "fail_row": None,
        }

    out = tmp_path / "s.jsonl"
    write_stances(_sources_stub(), out, seed=0, trials=[0, 9], choose_fn=fake_choose)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["trial"], r["xy_ref"], r["yaw_deg"]) for r in rows] == [
        (0, [0.4228, -0.1605], 4.109),
        (9, [0.7482, -0.0964], 2.013),
    ]
    assert len(seen) == 2


# ---- Task 3: teleport stance in the Isaac run
def _sim_stub(root):
    from handover_trials import Sim

    sim = object.__new__(Sim)
    sim.ref_root = tuple(REF_ROOT)
    sim.stance = sim.ref_root
    sim.root_pose2d = lambda: tuple(root)
    return sim


def _relative_to_root(root, pose):
    return seen_from(root, pose, ref=(0.0, 0.0, 0.0))  # inv(T_root) @ T_pose


def test_default_stance_is_the_reference_mapping():
    sim = _sim_stub(root=(0.02, -0.01, np.radians(2.0)))
    rx, ry, ryaw = sim.ref_root  # WS3's mapping, written out
    ax, ay, ayaw = sim.root_pose2d()
    c, s = np.cos(-ryaw), np.sin(-ryaw)
    rel = np.array([c * (0.6 - rx) - s * (0.1 - ry), s * (0.6 - rx) + c * (0.1 - ry)])
    c, s = np.cos(ayaw), np.sin(ayaw)
    want = np.array([ax + c * rel[0] - s * rel[1], ay + s * rel[0] + c * rel[1]])
    xy, dyaw = sim.from_ref((0.6, 0.1))
    assert np.allclose(xy, want) and dyaw == pytest.approx(ayaw - ryaw)


def test_stance_shift_moves_case_and_bottle_together():
    sim = _sim_stub(root=REF_ROOT)
    a_case, a_bottle = sim.from_ref((0.8, 0.0))[0], sim.from_ref((0.6, 0.1))[0]
    sim.stance = (REF_ROOT[0] + 0.1, REF_ROOT[1], REF_ROOT[2])
    b_case, b_bottle = sim.from_ref((0.8, 0.0))[0], sim.from_ref((0.6, 0.1))[0]
    assert np.allclose(b_case - a_case, (-0.1, 0.0)) and np.allclose(b_bottle - a_bottle, (-0.1, 0.0))


def test_no_stance_counts_as_failure():
    from ws3_gen import summarize

    rows = [
        {"mode": "D1", "trial": 0, "outcome": "no_stance", "cause": "no_stance", "verdict": "no_attach",
         "verdict_no_line": "no_attach", "xy_ref": [0.75, 0]},
        {"mode": "D1", "trial": 1, "outcome": "done", "cause": "ok", "verdict": "ok", "verdict_no_line": "ok",
         "xy_ref": [0.4, 0]},
    ]  # fmt: skip
    s = summarize(rows)["D1"]
    assert s["n"] == 2 and s["ok"] == 1 and s["ok_no_line"] == 1 and s["causes"]["no_stance"] == 1


@pytest.mark.parametrize("deg", [-30.0, 30.0])
def test_checker_and_sim_agree_on_turned_stance(deg):
    # robot settled slightly off the reference root, as in the sim
    sim = _sim_stub(root=(REF_ROOT[0] + 0.004, REF_ROOT[1] - 0.003, REF_ROOT[2] + np.radians(0.5)))
    st = (REF_ROOT[0] + 0.05, REF_ROOT[1] + 0.08, REF_ROOT[2] + np.radians(deg))
    sim.stance = st
    x0, x1, _, _ = case_rect_ref()
    for pose in [(0.6, 0.1, 0.2), ((x0 + x1) / 2, REF_ROOT[1], 0.0)]:  # bottle, case
        xy, dyaw = sim.from_ref(pose[:2])
        got = _relative_to_root(sim.root_pose2d(), (xy[0], xy[1], pose[2] + dyaw))  # what the sim robot sees
        want = _relative_to_root(REF_ROOT, seen_from(st, pose))  # what the checker used
        assert np.allclose(got, want, atol=1e-9)


def test_run_uses_the_checked_source():
    from ws3_gen import pick_source

    srcs = [SimpleNamespace(name="demo_0"), SimpleNamespace(name="demo_7")]
    fns = SimpleNamespace(select=lambda *a: pytest.fail("select must not run with a stance row"))
    assert pick_source({"stance": [0.1, 0.0, 0.0], "source": "demo_7"}, srcs, fns, None, None) == 1
    fns_ws3 = SimpleNamespace(select=lambda srcs, bottle, rng: 0)
    assert pick_source(None, srcs, fns_ws3, None, None) == 0  # no --stances: WS3's selection


# ---- Task 3b/3d: leg clearance, settle-pose clearance


def test_footprint_box_covers_the_toes(ik):
    from g1_ik import DEFAULT_Q29
    from sonic_roundtrip_audit import BODY_NAMES

    pin = ik._pin
    full = pin.buildModelFromUrdf(str(URDF))
    geom = pin.buildGeomFromUrdf(full, str(URDF), pin.GeometryType.COLLISION, package_dirs=[str(URDF.parent)])
    data, gd = full.createData(), pin.GeometryData(geom)
    q = pin.neutral(full)
    for i, n in enumerate(BODY_NAMES):
        q[full.joints[full.getJointId(n)].idx_q] = DEFAULT_Q29[i]
    pin.forwardKinematics(full, data, q)
    pin.updateGeometryPlacements(full, data, geom, gd)
    front = max(m.translation[0] + getattr(g.geometry, "radius", 0.0)
                for g, m in zip(geom.geometryObjects, gd.oMg, strict=True)
                if any(k in g.name for k in ("hip", "knee", "ankle")))  # fmt: skip
    assert front <= FOOT_BOX[1]


def test_reach_starts_from_the_default_pose(ik, source, monkeypatch):
    from g1_ik import DEFAULT_Q29

    seen = []
    orig = ik.solve
    monkeypatch.setattr(ik, "solve", lambda t, q, **kw: (seen.append(np.array(q)), orig(t, q, **kw))[1])
    reach(_plan_at(source, source.bottle[0][0, 3], ik=ik), ik, REACH_STRIDE)
    r0, _ = start_wrists(ik)
    assert np.allclose(seen[0], DEFAULT_Q29) and np.allclose(r0, PELVIS_TF @ ik.fk(DEFAULT_Q29)["right"])


def test_points_clear_flags_a_point_inside_the_case():
    x0, x1, y0, y1 = case_rect_ref()
    inside = np.array([[(x0 + x1) / 2 - REF_ROOT[0], (y0 + y1) / 2 - REF_ROOT[1], 0.0]])  # pelvis frame, low
    above = inside + [0.0, 0.0, 0.5]  # over the case top
    assert not points_clear(inside, tuple(REF_ROOT)) and points_clear(above, tuple(REF_ROOT))
    assert points_clear(np.zeros((1, 3)), tuple(REF_ROOT))  # at the pelvis, behind the near face


def test_settle_pose_clears_the_case_at_ws3_distance(ik):
    from g1_ik import DEFAULT_Q29
    from ws4_stance import arm_points

    assert points_clear(arm_points(ik)(DEFAULT_Q29), tuple(REF_ROOT))  # WS3's own stance (gap 0.20)
    # 10 cm closer and 24 cm to the side: the right hand (0.233 m ahead, 0.241 m right, below the top) is in front of
    # the case (straight on, the hands pass beside its 0.35 m width)
    closer = (REF_ROOT[0] + 0.10, REF_ROOT[1] + 0.24, REF_ROOT[2])
    assert not points_clear(arm_points(ik)(DEFAULT_Q29), closer)


# ---- Task 4: paired comparison
def _row(trial, cause):
    outcome = cause if cause in ("ik", "tracking", "no_stance") else "done"
    return {"trial": trial, "cause": cause, "outcome": outcome, "verdict": "ok" if cause == "ok" else "no_attach",
            "verdict_no_line": "ok" if cause == "ok" else "no_attach", "xy_ref": [0.3 + 0.01 * trial, 0.0],
            "yaw_deg": 1.0}  # fmt: skip


def test_paired_counts_every_trial():
    from ws4_stance import paired

    ws3 = [_row(t, "ik") for t in range(10)]
    ws4 = [_row(t, "ok") for t in range(8)] + [_row(8, "no_stance"), _row(9, "ik")]
    p = paired(ws3, ws4, trials=range(10))
    assert (p["n"], p["both_ok"], p["ws4_only"], p["ws3_only"], p["neither"]) == (10, 0, 8, 0, 2)
    assert p["p_exact"] == pytest.approx(2 / 2**8)


def test_paired_refuses_a_missing_trial():
    from ws4_stance import paired

    with pytest.raises(ValueError):
        paired([_row(0, "ok"), _row(1, "ok")], [_row(0, "ok")], trials=[0, 1])


def test_paired_refuses_a_moved_placement():
    from ws4_stance import paired

    a, b = _row(0, "ok"), _row(0, "ok")
    b["xy_ref"] = [b["xy_ref"][0] + 0.01, b["xy_ref"][1]]
    with pytest.raises(ValueError):
        paired([a], [b], trials=[0])


def test_paired_no_line_metric_counts_far_attach_as_ok():
    from ws4_stance import paired

    far = _row(0, "grasp")
    far.update(verdict="far_attach", verdict_no_line="ok")
    p = paired([_row(0, "ik")], [far], trials=[0], metric="no_line")
    assert p["ws4_only"] == 1 and paired([_row(0, "ik")], [far], trials=[0])["neither"] == 1


# ---- review regressions: the real camera mount, placement mismatch refusal
def test_real_head_camera_mount_and_projection(ik):
    from g1_ik import DEFAULT_Q29
    from ws4_stance import HEAD_CAMERA, head_camera_pose

    t = head_camera_pose(ik, DEFAULT_Q29, PELVIS_TF)
    assert np.allclose(t[:3, 3], (0.063, 0.010, 1.241), atol=2e-3)  # torso_link @ the d435i_head.json mount
    fwd = t[:3, 0]  # Isaac "world" camera convention: +x is the optical axis
    assert np.degrees(np.arcsin(-fwd[2])) == pytest.approx(47.6, abs=0.3)  # pitched down, not up
    inv = np.linalg.inv(t)

    def uv(p):
        x, y, z = (inv @ np.r_[p, 1.0])[:3]
        return HEAD_CAMERA["cx"] - HEAD_CAMERA["fx"] * y / x, HEAD_CAMERA["cy"] - HEAD_CAMERA["fy"] * z / x

    ahead = lambda d, z: (REF_ROOT[0] + d, REF_ROOT[1], z)  # noqa: E731
    assert np.allclose(uv(t[:3, 3] + fwd), (HEAD_CAMERA["cx"], HEAD_CAMERA["cy"]))  # the axis hits the centre
    assert np.allclose(uv(ahead(0.35, BOTTLE_Z)), (358, 235), atol=2)  # measured 2026-12-14
    assert np.allclose(uv(ahead(0.35, BOTTLE_Z + 0.0775)), (363, 149), atol=2)  # higher point -> smaller v
    assert uv(ahead(0.55, BOTTLE_Z + 0.0775))[1] < VIS_MARGIN_PX  # far bottle top leaves the image at the top
    assert in_fov(t, [ahead(0.35, BOTTLE_Z), ahead(0.35, BOTTLE_Z + 0.0775)])
    assert not in_fov(t, [ahead(0.55, BOTTLE_Z), ahead(0.55, BOTTLE_Z + 0.0775)])


def test_run_refuses_a_stances_row_with_another_placement():
    from ws3_gen import check_stance_row

    row = {"xy_ref": [0.4228, -0.1605], "yaw_deg": 4.109}
    check_stance_row(row, 0, 0.42281, -0.16049, np.radians(4.109))  # same after WS3's rounding: accepted
    with pytest.raises(ValueError):
        check_stance_row(row, 0, 0.4328, -0.1605, np.radians(4.109))  # moved 1 cm
    with pytest.raises(ValueError):
        check_stance_row(row, 0, 0.4228, -0.1605, np.radians(5.109))  # turned 1 deg
