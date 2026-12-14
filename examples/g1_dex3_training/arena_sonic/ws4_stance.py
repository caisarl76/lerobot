"""WS4: stance sampling and feasibility checks for the G1 at the handover case (MoMaGen's base-pose sampling, ported).

Frames: the reference world is WS3's xy_ref frame (the case is fixed in it; the reference robot stands at REF_ROOT).
A stance is (x, y, yaw) of the pelvis in the reference world. The Isaac run applies a stance by placing the case and
the bottle relative to it (handover_trials.Sim.stance), so the checker works in the reference robot's view:
`seen_from(stance, pose)` is where a reference-world pose appears to the robot at REF_ROOT if it stood at `stance`.
The camera check is camera FOV inclusion only (no occlusion).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from handover_trials import GAP_M, REF_ROOT
from ws3_core import CASE_TOP_REF, build_plan_tucked, planar, sample_placement
from ws3_exec import MAX_DQ

GAP_MIN_M, GAP_MAX_M = 0.05, GAP_M  # torso front to the case's near edge
TORSO_FRONT_M = (
    0.08  # torso front ahead of the pelvis (place_case: near edge GAP_M + 8 cm in front of the root)
)
FOOT_BOX = (
    -0.15,
    0.13,
    -0.22,
    0.22,
)  # body footprint (x0, x1, y0, y1), stance frame; front = toe spheres (0.124)
FOOT_CLEAR_M = 0.02  # footprint_clear: the box keeps this from the case
N_CAND = 64
Y_SPREAD_M = 0.20
YAW_NOISE_DEG, YAW_MAX_DEG = 10.0, 30.0
VIS_MARGIN_PX = 20
PELVIS_Z = 0.7674  # settled pelvis height at the placement (WS3 D1 logs)
TABLE_TOP_Z, BOTTLE_H = 0.845, 0.155  # isaac_scene.TABLE_TOP_Z (CASE_TOP_Z default), BOTTLE_H
BOTTLE_Z = TABLE_TOP_Z + BOTTLE_H / 2  # bottle centre (the pose WS3's plans transform against)
N_IK, REACH_STRIDE = 8, 5
VIA_Z = TABLE_TOP_Z + 0.15  # approach waypoint (wrist) above the case top; fingers hang below the wrist
CASE_MARGIN_M = 0.03  # case_clear: frames below the top + this stay this far outside the footprint
# the reference robot's pelvis (the frame the run solves in: WS3 fixes the placement pelvis)
PELVIS_TF = planar(
    np.r_[REF_ROOT[0], REF_ROOT[1], PELVIS_Z, 0.0, 0.0, np.sin(REF_ROOT[2] / 2), np.cos(REF_ROOT[2] / 2)]
)
HEAD_CAMERA = json.loads((Path(__file__).parent.parent / "cameras" / "d435i_head.json").read_text())


def case_rect_ref() -> tuple[float, float, float, float]:
    """Case footprint (x0, x1, y0, y1) in the reference world (= the case top WS3 samples on)."""
    return tuple(float(v) for v in CASE_TOP_REF)


def _tf(x, y, yaw) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def seen_from(stance, pose_xyyaw, ref=REF_ROOT) -> np.ndarray:
    """(x, y, yaw) of a reference-world pose as the robot at `ref` sees it when it stands at `stance`:
    T_ref @ inv(T_stance) @ T_pose; the yaw is yaw + ref_yaw - stance_yaw."""
    m = _tf(*ref) @ np.linalg.inv(_tf(*stance)) @ _tf(*pose_xyyaw)
    return np.array([m[0, 2], m[1, 2], pose_xyyaw[2] + ref[2] - stance[2]])


def candidates(rng: np.random.Generator, bottle_xy) -> np.ndarray:
    """N_CAND stances (x, y, yaw) on the band in front of the near edge, facing the bottle (+- noise, clipped)."""
    edge = case_rect_ref()[0]
    x = edge - TORSO_FRONT_M - rng.uniform(GAP_MIN_M, GAP_MAX_M, N_CAND)
    y = bottle_xy[1] + rng.uniform(-Y_SPREAD_M, Y_SPREAD_M, N_CAND)
    yaw = np.arctan2(bottle_xy[1] - y, bottle_xy[0] - x) + np.radians(
        rng.uniform(-YAW_NOISE_DEG, YAW_NOISE_DEG, N_CAND)
    )
    lim = np.radians(YAW_MAX_DEG)
    return np.stack([x, y, np.clip(yaw, -lim, lim)], axis=1)


def _box_corners(stance) -> np.ndarray:
    x0, x1, y0, y1 = FOOT_BOX
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], np.float64)
    return (_tf(*stance) @ pts.T).T[:, :2]


def _rect_corners(r) -> np.ndarray:
    x0, x1, y0, y1 = r
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _overlap(pa, pb) -> bool:
    """Separating-axis test for two convex quads."""
    for poly in (pa, pb):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]])
            a, b = pa @ n, pb @ n
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def footprint_clear(stance) -> bool:
    """The FOOT_BOX at the stance keeps >= FOOT_CLEAR_M from the case footprint."""
    box, rect = _box_corners(stance), _rect_corners(case_rect_ref())
    if _overlap(box, rect):
        return False
    d = min(
        _seg_dist(p, q[i], q[(i + 1) % 4]) for p, q in ((p, rect) for p in box) for i in range(4)
    )  # box corners to the rect edges
    d = min(d, min(_seg_dist(p, box[i], box[(i + 1) % 4]) for p in rect for i in range(4)))
    return d >= FOOT_CLEAR_M - 1e-12


def rank(stances, bottle_xy, sources) -> np.ndarray:
    """Candidate indices, best first: the bottle seen from the stance closest to a source demo's bottle."""
    src = np.array([s.xy_ref for s in sources], np.float64)
    score = [
        np.linalg.norm(src - seen_from(st, (bottle_xy[0], bottle_xy[1], 0.0))[:2], axis=1).min()
        for st in stances
    ]
    return np.argsort(score, kind="stable")


def in_fov(T_cam_world, points_world) -> bool:  # noqa: N803
    """Camera FOV inclusion (no occlusion): every point ahead of the camera (x > 0.05 m, Isaac's "world" camera
    convention: +x forward, +z up) and >= VIS_MARGIN_PX inside the image."""
    c = HEAD_CAMERA
    inv = np.linalg.inv(np.asarray(T_cam_world, np.float64))
    for p in points_world:
        x, y, z = (inv @ np.r_[np.asarray(p, np.float64), 1.0])[:3]
        if x <= 0.05:
            return False
        u, v = c["cx"] - c["fx"] * y / x, c["cy"] - c["fy"] * z / x
        m = VIS_MARGIN_PX
        if not (m <= u <= c["width"] - m and m <= v <= c["height"] - m):
            return False
    return True


def head_camera_pose(ik, q29, pelvis_tf) -> np.ndarray:
    """World pose of the head camera: pelvis @ torso_link(q) @ the JSON mount."""
    w, x, y, z = HEAD_CAMERA["rot_wxyz"]
    mount = np.eye(4)
    mount[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    mount[:3, 3] = HEAD_CAMERA["pos"]
    return np.asarray(pelvis_tf) @ ik.frame(q29, "torso_link") @ mount


# ---- reach, chooser, stances file (Task 2)
def start_wrists(ik) -> tuple[np.ndarray, np.ndarray]:
    """World wrist poses the plan starts from: fk(TUCK_Q29) at the reference pelvis (a --stances run settles on
    TUCK_Q29; WS3's run measures them at placement)."""
    from g1_ik import TUCK_Q29

    f = ik.fk(TUCK_Q29)
    return PELVIS_TF @ f["right"], PELVIS_TF @ f["left"]


def reach_rows(plan, stride: int, end: int | None = None) -> list[int]:
    """Plan rows 0..end (default lift_end) every `stride`, always with pre, close - 1, close, lift_end and end."""
    end = plan.lift_end if end is None else end
    rows = set(range(0, end + 1, stride)) | {plan.pre, plan.close - 1, plan.close, plan.lift_end, end}
    return sorted(r for r in rows if 0 <= r <= end)


def reach(plan, ik, stride: int, end: int | None = None) -> tuple[bool, dict, int | None]:
    """Streamed IK from TUCK_Q29 (the executor's q0 in a --stances run) over reach_rows (both wrists, reference pelvis frame). Every solve must succeed
    (5 mm / 0.05 rad); at stride 1 a joint step above MAX_DQ also fails (the executor counts it as an IK miss).
    Returns (ok, {row: q29} of the solved rows, first failing row). Open loop: no palm or height corrections, no
    SONIC tracking."""
    from g1_ik import TUCK_Q29

    inv = np.linalg.inv(PELVIS_TF)
    q, qs = TUCK_Q29.copy(), {}
    for row in reach_rows(plan, stride, end):
        new, _ = ik.solve({"right": inv @ plan.right[row], "left": inv @ plan.left[row]}, q, stream=True)
        if new is None or (stride == 1 and np.abs(new - q).max() > MAX_DQ):
            return False, qs, row
        q = qs[row] = np.asarray(new, np.float64)
    return True, qs, None


def arm_points(ik):
    """q29 -> (N, 3) hand, wrist and elbow frame origins in the pelvis frame."""
    ids = [i for i, f in enumerate(ik.model.frames) if any(k in f.name for k in ("hand", "wrist", "elbow"))]

    def points(q29):
        ik._pin.framesForwardKinematics(ik.model, ik.data, ik._red(q29))
        return np.array([ik.data.oMf[i].translation for i in ids])

    return points


def case_clear(plan, qs, points_fn, stance) -> tuple[bool, int | None]:
    """Every solved row outside the replayed contact window [pre, lift_end]: arm frames below the case top +
    CASE_MARGIN_M stay CASE_MARGIN_M outside the case footprint (reference world, through the stance)."""
    x0, x1, y0, y1 = case_rect_ref()
    m = CASE_MARGIN_M
    back = _tf(*stance) @ np.linalg.inv(_tf(*REF_ROOT))  # the reference robot's view -> reference world
    for row in sorted(qs):
        if plan.pre <= row <= plan.lift_end:
            continue
        pts = np.asarray(points_fn(qs[row]), np.float64)
        p = (PELVIS_TF @ np.c_[pts, np.ones(len(pts))].T).T
        low = p[:, 2] < TABLE_TOP_Z + m
        xy = (back @ np.c_[p[:, :2], np.ones(len(p))].T).T[:, :2]
        hit = low & (xy[:, 0] > x0 - m) & (xy[:, 0] < x1 + m) & (xy[:, 1] > y0 - m) & (xy[:, 1] < y1 + m)
        if hit.any():
            return False, row
    return True, None


def bottle_pose_seen(stance, bottle_xy, bottle_yaw) -> np.ndarray:
    """4x4 bottle pose (centre at BOTTLE_Z) as the reference robot sees it from `stance` (position and yaw)."""
    x, y, yaw = seen_from(stance, (bottle_xy[0], bottle_xy[1], bottle_yaw))
    m = np.eye(4)
    m[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    m[:3, 3] = [x, y, BOTTLE_Z]
    return m


def choose(bottle_xy, bottle_yaw, srcs, fns, ik, rng) -> dict:
    """Candidates -> footprint -> rank -> for the first N_IK: source, plan, reach (stride REACH_STRIDE), camera FOV at
    the pre-grasp solution, case clearance, reach (stride 1). The plan is build_plan_tucked (approach over the near
    edge); IK runs to the plan's last row. The first candidate passing all is the stance. A failed placement keeps
    the reason of the best-ranked candidate; the search covered N_CAND candidates and N_IK reach tries."""
    cands = candidates(rng, bottle_xy)
    clear = cands[[footprint_clear(c) for c in cands]]
    out = {"stance": None, "source": None, "reason": "no_clear", "n_clear": len(clear), "n_tried": 0,
           "fail_row": None}  # fmt: skip
    if not len(clear):
        return out
    r0, l0 = start_wrists(ik)
    pts = arm_points(ik)
    for n, i in enumerate(rank(clear, bottle_xy, srcs)[:N_IK]):
        st = clear[i]
        bottle = bottle_pose_seen(st, bottle_xy, bottle_yaw)
        k = fns.select(srcs, bottle, rng)
        plan = build_plan_tucked(srcs[k], bottle, r0, l0, fns, root=PELVIS_TF, via_z=VIA_Z)
        last = len(plan.right) - 1
        ok, qs, row = reach(plan, ik, REACH_STRIDE, end=last)
        reason = None if ok else "no_reach"
        if reason is None:
            top = bottle[:3, 3] + [0.0, 0.0, BOTTLE_H / 2]
            if not in_fov(head_camera_pose(ik, qs[plan.pre], PELVIS_TF), [bottle[:3, 3], top]):
                reason = "not_in_fov"
        if reason is None:
            ok, row = case_clear(plan, qs, pts, st)
            reason = None if ok else "case_hit"
        if reason is None:
            ok, _, row = reach(plan, ik, 1, end=last)
            reason = None if ok else "no_reach_stride1"
        out["n_tried"] = n + 1
        if reason is None:
            out.update(
                stance=[round(float(v), 5) for v in st], source=srcs[k].name, reason="ok", fail_row=None
            )
            return out
        if n == 0:
            out.update(reason=reason, fail_row=row)
    return out


def write_stances(srcs, out: Path, seed: int, trials, choose_fn) -> None:
    """One row per trial: WS3's D1 placement (rng [seed, trial], as ws3_gen run) and the stance chosen with a
    separate rng [seed, trial, 1]."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for t in trials:
            x, y, yaw = sample_placement(np.random.default_rng([seed, t]), srcs, "D1")
            res = choose_fn((x, y), yaw, np.random.default_rng([seed, t, 1]))
            row = {
                "trial": t,
                "xy_ref": [round(x, 4), round(y, 4)],
                "yaw_deg": round(float(np.degrees(yaw)), 3),
                **res,
            }
            f.write(json.dumps(row) + "\n")
            print(f"[ws4] {json.dumps(row)}", flush=True)


def main(argv=None) -> None:
    import argparse
    import os
    from collections import Counter

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("stances")
    a.add_argument("sources")
    a.add_argument("out")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--trials", type=int, default=50)
    args = p.parse_args(argv)
    if args.cmd == "stances":
        from g1_ik import G1IK
        from ws3_core import autodata_fns, load_sources

        ik = G1IK(
            Path(os.environ.get("GEAR_ROOT", "/gear"))
            / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf"
        )
        srcs, fns = load_sources(Path(args.sources)), autodata_fns()
        write_stances(srcs, Path(args.out), args.seed, range(args.trials),
                      lambda xy, yaw, rng: choose(xy, yaw, srcs, fns, ik, rng))  # fmt: skip
        rows = [json.loads(line) for line in Path(args.out).read_text().splitlines()]
        acc = sum(r["stance"] is not None for r in rows)
        print(f"[ws4] stance coverage {acc}/{len(rows)}; reasons {dict(Counter(r['reason'] for r in rows))}")


if __name__ == "__main__":
    main()
