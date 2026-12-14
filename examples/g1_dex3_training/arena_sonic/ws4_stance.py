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
from ws3_core import CASE_TOP_REF

GAP_MIN_M, GAP_MAX_M = 0.05, GAP_M  # torso front to the case's near edge
TORSO_FRONT_M = (
    0.08  # torso front ahead of the pelvis (place_case: near edge GAP_M + 8 cm in front of the root)
)
FOOT_BOX = (-0.15, 0.08, -0.22, 0.22)  # body footprint (x0, x1, y0, y1) in the stance frame
N_CAND = 64
Y_SPREAD_M = 0.20
YAW_NOISE_DEG, YAW_MAX_DEG = 10.0, 30.0
VIS_MARGIN_PX = 20
PELVIS_Z = 0.7674  # settled pelvis height at the placement (WS3 D1 logs)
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
    """The FOOT_BOX at the stance keeps >= GAP_MIN_M from the case footprint."""
    box, rect = _box_corners(stance), _rect_corners(case_rect_ref())
    if _overlap(box, rect):
        return False
    d = min(
        _seg_dist(p, q[i], q[(i + 1) % 4]) for p, q in ((p, rect) for p in box) for i in range(4)
    )  # box corners to the rect edges
    d = min(d, min(_seg_dist(p, box[i], box[(i + 1) % 4]) for p in rect for i in range(4)))
    return d >= GAP_MIN_M - 1e-12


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
