"""Grasp verdict metrics on logged arrays (numpy only), so a trial's verdict can be recomputed from its log alone."""

import numpy as np


def lift_tick(obj_low_z, support_z, from_tick, deadline_ticks, target_m=0.10, tol_m=0.01):
    """First tick >= from_tick where the object's lowest point is >= target_m - tol_m above the support, if it comes
    within deadline_ticks of from_tick; None = lift_shortfall."""
    z = np.asarray(obj_low_z, dtype=np.float64)[from_tick : from_tick + deadline_ticks + 1] - support_z
    hit = np.flatnonzero(z >= target_m - tol_m)
    return int(from_tick + hit[0]) if len(hit) else None


def _rot_xyzw(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)  # fmt: skip


def palm_slip_m(obj_pos, palm_pos, palm_quat_xyzw, t0, t1):
    """max over t0..t1 of |p_rel(t) - p_rel(t0)|, p_rel = object centre in the palm frame (any direction)."""
    s = slice(t0, t1 + 1)
    d = np.asarray(obj_pos, dtype=np.float64)[s] - np.asarray(palm_pos, dtype=np.float64)[s]
    p_rel = np.einsum("tji,tj->ti", _rot_xyzw(np.asarray(palm_quat_xyzw, dtype=np.float64)[s]), d)  # R^T d
    return float(np.linalg.norm(p_rel - p_rel[0], axis=1).max())
