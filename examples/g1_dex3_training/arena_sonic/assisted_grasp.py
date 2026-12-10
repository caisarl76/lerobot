"""Assisted grasp (WS2, user decision 2026-12-04; the physical grasp is caisarl76/lerobot#66), as MoMaGen's
`"grasping_mode": "assisted"`: while a hand holds the object, the object is welded to that hand's wrist_yaw_link
(the link that carries the Dex3 palm).

Attach: the hand's HoldDetector reports `touching` (a thumb link and an index/middle link each push above 0.5 N for
10 ticks): two-finger contact, never proximity alone; after a release that hand attaches again only once its touching
has ended (the opening fingers still push for a few ticks). Release: the hand's sent index/middle closure falls 3 % below
its maximum since the attach (hold_check.py's handover-release rule, on the sent command).

Weld = kinematic attach: after every control step the object's root pose is written as the wrist pose times the
wrist-to-object transform captured at the attach, and its velocity as the wrist's rigid-body velocity at the object.
Isaac Sim's SurfaceGripper was not used: on attach it moves the object along its ray by the hit distance (here the
palm point to the bottle surface, ~2.3 cm) and its ray can latch onto a finger link. Cost: the object's weight does
not load the arm, and between two writes (4 physics substeps) the object moves freely.
"""

from __future__ import annotations

import numpy as np

CLOSURE_COLS = (
    (3, 4, 5, 6),
    (10, 11, 12, 13),
)  # index/middle of (left, right): dataset order and Dex3 slots alike
RELEASE_FRAC = 0.97
ATTACH_FRAC = 0.5  # plan: closure at least 50 % of the way from open (0) to its max so far


def closure(hands: np.ndarray, side: int) -> np.ndarray:
    """Mean |index/middle| target of `side` (0 left, 1 right) per row of 14 sent hand targets."""
    return np.abs(np.asarray(hands, np.float64)[..., CLOSURE_COLS[side]]).mean(-1)


def release_row(hands_rows: np.ndarray, side: int, attach_row: int) -> int | None:
    """First row at or after `attach_row` where the closure falls below RELEASE_FRAC x its max since the attach."""
    c = closure(np.asarray(hands_rows)[attach_row:], side)
    below = np.flatnonzero(c < RELEASE_FRAC * np.maximum.accumulate(c))
    return attach_row + int(below[0]) if len(below) else None


def _rot(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def _quat_xyzw(r):
    w = np.sqrt(max(1e-12, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    q = np.array(
        [(r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w), w]
    )
    if w < 1e-3:  # near 180 deg: fall back to the largest diagonal
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(1e-12, 1 + r[i, i] - r[j, j] - r[k, k])) * 2
        q = np.zeros(4)
        q[i], q[j], q[k], q[3] = (
            s / 4,
            (r[j, i] + r[i, j]) / s,
            (r[k, i] + r[i, k]) / s,
            (r[k, j] - r[j, k]) / s,
        )
    return q / np.linalg.norm(q)


class AssistedGrasp:
    """Per-hand weld of one rigid object to the wrist_yaw_link (one env)."""

    def __init__(self, env, obj_name: str = "bottle"):
        self.u = env.unwrapped
        self.robot, self.obj = self.u.scene["robot"], self.u.scene[obj_name]
        bn = list(self.robot.body_names)
        self.wrist_ids = [bn.index(f"{s}_wrist_yaw_link") for s in ("left", "right")]
        self.reset()

    def reset(self) -> None:
        self._release()
        self.blocked = [False, False]  # per hand: released, still touching
        self.cmax = [0.0, 0.0]  # per hand: max closure sent so far (the attach needs >= ATTACH_FRAC of it)

    def _release(self) -> None:
        self.attached_side: int | None = None
        self.rel = None  # (R_wo, p_wo): object pose in the wrist frame at the attach
        self.peak = 0.0

    def attached(self, side: int) -> bool:
        return self.attached_side == side

    def _np(self, x):
        import warp as wp

        return wp.to_torch(x)[0].cpu().double().numpy()

    def _wrist(self, side):
        i = self.wrist_ids[side]
        d = self.robot.data
        return (self._np(d.body_link_pos_w)[i], _rot(self._np(d.body_link_quat_w)[i]),
                self._np(d.body_link_lin_vel_w)[i], self._np(d.body_link_ang_vel_w)[i])  # fmt: skip

    def decide(self, touching: list[bool], hands_sent: np.ndarray) -> None:
        """Attach / release from this tick's touching flags (left, right) and the 14 hand targets sent."""
        self.blocked = [b and t for b, t in zip(self.blocked, touching, strict=True)]
        cs = [float(closure(hands_sent, s)) for s in (0, 1)]
        self.cmax = [max(m, c) for m, c in zip(self.cmax, cs, strict=True)]
        if self.attached_side is None:
            for side in (1, 0):  # right first: the bottle tasks are right-handed unless only the left touches
                closing = cs[side] > 0 and cs[side] >= ATTACH_FRAC * self.cmax[side]
                if touching[side] and closing and not self.blocked[side]:
                    p, r, _, _ = self._wrist(side)
                    op, oq = self._np(self.obj.data.root_link_pos_w), self._np(self.obj.data.root_link_quat_w)
                    self.attached_side, self.rel = side, (r.T @ _rot(oq), r.T @ (op - p))
                    self.peak = float(closure(hands_sent, side))
                    return
            return
        c = float(closure(hands_sent, self.attached_side))
        self.peak = max(self.peak, c)
        if c < RELEASE_FRAC * self.peak:
            self.blocked[self.attached_side] = True
            self._release()

    def apply(self) -> None:
        """Write the welded object's pose and velocity (after env.step)."""
        import torch

        if self.attached_side is None:
            return
        p, r, v, w = self._wrist(self.attached_side)
        r_wo, p_wo = self.rel
        op = p + r @ p_wo
        dev = self.u.device
        pose = torch.tensor([[*op, *_quat_xyzw(r @ r_wo)]], dtype=torch.float32, device=dev)
        vel = torch.tensor([[*(v + np.cross(w, op - p)), *w]], dtype=torch.float32, device=dev)
        self.obj.write_root_pose_to_sim(pose)
        self.obj.write_root_velocity_to_sim(vel)
