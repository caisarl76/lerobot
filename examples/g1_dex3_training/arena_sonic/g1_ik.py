"""Upper-body IK for the G1 with the legs fixed (Pink + Pinocchio, no Isaac import).

Targets are `{side}_wrist_yaw_link` poses in the pelvis frame (AutoData's control frame). Controlled: both arms (14)
and the waist (3); legs and Dex3 stay where they are. Costs from Isaac Lab's G1_UPPER_BODY_IK_CONTROLLER_CFG:
wrist position 8.0, orientation 4.0; a posture task (cost 0.05) toward DEFAULT on shoulders + waist
stands in for its null-space posture task. Pink's configuration limits keep the URDF joint limits.
Isaac Lab's LM damping 75 (with gain 0.075) smooths one step per control tick; a solve iterated to convergence needs
far less: on 50 random reachable targets, damping 75 failed 45 in 200 iterations, 1e-3 failed 5, 1e-2 none (<= 15).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_roundtrip_audit import BODY_NAMES, DEFAULT  # noqa: E402  motor order

DEFAULT_Q29 = np.asarray(DEFAULT, dtype=np.float64).copy()
# WS4: arms tucked (shoulder pitch 0.3, elbow 0.9 on both arms): every hand, wrist and elbow frame <= 0.12 m ahead of
# the pelvis, so a case placed at a close stance does not appear on the hands (DEFAULT_Q29 reaches 0.233 m)
TUCK_Q29 = DEFAULT_Q29.copy()
TUCK_Q29[[15, 22]] = 0.3
TUCK_Q29[[18, 25]] = 0.9
SIDES = ("left", "right")
LM_DAMPING = 0.01
STREAM_TOL = (0.001, 0.01)  # m, rad: where a streamed solve stops iterating
STREAM_POSTURE_COST = 0.05
POSTURE_JOINTS = tuple(f"{s}_shoulder_{a}_joint" for s in SIDES for a in ("pitch", "roll", "yaw")) + tuple(
    f"waist_{a}_joint" for a in ("yaw", "roll", "pitch")
)


def _quat_xyzw_to_rot(q):
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def env_pose_to_pelvis(pos, quat_xyzw, pelvis_pos, pelvis_quat_wxyz) -> np.ndarray:
    """An env-origin-relative pose (AutoData: position + quaternion xyzw) as a 4x4 transform in the pelvis frame."""
    w, x, y, z = pelvis_quat_wxyz
    rp = _quat_xyzw_to_rot([x, y, z, w])
    tf = np.eye(4)
    tf[:3, :3] = rp.T @ _quat_xyzw_to_rot(quat_xyzw)
    tf[:3, 3] = rp.T @ (np.asarray(pos, dtype=np.float64) - np.asarray(pelvis_pos, dtype=np.float64))
    return tf


class G1IK:
    def __init__(self, urdf: Path):
        import pinocchio as pin

        self._pin = pin
        full = pin.buildModelFromUrdf(str(urdf))  # fixed base: frames are in the pelvis frame
        keep = set(BODY_NAMES[12:])  # waist + arms
        lock = [full.getJointId(n) for n in full.names[1:] if n not in keep]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        names = list(self.model.names[1:])
        self._idx = np.array([self.model.joints[self.model.getJointId(n)].idx_q for n in BODY_NAMES[12:]])
        if len(names) != 17:
            raise ValueError(f"expected 17 upper-body joints, got {names}")
        self.lower, self.upper = np.full(29, -np.inf), np.full(29, np.inf)
        self.lower[12:] = self.model.lowerPositionLimit[self._idx]
        self.upper[12:] = self.model.upperPositionLimit[self._idx]
        self._posture_mask = np.array([n in POSTURE_JOINTS for n in names])
        self._wrist = {s: self.model.getFrameId(f"{s}_wrist_yaw_link") for s in SIDES}
        self._palm = {
            s: [self.model.getFrameId(f"{s}_hand_{f}_0_link") for f in ("index", "middle")] for s in SIDES
        }

    def _red(self, q29):
        q = np.zeros(self.model.nq)
        q[self._idx] = np.asarray(q29, dtype=np.float64)[12:]
        return q

    def _full(self, q_red, q_init):
        q = np.asarray(q_init, dtype=np.float64).copy()
        q[12:] = q_red[self._idx]
        return q

    def fk(self, q_motor29) -> dict:
        pin = self._pin
        pin.framesForwardKinematics(self.model, self.data, self._red(q_motor29))
        out = {s: self.data.oMf[self._wrist[s]].homogeneous.copy() for s in SIDES}
        for s in SIDES:
            out[f"{s}_palm"] = np.mean([self.data.oMf[f].translation for f in self._palm[s]], axis=0)
        return out

    def frame(self, q_motor29, name: str) -> np.ndarray:
        """4x4 pose of a URDF frame (e.g. torso_link) in the pelvis frame."""
        pin = self._pin
        pin.framesForwardKinematics(self.model, self.data, self._red(q_motor29))
        return self.data.oMf[self.model.getFrameId(name)].homogeneous.copy()

    def _errors(self, tf, targets):
        pos = rot = 0.0
        for s, tgt in targets.items():
            pos = max(pos, float(np.linalg.norm(tf[s][:3, 3] - tgt[:3, 3])))
            r = tf[s][:3, :3].T @ tgt[:3, :3]
            rot = max(rot, float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
        return pos, rot

    def solve(self, targets, q_init_motor29, max_iters=200, pos_tol=0.005, rot_tol_rad=0.05, stream=False):
        """stream (one solve per control tick, WS3): the posture task pulls every joint toward q_init instead of
        DEFAULT (no jump between redundant solutions), and the loop iterates down to STREAM_TOL before it stops (no
        5 mm dead band that repeats q_init); success is still pos_tol / rot_tol_rad."""
        import pink
        from pink.tasks import FrameTask, PostureTask

        pin = self._pin
        config = pink.Configuration(self.model, self.data, self._red(q_init_motor29))
        tasks = []
        for s, tgt in targets.items():
            t = FrameTask(
                f"{s}_wrist_yaw_link", position_cost=8.0, orientation_cost=4.0, lm_damping=LM_DAMPING
            )
            t.set_target(pin.SE3(tgt[:3, :3], tgt[:3, 3]))
            tasks.append(t)
        if stream:
            posture = PostureTask(cost=STREAM_POSTURE_COST)
            posture.set_target(self._red(q_init_motor29))
        else:
            posture = PostureTask(cost=np.where(self._posture_mask, 0.05, 0.0))
            posture.set_target(self._red(DEFAULT_Q29))
        stop_pos, stop_rot = STREAM_TOL if stream else (pos_tol, rot_tol_rad)
        tasks.append(posture)
        info = {"iters": 0}
        for it in range(1, max_iters + 1):
            tf = self.fk(self._full(config.q, q_init_motor29))
            info["pos_err"], info["rot_err"] = self._errors(tf, targets)
            info["iters"] = it - 1
            if info["pos_err"] <= stop_pos and info["rot_err"] <= stop_rot:
                return self._full(config.q, q_init_motor29), info
            v = pink.solve_ik(config, tasks, dt=0.1, solver="daqp", safety_break=False)
            config.integrate_inplace(v, 0.1)
        tf = self.fk(self._full(config.q, q_init_motor29))
        info["pos_err"], info["rot_err"] = self._errors(tf, targets)
        info["iters"] = max_iters
        ok = info["pos_err"] <= pos_tol and info["rot_err"] <= rot_tol_rad
        return (self._full(config.q, q_init_motor29) if ok else None), info
