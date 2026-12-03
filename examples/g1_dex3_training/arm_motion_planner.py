"""Table-safe arm motion planner for the G1 (mink): request types, MuJoCo scene and request validation.

The numpy-only part (types, state_problems) imports without mujoco, so the PC2 streamer can build requests. Scene and
validate import mujoco and the sonic_* audit modules when they run.

Frames: the take-over frame is fixed at the POSE switch (origin on the floor under the pelvis, x forward along the
pelvis yaw then, z up). The table is fixed in it; the robot model turns when the base yaw drifts. Motor order: body_q
legs 0:12, waist 12:15, arms 15:29. Hands: 14 values in sonic_targets.ACTION_NAMES[14:] order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sonic_targets import ACTION_NAMES, NOMINAL_BODY

TORSO_FRONT_X = 0.08  # torso mesh max x, pelvis frame (same as sonic_table_startup.TORSO_FRONT_X)
BODY_PENETRATION = 0.02  # a start or goal deeper than this into the body is refused
LIMIT_TOL = 0.02  # a measured joint may sit this far past its limit (encoder noise at the stop)


@dataclass
class TableBox:
    """Box in the take-over frame, metres: near edge x, top height z, lateral offset y, width (y), depth (x), thickness."""

    near_x: float
    top_z: float
    y: float = 0.0
    width: float = 1.6
    depth: float = 0.8
    thickness: float = 0.03

    @classmethod
    def from_gap(cls, gap: float, top_z: float = 0.80) -> TableBox:
        return cls(near_x=TORSO_FRONT_X + gap, top_z=top_z)


@dataclass
class Takeover:
    legs: np.ndarray  # 12 leg joints at the POSE switch
    yaw: float  # base yaw at the POSE switch, in degrees (same unit as yaw_deg)

    @classmethod
    def from_msg(cls, msg: dict) -> Takeover:
        return cls(np.asarray(msg["body_q"], float)[:12].copy(), yaw_deg(msg["base_quat"]))


@dataclass
class Limits:
    margin: float = 0.03
    start_min: float = 0.005
    body_min: float = 0.01
    v_max: float = 1.0
    a_max: float = 4.0
    max_age_s: float = 0.2
    max_tilt_deg: float = 3.0
    waist_tol: float = 0.1
    leg_tol: float = 0.15
    takeover_leg_tol: float = 0.1
    takeover_yaw_deg: float = 5.0
    hands_settled: float = 0.1
    wall_s: float = 2.0
    hold_s: float = 1.0
    hand_path_s: float = 1.0


@dataclass
class RobotState:
    body_q: np.ndarray  # 29, motor order
    hands_meas: np.ndarray  # 14, command order
    hands_cmd: np.ndarray  # 14, command order: the hand command now held
    base_quat: np.ndarray  # w, x, y, z
    age_s: float

    def __post_init__(self):
        self.body_q, self.hands_meas, self.hands_cmd, self.base_quat = (
            np.asarray(v, float) for v in (self.body_q, self.hands_meas, self.hands_cmd, self.base_quat)
        )

    @classmethod
    def from_msg(cls, msg: dict, hands_cmd, age_s: float) -> RobotState:
        """From a g1_debug-like dict. Measured left_hand_q / right_hand_q are already in command order:
        stream_backends.observation_state concatenates left_hand_q and right_hand_q[RIGHT_ORDER] (RIGHT_ORDER is the
        identity; not imported, it pulls in the streamer stack)."""
        meas = np.concatenate([np.asarray(msg["left_hand_q"], float), np.asarray(msg["right_hand_q"], float)])
        return cls(
            np.asarray(msg["body_q"], float), meas, np.asarray(hands_cmd, float), msg["base_quat"], age_s
        )


@dataclass
class PlanRequest:
    request_id: int
    kind: Literal["startup", "return", "descent", "hands"]
    state: RobotState
    goal: np.ndarray  # 14: arm joints for the arm kinds, hand targets for "hands"
    table: TableBox
    takeover: Takeover
    limits: Limits


class Refused(Exception):  # noqa: N818 - name fixed by the plan
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def tilt_deg(base_quat) -> float:
    w, x, y, z = np.asarray(base_quat, float) / np.linalg.norm(base_quat)
    return math.degrees(math.acos(float(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def yaw_deg(base_quat) -> float:
    w, x, y, z = np.asarray(base_quat, float) / np.linalg.norm(base_quat)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def table_problems(table: TableBox) -> list[str]:
    """Plausibility of a table box in metres in the take-over frame (catches cm or mm entered by mistake)."""
    vals = (table.near_x, table.top_z, table.y, table.width, table.depth, table.thickness)
    if not np.isfinite(vals).all():
        return ["table: not finite"]
    out = []
    if not (0.05 <= table.near_x <= 0.6 and 0.4 <= table.top_z <= 1.2 and abs(table.y) <= 1.0):
        out.append(
            f"table: near_x {table.near_x}, top_z {table.top_z}, y {table.y} are not metres in the take-over frame"
        )
    if min(table.width, table.depth, table.thickness) <= 0:
        out.append("table: width, depth and thickness must be positive")
    return out


def state_problems(state: RobotState, limits: Limits, takeover: Takeover) -> list[str]:
    shapes = (
        (state.body_q, (29,)),
        (state.hands_meas, (14,)),
        (state.hands_cmd, (14,)),
        (state.base_quat, (4,)),
        (takeover.legs, (12,)),
    )
    if any(np.shape(a) != shape for a, shape in shapes):
        return ["shape: expected body_q 29, hands 14 and 14, base_quat 4, take-over legs 12"]
    if not (all(np.isfinite(a).all() for a, _ in shapes) and np.isfinite(state.age_s + takeover.yaw)):
        return ["finite"]
    if not abs(np.linalg.norm(state.base_quat) - 1) < 0.05:
        return ["quaternion: base_quat is not a unit quaternion"]
    out = []
    if not 0 <= state.age_s <= limits.max_age_s:
        out.append(f"stale: state is {state.age_s:.3f} s old (max {limits.max_age_s} s)")
    if (tilt := tilt_deg(state.base_quat)) > limits.max_tilt_deg:
        out.append(f"tilt: {tilt:.1f} deg (max {limits.max_tilt_deg})")
    if np.abs(state.body_q[12:15] - NOMINAL_BODY[12:15]).max() > limits.waist_tol:
        out.append("waist: more than the tolerance from nominal")
    if np.abs(state.body_q[:12] - NOMINAL_BODY[:12]).max() > limits.leg_tol:
        out.append("leg: more than the tolerance from nominal standing")
    yaw_moved = abs(_wrap_deg(yaw_deg(state.base_quat) - takeover.yaw))
    if (
        np.abs(state.body_q[:12] - takeover.legs).max() > limits.takeover_leg_tol
        or yaw_moved > limits.takeover_yaw_deg
    ):
        out.append("moved since take-over: re-measure the table and restart")
    if np.abs(state.hands_meas - state.hands_cmd).max() > limits.hands_settled:
        out.append("hands not settled")
    return out


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _qz(deg: float):
    return np.array([math.cos(math.radians(deg) / 2), 0.0, 0.0, math.sin(math.radians(deg) / 2)])


class Scene:
    """scene_43dof.xml plus the table box `table_top`, in the take-over frame (the robot turns, the table is fixed)."""

    ARM_KEYS = ("elbow", "wrist", "hand", "shoulder_yaw")  # "hand" covers the palm and every finger link
    BODY_KEYS = ("torso", "pelvis", "hip", "knee")

    def __init__(self, table: TableBox):
        import mujoco
        from sonic_roundtrip_audit import SCENE, Robot
        from sonic_table_startup import collision_geoms

        self.table = table
        self.robot = rob = Robot()
        spec = mujoco.MjSpec.from_file(SCENE)
        body = spec.worldbody.add_body(
            name="table", pos=[table.near_x + table.depth / 2, table.y, table.top_z - table.thickness / 2]
        )
        body.add_geom(
            name="table_top",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[table.depth / 2, table.width / 2, table.thickness / 2],
            rgba=[0.6, 0.45, 0.3, 1],
        )
        rob.m = self.m = spec.compile()  # ids of the robot's joints and geoms are unchanged (appended body)
        rob.m.opt.timestep = 0.005
        rob.d, rob.kin = mujoco.MjData(rob.m), mujoco.MjData(rob.m)
        self._mj = mujoco
        jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.arm_qadr = rob.qadr[15:29]
        self.hand_qadr = np.array([self.m.jnt_qposadr[jid(n)] for n in ACTION_NAMES[14:]])
        self.arm_range = rob.limits[15:29]
        self.hand_range = np.array([self.m.jnt_range[jid(n)] for n in ACTION_NAMES[14:]])
        self.table_geom = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        sides = {s: collision_geoms(self.m, [f"{s}_{k}" for k in self.ARM_KEYS]) for s in ("left", "right")}
        self.arm_geoms = sides
        self.body_geoms = collision_geoms(self.m, self.BODY_KEYS)

    def set_state(self, state: RobotState, takeover: Takeover) -> np.ndarray:
        """Full qpos: legs, waist, arms from body_q, hands from hands_cmd, pelvis x,y = 0, roll and pitch from base_quat,
        yaw = current yaw - take-over yaw, pelvis height from the soles."""
        rob, mj = self.robot, self._mj
        q = np.zeros(self.m.nq)
        q[rob.qadr] = state.body_q
        q[self.hand_qadr] = state.hands_cmd
        quat = state.base_quat / np.linalg.norm(state.base_quat)
        yaw = yaw_deg(quat)
        tilt = _qmul(_qz(-yaw), quat)  # roll and pitch only
        q[3:7] = _qmul(_qz(_wrap_deg(yaw - takeover.yaw)), tilt)
        rob.d.qpos[:] = q
        mj.mj_kinematics(self.m, rob.d)
        q[2] = -rob.sole_min_z()
        return q

    def clearances(self, qpos: np.ndarray) -> tuple[float, float, float]:
        """(table_min, body_min, arm_arm_min): smallest geom distances, metres (0.5 means 'farther')."""
        mj, k = self._mj, self.robot.kin
        k.qpos[:] = qpos
        mj.mj_kinematics(self.m, k)
        ft = np.zeros(6)

        def dist(a, b):
            return min((mj.mj_geomDistance(self.m, k, g, h, 0.5, ft) for g in a for h in b), default=0.5)

        arms = self.arm_geoms["left"] + self.arm_geoms["right"]
        return (
            dist(arms, [self.table_geom]),
            dist(arms, self.body_geoms),
            dist(self.arm_geoms["left"], self.arm_geoms["right"]),
        )


def body_floor(scene: Scene, q_start: np.ndarray, q_goal: np.ndarray, limits: Limits) -> float:
    """Lowest body clearance a path may reach: limits.body_min, relaxed to the start or goal value if that is lower
    (the stance sits at about -1 cm in the hull model), minus 1 mm."""
    return min(limits.body_min, scene.clearances(q_start)[1], scene.clearances(q_goal)[1]) - 0.001


def validate(req: PlanRequest, scene: Scene) -> None:
    """state_problems, table bounds, joint limits, start rule, goal clearance, body penetration. Raises Refused.
    Every comparison is written so that NaN refuses."""
    lim, state, table = req.limits, req.state, req.table
    if problems := table_problems(table) + state_problems(state, lim, req.takeover):
        raise Refused("; ".join(problems))
    if scene.table != table:
        raise ValueError("scene was built for a different table than the request")
    goal = np.asarray(req.goal, float)
    hands_kind = req.kind == "hands"
    lo, hi = scene.hand_range.T if hands_kind else scene.arm_range.T
    if goal.shape != (14,) or not np.isfinite(goal).all():
        raise Refused("finite: goal must be 14 finite values")
    # measured start and goal may sit LIMIT_TOL past a limit (Task 3 clips the goal)
    for name, vals, lo_, hi_ in (
        ("goal", goal, lo, hi),
        ("start arms", state.body_q[15:29], *scene.arm_range.T),
        ("start hands", state.hands_cmd, *scene.hand_range.T),
    ):
        if not ((vals >= lo_ - LIMIT_TOL) & (vals <= hi_ + LIMIT_TOL)).all():
            raise Refused(f"joint limit: {name} outside the joint range")
    q_start = scene.set_state(state, req.takeover)
    start = scene.clearances(q_start)[0]
    if not start >= lim.start_min:
        raise Refused(
            f"start clearance: {start * 100:.2f} cm to the table (min {lim.start_min * 100:.1f} cm)"
        )
    q_goal = q_start.copy()
    q_goal[scene.hand_qadr if hands_kind else scene.arm_qadr] = goal
    table_min = scene.clearances(q_goal)[0]
    # a hand path may start closer than the margin: its fingers must not get closer than the start (minus 1 mm)
    need = max(min(lim.margin, start) - 0.001, lim.start_min) if hands_kind else lim.margin
    if not table_min >= need:
        raise Refused(f"goal clearance: {table_min * 100:.2f} cm to the table (need {need * 100:.1f} cm)")
    for name, q in (("start", q_start), ("goal", q_goal)):
        body = scene.clearances(q)[1]
        if not body >= -BODY_PENETRATION:
            raise Refused(
                f"{name} body clearance: {body * 100:.2f} cm (deeper than {BODY_PENETRATION * 100:.0f} cm in)"
            )
