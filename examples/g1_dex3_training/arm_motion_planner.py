"""Table-safe arm motion planner for the G1 (mink): request types, MuJoCo scene and request validation.

The numpy-only part (types, state_problems) imports without mujoco, so the PC2 streamer can build requests. Scene and
validate import mujoco and the sonic_* audit modules when they run.

Frames: the take-over frame is fixed at the POSE switch (origin on the floor under the pelvis, x forward along the
pelvis yaw then, z up). The table is fixed in it; the robot model turns when the base yaw drifts. Motor order: body_q
legs 0:12, waist 12:15, arms 15:29. Hands: 14 values in sonic_targets.ACTION_NAMES[14:] order.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sonic_targets import ACTION_NAMES, NOMINAL_BODY

TORSO_FRONT_X = 0.08  # torso mesh max x, pelvis frame (same as sonic_table_startup.TORSO_FRONT_X)
LIMIT_TOL = 0.02  # a measured joint may sit this far past its limit (encoder noise at the stop)
KINDS = ("startup", "return", "descent", "hands")
# R14: self-collision pairs allowed under body_min, each with its own floor = min over the known poses - 0.002 m. Known
# poses: DEFAULT arms, sonic_table_startup.STANCE_ARMS, UNITREE_INIT_ARMS (hands open) and ready_pose_261020_ep76
# (its own hands); measured 2026-12-03 in the convex-hull scene_43dof model (cm: DEFAULT, STANCE, INIT, READY). Not
# adjacent links: the thumbs and the left wrist hang against the hip-roll hulls when the arms are down.
# Geom key = "<body>/<n>": the n-th collision geom of that body (the XML geoms have no names).
ALLOWED_BODY_PAIRS = {
    ("left_wrist_yaw_link/1", "left_hip_roll_link/0"): 0.0057,  # 7.69, 3.83, 27.82, 0.77
    ("left_hand_thumb_1_link/0", "left_hip_roll_link/0"): -0.0065,  # 5.78, 0.97, 28.90, -0.45
    ("left_hand_thumb_2_link/0", "left_hip_roll_link/0"): -0.0127,  # 4.90, -1.04, 29.08, -1.07
    ("right_hand_thumb_2_link/0", "right_hip_roll_link/0"): -0.0083,  # 4.89, -0.63, 29.15, 40.26
}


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


_POSITIVE = ("v_max", "a_max", "wall_s", "hold_s", "hand_path_s", "max_age_s")
_AT_LEAST_DEFAULT = ("margin", "start_min", "body_min", "hold_s", "hand_path_s")
_AT_MOST_DEFAULT = (
    "v_max",
    "a_max",
    "max_age_s",
    "max_tilt_deg",
    "waist_tol",
    "leg_tol",
    "takeover_leg_tol",
    "takeover_yaw_deg",
    "hands_settled",
    "wall_s",
)


def limits_problems(raw: Limits | dict, allow_v_max: float = Limits.v_max) -> list[str]:
    """R16: request limits come over the wire. Every field present, no unknown field, each a real finite number, positive
    where it must be, 0 < start_min <= margin, and never looser than the server defaults. allow_v_max raises the speed
    cap for the offline 2 rad/s descent candidate only (an explicit offline flag, never a request field)."""
    vals = dataclasses.asdict(raw) if isinstance(raw, Limits) else raw
    if not isinstance(vals, dict):
        return ["limits: expected a mapping of limit values"]
    names = [f.name for f in dataclasses.fields(Limits)]
    out = [f"limits: unknown field {k!r}" for k in vals if k not in names]
    out += [f"limits: missing field {k!r}" for k in names if k not in vals]
    if out:
        return out
    for k in names:
        v = vals[k]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            out.append(f"limits: {k} is not a real number")
        elif not math.isfinite(v):
            out.append(f"limits: {k} is not finite")
    if out:
        return out
    default = Limits()
    out += [f"limits: {k} must be > 0" for k in _POSITIVE if not vals[k] > 0]
    if not 0 < vals["start_min"] <= vals["margin"]:
        out.append("limits: need 0 < start_min <= margin")
    out += [
        f"limits: {k} {vals[k]} is looser than the default {getattr(default, k)}"
        for k in _AT_LEAST_DEFAULT
        if not vals[k] >= getattr(default, k)
    ]
    for k in _AT_MOST_DEFAULT:
        cap = allow_v_max if k == "v_max" else getattr(default, k)
        if not vals[k] <= cap:
            out.append(f"limits: {k} {vals[k]} is looser than the default {cap}")
    return out


def table_rule_violation(
    d: np.ndarray, margin: float, start_min: float, tol: float = 0.0005, names=None
) -> str | None:
    """R15 table rule per geom over a time series d[t, g] of table distances (metres). A geom at or above margin so far
    (running maximum) must stay >= margin; below that it may not drop by tol or more under its running maximum; always
    >= start_min. Returns a message naming the first violating geom, or None. NaN violates."""
    d = np.atleast_2d(np.asarray(d, float))
    run = np.maximum.accumulate(d, axis=0)
    ok = np.where(run >= margin, d >= margin, d > run - tol + 1e-9) & (
        d >= start_min
    )  # 1e-9: a drop of exactly tol fails
    if ok.all():
        return None
    t, g = np.argwhere(~ok)[0]
    name = names[g] if names is not None else f"geom {g}"
    return (
        f"table rule: {name} at {d[t, g] * 100:.2f} cm at sample {t} "
        f"(running max {run[t, g] * 100:.2f} cm, margin {margin * 100:.1f} cm, min {start_min * 100:.1f} cm)"
    )


def state_problems(
    state: RobotState, limits: Limits, takeover: Takeover, allow_v_max: float = Limits.v_max
) -> list[str]:
    if problems := limits_problems(limits, allow_v_max):
        return problems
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
        left, right = sides["left"], sides["right"]
        self.table_geoms = (
            left + right
        )  # per-geom table distances run over these (arm, hand and finger geoms)
        self.table_names = [self.geom_key(g) for g in self.table_geoms]
        # self-collision pairs: each arm geom vs each body geom, then left vs right
        self.self_pairs = [(a, b) for a in left + right for b in self.body_geoms] + [
            (a, b) for a in left for b in right
        ]
        self.pair_names = [(self.geom_key(a), self.geom_key(b)) for a, b in self.self_pairs]
        self.left_right = np.arange(len(self.self_pairs)) >= len(left + right) * len(self.body_geoms)
        if missing := set(ALLOWED_BODY_PAIRS) - set(self.pair_names):
            raise ValueError(f"ALLOWED_BODY_PAIRS names pairs this scene does not have: {sorted(missing)}")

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

    def geom_key(self, g: int) -> str:
        """'<body>/<n>': the n-th collision geom of its body (scene_43dof geoms have no names)."""
        b = self.m.geom_bodyid[g]
        own = [h for h in range(self.m.ngeom) if self.m.geom_bodyid[h] == b]
        own = [h for h in own if self.m.geom_contype[h] or self.m.geom_conaffinity[h]]
        return self.m.geom(g).name or f"{self.m.body(b).name}/{own.index(g)}"

    def _distances(self, qpos: np.ndarray, pairs) -> np.ndarray:
        mj, k = self._mj, self.robot.kin
        k.qpos[:] = qpos
        mj.mj_kinematics(self.m, k)
        ft = np.zeros(6)
        return np.array([mj.mj_geomDistance(self.m, k, a, b, 0.5, ft) for a, b in pairs])

    def table_distances(self, qpos: np.ndarray) -> np.ndarray:
        """Distance of each geom in table_geoms to the table, metres (0.5 means 'farther')."""
        return self._distances(qpos, [(g, self.table_geom) for g in self.table_geoms])

    def pair_distances(self, qpos: np.ndarray) -> np.ndarray:
        """Distance of each self_pairs pair, metres (0.5 means 'farther')."""
        return self._distances(qpos, self.self_pairs)

    def pair_floors(self, limits: Limits) -> np.ndarray:
        """R14: per-pair minimum distance: the ALLOWED_BODY_PAIRS floor, else limits.body_min."""
        return np.array([ALLOWED_BODY_PAIRS.get(n, limits.body_min) for n in self.pair_names])

    def self_collision(self, qpos: np.ndarray, limits: Limits) -> str | None:
        """The pair deepest under its floor, as a message, or None. NaN counts as under."""
        d = self.pair_distances(qpos)
        floors = self.pair_floors(limits)
        short = np.where(np.isnan(d), np.inf, floors - d)
        i = int(np.argmax(short))
        if not short[i] > 0:
            return None
        a, b = self.pair_names[i]
        return f"{a} to {b} at {d[i] * 100:.2f} cm (floor {floors[i] * 100:.2f} cm)"

    def clearances(self, qpos: np.ndarray) -> tuple[float, float, float]:
        """(table_min, body_min, arm_arm_min): smallest geom distances, metres (0.5 means 'farther')."""
        pairs = self.pair_distances(qpos)
        return self.table_distances(qpos).min(), pairs[~self.left_right].min(), pairs[self.left_right].min()


def validate(req: PlanRequest, scene: Scene, allow_v_max: float = Limits.v_max) -> None:
    """Limits (R16), kind, state_problems, table bounds, joint limits, start rule, goal table clearance (R15 per geom for
    a hand path), per-pair self-collision (R14). Raises Refused. Every comparison is written so that NaN refuses."""
    lim, state, table = req.limits, req.state, req.table
    if problems := limits_problems(lim, allow_v_max):
        raise Refused("; ".join(problems))
    if req.kind not in KINDS:
        raise Refused(f"kind: {req.kind!r} is not one of {KINDS}")
    if problems := table_problems(table) + state_problems(state, lim, req.takeover, allow_v_max):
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
    d_start = scene.table_distances(q_start)
    start = d_start.min()
    if not start >= lim.start_min:
        raise Refused(
            f"start clearance: {start * 100:.2f} cm to the table (min {lim.start_min * 100:.1f} cm)"
        )
    q_goal = q_start.copy()
    q_goal[scene.hand_qadr if hands_kind else scene.arm_qadr] = goal
    d_goal = scene.table_distances(q_goal)
    if (
        hands_kind
    ):  # R15: a hand path may start inside the margin; per geom, start -> goal under the running-max rule
        if why := table_rule_violation(
            np.stack([d_start, d_goal]), lim.margin, lim.start_min, names=scene.table_names
        ):
            raise Refused(f"goal clearance: {why}")
    elif not d_goal.min() >= lim.margin:
        raise Refused(
            f"goal clearance: {d_goal.min() * 100:.2f} cm to the table (need {lim.margin * 100:.1f} cm)"
        )
    for name, q in (("start", q_start), ("goal", q_goal)):
        if why := scene.self_collision(q, lim):
            raise Refused(f"{name} self-collision: {why}")


IK_DT = 1 / 200  # s per IK step: each step moves an arm joint at most v_max * IK_DT
GOAL_TOL = 0.01  # rad, every arm joint: goal reached
VIA_TOL = 0.02  # m, palm to a via-point: reached
SOLVER_PAD = (
    0.002  # m added to every mink minimum distance (R12): the linearised dip stays above the true floor
)
VIA_POSTURE_COST = 0.02  # posture weight while a palm via-point leads (palm error in m, posture in rad)
# stalled: the error (rad, or m for a via-point) has not beaten its best by STALL_PROGRESS in STALL_STEPS steps
STALL_STEPS, STALL_PROGRESS = 100, 0.002


def _via_sets(table: TableBox, margin: float):
    """Palm via-point sequences, tried in order after a stall: hands spread at the sides behind the near edge, then
    over the top, at two heights above the top plus the margin. Each sequence then goes to the goal posture."""
    for dz in (0.05, 0.15):
        z = table.top_z + margin + dz
        yield [(table.near_x - 0.10, z), (table.near_x + 0.05, z)]


def solve_path(
    scene: Scene, q0: np.ndarray, goal_arms: np.ndarray, limits: Limits, vias: bool = True
) -> np.ndarray:
    """Geometric arm path from the full qpos q0 to goal_arms (14, clipped into the joint range), with mink differential
    IK: only the 14 arm dofs move, at most v_max * IK_DT per step; collision limits keep arm/hand geoms >= margin from the
    table (a pair already closer may not get closer, to first order) and every self-collision pair >= its R14 floor, all
    with SOLVER_PAD added. A candidate only: Task 3 re-times and verifies it densely. Returns (K, nq) samples, the first q0.
    Raises Refused("solver" | "stalled" | "timeout")."""
    import mink

    deadline = time.monotonic() + limits.wall_s
    q0 = np.asarray(q0, float)
    # R9: the goal may sit up to LIMIT_TOL outside the range (validate allows it); clip it in
    goal = np.clip(np.asarray(goal_arms, float), *scene.arm_range.T)
    q_goal = q0.copy()
    q_goal[scene.arm_qadr] = goal
    arm_dof = scene.robot.vadr[15:29]
    arm_jnt = scene.m.dof_jntid[arm_dof]

    # mink model: non-arm joints unlimited (frozen anyway), arm ranges widened to contain a start up to LIMIT_TOL outside
    m = copy.deepcopy(scene.m)
    m.jnt_limited[:] = 0
    m.jnt_limited[arm_jnt] = 1
    m.jnt_range[arm_jnt, 0] = np.minimum(m.jnt_range[arm_jnt, 0], q0[scene.arm_qadr])
    m.jnt_range[arm_jnt, 1] = np.maximum(m.jnt_range[arm_jnt, 1], q0[scene.arm_qadr])

    def avoid(pairs, d_min):
        return mink.CollisionAvoidanceLimit(
            m, pairs, minimum_distance_from_collisions=d_min, collision_detection_distance=d_min + 0.05
        )

    floors = scene.pair_floors(limits)
    mink_limits = [
        mink.ConfigurationLimit(m),
        mink.VelocityLimit(m, {m.joint(j).name: limits.v_max for j in arm_jnt}),
        avoid([(scene.table_geoms, [scene.table_geom])], limits.margin + SOLVER_PAD),  # R12
        # R14: one limit per floor group (body_min for all but the ALLOWED_BODY_PAIRS)
        *(
            avoid(
                [([a], [b]) for (a, b), f in zip(scene.self_pairs, floors, strict=True) if f == floor],
                floor + SOLVER_PAD,
            )
            for floor in np.unique(floors)
        ),
    ]
    freeze = [mink.DofFreezingTask(m, sorted(set(range(m.nv)) - set(arm_dof.tolist())))]
    posture = mink.PostureTask(m, cost=1.0)
    posture.set_target(q_goal)
    # keeps the redundant arm dofs near the goal while a palm via-point leads
    lean = mink.PostureTask(m, cost=VIA_POSTURE_COST)
    lean.set_target(q_goal)
    palm_bodies = scene.robot.palm  # Robot.palms: mean of the index_0 and middle_0 finger base links per hand
    palm_tasks = {
        s: [
            mink.FrameTask(m.body(b).name, "body", position_cost=1.0, orientation_cost=0.0)
            for b in palm_bodies[s]
        ]
        for s in ("left", "right")
    }

    def run(cfg, path, tasks, error):
        """Step until error() < 0 (reached, True) or stalled (False)."""
        best, since = np.inf, 0
        while (err := error(cfg)) >= 0:
            if err < best - STALL_PROGRESS:
                best, since = err, 0
            elif (since := since + 1) >= STALL_STEPS:
                return False
            if time.monotonic() > deadline:
                raise Refused("timeout")
            try:
                v = mink.solve_ik(cfg, tasks, IK_DT, "daqp", limits=mink_limits, constraints=freeze)
            except mink.NoSolutionFound as e:
                raise Refused("solver") from e
            q = cfg.q.copy()
            q[scene.arm_qadr] += v[arm_dof] * IK_DT  # hinge joints; every other entry stays exactly q0
            cfg.update(q)
            path.append(q)
        return True

    def to_goal(cfg):
        return np.abs(cfg.q[scene.arm_qadr] - goal).max() - GOAL_TOL

    def attempt(via_seq):
        cfg = mink.Configuration(m, q0.copy())
        path = [q0.copy()]
        for x, z in via_seq:
            targets = {s: np.array([x, y, z]) for s, y in (("left", 0.35), ("right", -0.35))}
            for s, tasks in palm_tasks.items():
                for t in tasks:
                    t.set_target(mink.SE3.from_translation(targets[s]))

            def to_via(cfg, targets=targets):
                gaps = [cfg.data.xpos[palm_bodies[s]].mean(0) - targets[s] for s in ("left", "right")]
                return np.linalg.norm(gaps, axis=1).max() - VIA_TOL

            # a via-point only guides: reached or stalled, the sequence goes on; only the goal must be reached
            run(cfg, path, [*palm_tasks["left"], *palm_tasks["right"], lean], to_via)
        return np.array(path) if run(cfg, path, [posture], to_goal) else None

    for via_seq in [[]] + (list(_via_sets(scene.table, limits.margin)) if vias else []):
        if (path := attempt(via_seq)) is not None:
            return path
    raise Refused("stalled")
