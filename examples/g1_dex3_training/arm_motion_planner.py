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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sonic_targets import ACTION_NAMES, NOMINAL_BODY

TORSO_FRONT_X = 0.08  # torso mesh max x, pelvis frame (same as sonic_table_startup.TORSO_FRONT_X)
LIMIT_TOL = 0.02  # a measured joint may sit this far past its limit (encoder noise at the stop)
KINDS = ("startup", "return", "descent", "hands")
# Fist (user 12-10), command order: index, middle and thumb_2 at 90 % of their closing end, thumb_0 and thumb_1 at 0.
FIST_HANDS = 0.9 * np.array([0, 0, 1.75, -1.57, -1.75, -1.57, -1.75, 0, 0, -1.75, 1.57, 1.75, 1.57, 1.75], float)
# R14: self-collision pairs allowed under body_min, each with its own floor = min over the measured poses - 0.002 m.
# Straight-leg known poses: DEFAULT arms, sonic_table_startup.STANCE_ARMS, UNITREE_INIT_ARMS (hands open) and
# ready_pose_261020_ep76 (its own hands); measured 2026-12-03 in the convex-hull scene_43dof model (cm: DEFAULT, STANCE,
# INIT, READY). Bent-leg poses (user 12-04): the same arm poses on the legs and waist reached at the session stance and
# init holds of the Task 7/7b session recordings (test BENT_LEGS_WAIST; min cm in the last column); only the right thumb
# went lower there (STANCE arms on init-hold legs, -0.93 cm; was -0.0083). No other pair went under body_min.
# Not adjacent links: the thumbs and the left wrist hang against the hip-roll hulls when the arms are down.
# These floors are fixed: a stricter request body_min does not tighten them (pair_floors uses body_min for the rest).
# Geom key = "<body>/<n>": the n-th collision geom of that body (the XML geoms have no names).
ALLOWED_BODY_PAIRS = {
    ("left_wrist_yaw_link/1", "left_hip_roll_link/0"): 0.0057,  # 7.69, 3.83, 27.82, 0.77; bent 0.92
    ("left_hand_thumb_1_link/0", "left_hip_roll_link/0"): -0.0065,  # 5.78, 0.97, 28.90, -0.45; bent 0.22
    ("left_hand_thumb_2_link/0", "left_hip_roll_link/0"): -0.0127,  # 4.90, -1.04, 29.08, -1.07; bent -0.43
    ("right_hand_thumb_2_link/0", "right_hip_roll_link/0"): -0.0113,  # 4.89, -0.63, 29.15, 40.26; bent -0.93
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
    hands: np.ndarray | None = None  # 14, the hands held at the take-over: a descent ends with them (user 12-14)

    @classmethod
    def from_msg(cls, msg: dict) -> Takeover:
        return cls(np.asarray(msg["body_q"], float)[:12].copy(), yaw_deg(msg["base_quat"]))


@dataclass
class Limits:
    margin: float = 0.08  # user 12-04: 8 cm planning margin (supported table gap >= 0.20 m)
    start_min: float = 0.005
    body_min: float = 0.01
    v_max: float = 1.0
    a_max: float = 4.0
    max_age_s: float = 0.2
    max_tilt_deg: float = 5.0  # user 12-11: 3 -> 5 deg (the NVIDIA deploy stance stands at up to 3.6 deg)
    waist_tol: float = 0.2  # user 12-11: 0.1 -> 0.2 rad (NVIDIA deploy stance: waist 0.14-0.155)
    leg_tol: float = 0.6  # rad from nominal: a sanity bound only (user 12-04: SONIC bends legs 0.12-0.22; 12-11: 0.5 -> 0.6, NVIDIA deploy 0.53)
    takeover_yaw_deg: float = 15.0  # user 12-04 (was 5): the planner turns its model by the measured yaw
    feet_tol_m: float = 0.04  # feet planted (service, feet_change): inter-ankle translation vs at take-over (user 12-10: 2 -> 4 cm)
    feet_tol_deg: float = 8.0  # and the relative yaw between the feet (user 12-09: 3 -> 8, the ~4 deg twist seen in sim is acceptable)
    hands_settled: float = 0.1
    wall_s: float = 6.0  # user 12-10: 2 -> 6 s (the lift path takes 3-5 s)
    hold_s: float = 1.0
    hand_path_s: float = 1.0
    hand_table_tol: float = 0.01  # m, R15 for a "hands" path only (user 12-10: 2 mm, then 10 mm): a finger may dip
    # this far under min(running max, margin) while the hand opens near the table; arm paths keep TABLE_TOL
    hand_floor: float = 0.05  # m, user 12-11: on a "hands" path a geom at or above this is always allowed (was 7 cm)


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
    held_token: np.ndarray | None = None  # 64: the token the streamer holds now (closed-loop gate start)
    hold_token: np.ndarray | None = None  # 64: the hold token of this session's startup (hold_token_for)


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


# Deploy sim only (arm_motion_service --sim-feet-tol, user 12-14): looser caps for feet_tol_m, feet_tol_deg and
# takeover_yaw_deg. NVIDIA's deploy in MuJoCo turns the planted robot in place while it holds a token (-0.2 to -0.7
# deg/s); the real G1 did not (+0.005 and +0.02 deg/s over 30 s, g1_hold_turn_probe.py). Empty for the robot.
# ponytail: process-wide, set once by the service CLI; pass caps per call if two services ever share a process.
SIM_CAPS: dict[str, float] = {}


def effective_limits(raw: dict | None = None) -> Limits:
    """The limits a check uses: the given (or default) values with SIM_CAPS on top (deploy sim only; empty for the robot)."""
    return Limits(**{**(raw if raw is not None else dataclasses.asdict(Limits())), **SIM_CAPS})

_POSITIVE = ("v_max", "a_max", "wall_s", "hold_s", "hand_path_s", "max_age_s", "hand_table_tol", "hand_floor")
_AT_LEAST_DEFAULT = ("margin", "start_min", "body_min", "hold_s", "hand_path_s", "hand_floor")
_AT_MOST_DEFAULT = (
    "v_max",
    "a_max",
    "max_age_s",
    "max_tilt_deg",
    "waist_tol",
    "leg_tol",
    "takeover_yaw_deg",
    "feet_tol_m",
    "feet_tol_deg",
    "hands_settled",
    "wall_s",
    "hand_table_tol",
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
        cap = allow_v_max if k == "v_max" else SIM_CAPS.get(k, getattr(default, k))
        if not vals[k] <= cap:
            out.append(f"limits: {k} {vals[k]} is looser than the default {cap}")
    return out


def table_rule_violation(
    d: np.ndarray, margin: float, start_min: float, tol: float = 0.0005, floor: float = np.inf, names=None
) -> str | None:
    """R15 table rule per geom over a time series d[t, g] of table distances (metres). A geom at or above margin so far
    (running maximum) must stay >= margin; below that it may not drop by tol or more under its running maximum; always
    >= start_min. A geom at or above floor passes either way (hand paths only). Returns a message naming the first
    violating geom, or None. NaN violates."""
    d = np.atleast_2d(np.asarray(d, float))
    run = np.maximum.accumulate(d, axis=0)
    ok = (np.where(run >= margin, d >= margin, d > run - tol + 1e-9) | (d >= floor)) & (
        d >= start_min
    )  # 1e-9: a drop of exactly tol fails
    if ok.all():
        return None
    t, g = np.argwhere(~ok)[0]
    name = names[g] if names is not None else f"geom {g}"
    return (
        f"table rule: {name} at {d[t, g] * 100:.2f} cm at sample {t} "
        f"(running max {run[t, g] * 100:.2f} cm, margin {margin * 100:.1f} cm, min {start_min * 100:.1f} cm"
        + (f", floor {floor * 100:.1f} cm)" if np.isfinite(floor) else ")")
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
    if takeover.hands is not None and not (np.shape(takeover.hands) == (14,) and np.isfinite(takeover.hands).all()):
        return ["take-over hands: expected 14 finite values"]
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
        out.append(f"leg: more than {limits.leg_tol} rad from nominal standing")
    if (yaw_moved := abs(_wrap_deg(yaw_deg(state.base_quat) - takeover.yaw))) > limits.takeover_yaw_deg:
        out.append(
            f"moved since take-over: yaw {yaw_moved:.1f} deg (max {limits.takeover_yaw_deg}): re-measure the table "
            "and restart"
        )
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


def _floor_frame(feet) -> tuple[np.ndarray, np.ndarray, float]:
    """(right ankle - left ankle, in the floor frame; right foot heading - left foot heading, deg). Floor frame: z = the
    mean sole normal, x = the pelvis heading projected onto the floor. Neither foot's own yaw turns it."""
    pl, rl, pr, rr = (np.asarray(v, float) for v in feet)
    up = rl[:, 2] + rr[:, 2]
    up /= np.linalg.norm(up)
    x = np.array([1.0, 0.0, 0.0]) - up[0] * up
    x /= np.linalg.norm(x)
    f = np.stack([x, np.cross(up, x), up], axis=1)
    heading = [math.degrees(math.atan2(*(f.T @ r[:, 0])[1::-1])) for r in (rl, rr)]
    return f.T @ (pr - pl), _wrap_deg(heading[1] - heading[0])


def feet_change(feet0, feet1, turn_deg: float = 0.0) -> tuple[float, float]:
    """Feet planted check (user 12-04): (m, deg) between two leg poses (Scene.feet tuples), each foot's own yaw kept
    apart from translation. m: change of the inter-ankle vector in the floor frame (_floor_frame), the later one turned
    back by turn_deg (base yaw change between them), i.e. in a world-fixed heading. deg: change of the relative yaw
    between the feet. One foot turning about its own ankle reads as 0 m and its turn in deg."""
    v0, yaw0 = _floor_frame(feet0)
    v1, yaw1 = _floor_frame(feet1)
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    v1 = np.array([c * v1[0] - s * v1[1], s * v1[0] + c * v1[1], v1[2]])
    return float(np.linalg.norm(v1 - v0)), abs(_wrap_deg(yaw1 - yaw0))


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
        self.hand_hip = np.array(["_hand_" in x and "_hip_" in y for x, y in self.pair_names])  # path_floors contact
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

    def feet(self, legs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Leg kinematics, pelvis frame: (left ankle position [3], left rotation [3, 3], right position, right rotation)
        of the {left,right}_ankle_roll_link frames."""
        mj, k, rob = self._mj, self.robot.kin, self.robot
        k.qpos[:] = 0
        k.qpos[3] = 1
        k.qpos[rob.qadr[:12]] = legs
        mj.mj_kinematics(self.m, k)
        left, right = (
            mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")
        )
        return (
            k.xpos[left].copy(),
            k.xmat[left].reshape(3, 3).copy(),
            k.xpos[right].copy(),
            k.xmat[right].reshape(3, 3).copy(),
        )

    def feet_moved(self, legs, takeover_legs, turn_deg: float = 0.0) -> tuple[float, float]:
        """(m, deg) since the take-over (feet-planted check, user 12-04): feet_change of the two leg poses; turn_deg =
        base yaw now - base yaw at the take-over."""
        return feet_change(self.feet(takeover_legs), self.feet(legs), turn_deg)

    def geom_key(self, g: int) -> str:
        """'<body>/<n>': the n-th collision geom of its body (scene_43dof geoms have no names)."""
        b = self.m.geom_bodyid[g]
        own = [h for h in range(self.m.ngeom) if self.m.geom_bodyid[h] == b]
        own = [h for h in own if self.m.geom_contype[h] or self.m.geom_conaffinity[h]]
        return self.m.geom(g).name or f"{self.m.body(b).name}/{own.index(g)}"

    def _distances(self, qpos: np.ndarray, pairs, distmax: float = 0.5) -> np.ndarray:
        """mj_geomDistance of each pair, capped at distmax. A pair whose bounding spheres are already farther apart
        than distmax gets distmax without the call: the same value mj_geomDistance returns for it, only cheaper."""
        mj, k = self._mj, self.robot.kin
        k.qpos[:] = qpos
        mj.mj_kinematics(self.m, k)
        a, b = np.asarray(pairs).T
        lower = (
            np.linalg.norm(k.geom_xpos[a] - k.geom_xpos[b], axis=1)
            - self.m.geom_rbound[a]
            - self.m.geom_rbound[b]
        )
        out = np.full(len(a), float(distmax))
        ft = np.zeros(6)
        for i in np.flatnonzero(~(lower > distmax)):
            out[i] = mj.mj_geomDistance(self.m, k, a[i], b[i], distmax, ft)
        return out

    def table_distances(self, qpos: np.ndarray, distmax: float = 0.5) -> np.ndarray:
        """Distance of each geom in table_geoms to the table, metres (distmax means 'farther')."""
        return self._distances(qpos, [(g, self.table_geom) for g in self.table_geoms], distmax)

    def pair_distances(self, qpos: np.ndarray, distmax: float = 0.5) -> np.ndarray:
        """Distance of each self_pairs pair, metres (distmax means 'farther')."""
        return self._distances(qpos, self.self_pairs, distmax)

    def pair_floors(self, limits: Limits) -> np.ndarray:
        """R14: per-pair minimum distance: the ALLOWED_BODY_PAIRS floor (fixed: a stricter limits.body_min does not
        tighten it), else limits.body_min."""
        return np.array([ALLOWED_BODY_PAIRS.get(n, limits.body_min) for n in self.pair_names])

    def self_collision(
        self, qpos: np.ndarray, limits: Limits, d: np.ndarray | None = None, floors: np.ndarray | None = None
    ) -> str | None:
        """The pair deepest under its floor, as a message, or None. NaN counts as under. d: pair_distances(qpos), if
        the caller already has it. floors: the path's floors (path_floors); None = pair_floors(limits)."""
        d = self.pair_distances(qpos) if d is None else d
        floors = self.pair_floors(limits) if floors is None else floors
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


SELF_SLACK = 0.001  # m, user 12-11: a pair under its R14 floor at a path end may come this much closer on the path
HIP_CONTACT_MIN = -0.005  # m, user 12-11: a hand~hip pair touching at the path start may stay this deep at most
HIP_NEAR = 0.01  # m: hand~hip pairs this close at a path's start may touch (path_floors, user 12-14)


def path_floors(
    scene: Scene, limits: Limits, q_start: np.ndarray, q_goal: np.ndarray, goal_contact: bool = False
) -> np.ndarray:
    """User 12-11: the per-pair self floors of one path. A pair at or above its R14 floor (pair_floors) at both ends
    keeps it; else min(d_start, d_goal) - SELF_SLACK, never under 0: a pair under SELF_SLACK at an end gets SELF_SLACK,
    so that end is refused (no penetration). NaN gets SELF_SLACK (refused).
    Start contact (user 12-11): NVIDIA's planner stance rests the closed hands on the hip_roll links. A hand~hip pair
    within HIP_NEAR of the hip at the start gets min(d_start, 0) - SELF_SLACK (never under HIP_CONTACT_MIN, never above
    the rule above): it may touch, at most 1 mm in (or 1 mm deeper than it starts), and a goal deeper is refused. Pairs
    within HIP_NEAR, not only touching ones (user 12-14, deploy sim c8: a thumb 0.7 cm from the hip touched it at
    -0.01 cm in the first second of the lift as the arm sagged). goal_contact (a descent only, user 12-14): the same
    for hand~hip pairs within HIP_NEAR at the goal, the take-over stance the robot returns to (min(d_goal, 0) - 1 mm)."""
    r14 = scene.pair_floors(limits)
    cap = r14.max() + 0.01  # a capped distance is above every floor: such a pair keeps R14
    d0, dg = scene.pair_distances(q_start, cap), scene.pair_distances(q_goal, cap)
    m = np.minimum(d0, dg)
    f = np.where(m >= r14, r14, np.where(m >= SELF_SLACK, m - SELF_SLACK, SELF_SLACK))
    for d, on in ((d0, True), (dg, goal_contact)):
        near = on & scene.hand_hip & (d < HIP_NEAR) & np.isfinite(m)
        f = np.where(near, np.minimum(f, np.maximum(np.minimum(d, 0) - SELF_SLACK, HIP_CONTACT_MIN)), f)
    return f


def descent_hands(req: PlanRequest) -> np.ndarray:
    """The hands a descent ends with: the take-over hands (user 12-14), else the fist."""
    return FIST_HANDS if req.takeover.hands is None else np.asarray(req.takeover.hands, float)


def request_ends(req: PlanRequest, scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """(q_start, q_goal) of a request, full qpos, as validate judges them: the measured state (hands = hands_cmd), and
    the goal arms (hands for "hands"); a startup ends with FIST_HANDS, a descent with the take-over hands (the fist
    without them; user 12-14: open hands at NVIDIA's stance put the thumbs 2.2 cm into the hips, deploy sim c12)."""
    q_start = scene.set_state(req.state, req.takeover)
    q_goal = q_start.copy()
    q_goal[scene.hand_qadr if req.kind == "hands" else scene.arm_qadr] = req.goal
    if req.kind in ("startup", "descent"):
        q_goal[scene.hand_qadr] = descent_hands(req) if req.kind == "descent" else FIST_HANDS
    return q_start, q_goal


def validate(req: PlanRequest, scene: Scene, allow_v_max: float = Limits.v_max) -> None:
    """Limits (R16), kind, state_problems, table bounds, feet planted since the take-over (user 12-04), joint limits,
    start rule, goal table clearance (R15 per geom for a hand path), per-pair self-collision (R14, path_floors).
    Raises Refused. Every comparison is written so that NaN refuses."""
    lim, state, table = req.limits, req.state, req.table
    if problems := limits_problems(lim, allow_v_max):
        raise Refused("; ".join(problems))
    if req.kind not in KINDS:
        raise Refused(f"kind: {req.kind!r} is not one of {KINDS}")
    if problems := table_problems(table) + state_problems(state, lim, req.takeover, allow_v_max):
        raise Refused("; ".join(problems))
    if scene.table != table:
        raise ValueError("scene was built for a different table than the request")
    moved_m, moved_deg = scene.feet_moved(
        state.body_q[:12], req.takeover.legs, _wrap_deg(yaw_deg(state.base_quat) - req.takeover.yaw)
    )
    feet = []
    if not moved_m <= lim.feet_tol_m:
        feet.append(f"translation {moved_m * 100:.1f} cm (max {lim.feet_tol_m * 100:.0f} cm)")
    if not moved_deg <= lim.feet_tol_deg:
        feet.append(f"relative yaw {moved_deg:.1f} deg (max {lim.feet_tol_deg:.0f} deg)")
    if feet:
        raise Refused(f"feet moved since take-over: {', '.join(feet)}: re-measure the table and restart")
    if req.kind == "descent" and not np.abs(state.hands_cmd - FIST_HANDS).max() <= lim.hands_settled:
        raise Refused("descent: hands not closed")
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
    q_start, q_goal = request_ends(req, scene)
    d_start = scene.table_distances(q_start)
    start = d_start.min()
    if not start >= lim.start_min:
        raise Refused(
            f"start clearance: {start * 100:.2f} cm to the table (min {lim.start_min * 100:.1f} cm)"
        )
    d_goal = scene.table_distances(q_goal)
    if (
        hands_kind
    ):  # R15: a hand path may start inside the margin; per geom, start -> goal under the running-max rule
        if why := table_rule_violation(
            np.stack([d_start, d_goal]), *hand_rule(lim), names=scene.table_names
        ):
            raise Refused(f"goal clearance: {why}")
    elif not d_goal.min() >= lim.margin:
        raise Refused(
            f"goal clearance: {d_goal.min() * 100:.2f} cm to the table (need {lim.margin * 100:.1f} cm)"
        )
    floors = path_floors(scene, lim, q_start, q_goal, goal_contact=req.kind == "descent")
    for name, q in (("start", q_start), ("goal", q_goal)):
        if why := scene.self_collision(q, lim, floors=floors):
            raise Refused(f"{name} self-collision: {why}")


IK_DT = 1 / 200  # s per IK step: each step moves an arm joint at most v_max * IK_DT
GOAL_TOL = 0.01  # rad, every arm joint: goal reached
VIA_TOL = 0.02  # m, palm to a via-point: reached
SOLVER_PAD = (
    0.002  # m added to every mink minimum distance (R12): the linearised dip stays above the true floor
)
VIA_POSTURE_COST = 0.1  # posture weight while a palm via-point leads (palm error in m, posture in rad)
# stalled: the error (rad, or m for a via-point) has not beaten its best by STALL_PROGRESS in STALL_STEPS steps
STALL_STEPS, STALL_PROGRESS = 100, 0.002


def _via_sets(table: TableBox, margin: float):
    """Palm via-point sequences, tried in order after a stall: hands spread at the sides behind the near edge, then
    over the top, at two heights above the top plus the margin. Each sequence then goes to the goal posture."""
    for dz in (0.05, 0.15):
        z = table.top_z + margin + dz
        yield [(table.near_x - 0.10, z), (table.near_x + 0.05, z)]


TABLE_TOL = 0.0005  # m, the R15 drop tolerance (table_rule_violation's tol)


def table_floors(scene: Scene, q_start: np.ndarray, limits: Limits) -> np.ndarray:
    """R22: mink minimum table distance per table geom: margin + SOLVER_PAD, except a geom already under the margin at the
    real path start, which gets min(margin + SOLVER_PAD, d_start - TABLE_TOL), never under start_min: it may stay or
    move away, never come closer than its start minus the R15 tolerance. After R23 they matter inside the retreat only
    (the solve starts from the retreat end, where every geom clears margin + SOLVER_PAD)."""
    d = scene.table_distances(q_start)
    pad = limits.margin + SOLVER_PAD
    return np.where(d < pad, np.maximum(np.minimum(pad, d - TABLE_TOL), limits.start_min), pad)


def _ik_problem(
    scene: Scene,
    q0: np.ndarray,
    limits: Limits,
    table_floor: np.ndarray | None = None,
    floors: np.ndarray | None = None,
):
    """The mink model, limits and constraints solve_path uses: (model, limits, [DofFreezingTask on every non-arm dof]).
    table_floor: per table geom minimum distance (table_floors, the R23 retreat only); None = margin + SOLVER_PAD for
    every geom (the search). floors: per self pair (path_floors); None = pair_floors(limits)."""
    import mink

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

    floors = scene.pair_floors(limits) if floors is None else floors
    pad = limits.margin + SOLVER_PAD
    tf = np.full(len(scene.table_geoms), pad) if table_floor is None else np.asarray(table_floor, float)
    full = [g for g, f in zip(scene.table_geoms, tf, strict=True) if f == pad]
    mink_limits = [
        mink.ConfigurationLimit(m),
        mink.VelocityLimit(m, {m.joint(j).name: limits.v_max for j in arm_jnt}),
        *([avoid([(full, [scene.table_geom])], pad)] if full else []),  # R12
        # R22: a geom under the margin at the real path start keeps its own floor (one limit each: there are few)
        *(
            avoid([([g], [scene.table_geom])], f)
            for g, f in zip(scene.table_geoms, tf, strict=True)
            if f != pad
        ),
        # R14: one limit per floor group (body_min for all but the ALLOWED_BODY_PAIRS and the pairs path_floors relaxed)
        *(
            avoid(
                [([a], [b]) for (a, b), f in zip(scene.self_pairs, floors, strict=True) if f == floor],
                floor + SOLVER_PAD,
            )
            for floor in np.unique(floors)
        ),
    ]
    freeze = [mink.DofFreezingTask(m, sorted(set(range(m.nv)) - set(arm_dof.tolist())))]
    return m, mink_limits, freeze


def solve_path(
    scene: Scene,
    q0: np.ndarray,
    goal_arms: np.ndarray,
    limits: Limits,
    vias: bool = True,
    info: dict | None = None,
    backward_first: bool = False,
) -> np.ndarray:
    """Geometric arm path from the full qpos q0 to goal_arms (14, clipped into the joint range), with mink differential
    IK: only the 14 arm dofs move, at most v_max * IK_DT per step; collision limits keep arm/hand geoms >= margin from the
    table (a pair already closer may not get closer, to first order) and every self-collision pair >= its R14 floor, all
    with SOLVER_PAD added (R22 per-geom floors: used inside the R23 retreat only, since the solve then starts above
    margin + SOLVER_PAD). If every forward attempt stalls, the same search runs from the goal to the start and is
    reversed (R17); a reversed path that breaks the R15 start rule counts as a stall. backward_first (R20, descents:
    their forward search always stalls) swaps the order. Then shortcut smoothing (R17). All of it shares limits.wall_s.
    R23: a start with a table geom under margin + SOLVER_PAD first retreats straight up (_retreat); the search runs from
    the retreat end and the two are joined (R15 judges the whole path in verify).
    A candidate only: plan() re-times and verifies it densely. Returns (K, nq) samples, the first q0; info (if given)
    gets "direction", "retreat_rows" and "unsmoothed" (the path before smoothing). Raises Refused("solver" | "stalled" |
    "timeout" | "stalled: ..." | "retreat: ...")."""
    deadline = time.monotonic() + limits.wall_s
    q_real = np.asarray(q0, float)
    # R9: the goal may sit up to LIMIT_TOL outside the range (validate allows it); clip it in
    goal = np.clip(np.asarray(goal_arms, float), *scene.arm_range.T)
    q_end = q_real.copy()
    q_end[scene.arm_qadr] = goal
    floors = path_floors(scene, limits, q_real, q_end)  # user 12-11: from the real start and goal, the whole path
    # R23: a start with a table geom under margin + SOLVER_PAD first retreats straight up (palms +z) above it
    pre = q_real[None]
    if not (scene.table_distances(q_real) >= limits.margin + SOLVER_PAD).all():
        pre = _retreat(scene, q_real, limits, deadline, floors=floors)
    q0 = pre[-1]
    q_goal = q0.copy()
    q_goal[scene.arm_qadr] = goal

    # the search starts at or above margin + SOLVER_PAD on every geom: plain floors (R22 floors act in the retreat only)
    def forward():
        return _solve_one(scene, q0, goal, limits, vias, deadline, floors=floors)

    def backward():
        start = np.clip(q0[scene.arm_qadr], *scene.arm_range.T)
        # reversed, it ends within GOAL_TOL of the start: begin at the exact start (verified like the rest later)
        path = np.vstack([q0, _solve_one(scene, q_goal, start, limits, vias, deadline, floors=floors)[::-1]])
        d = np.array([scene.table_distances(q) for q in path])
        if why := table_rule_violation(d, limits.margin, limits.start_min, names=scene.table_names):
            raise Refused(f"stalled: the backward path breaks the start rule: {why}")
        return path

    order = (
        [("backward", backward), ("forward", forward)]
        if backward_first
        else [("forward", forward), ("backward", backward)]
    )
    for k, (name, solve) in enumerate(order):
        try:
            path, direction = solve(), name
            break
        except Refused as e:
            if k == 1 or not e.reason.startswith("stalled"):
                raise
    path = np.vstack(
        [pre[:-1], path]
    )  # retreat (if any) then the solve; plan() verifies it as one path (R15)
    if info is not None:
        info["direction"] = direction
        info["retreat_rows"] = len(pre) - 1
        info["unsmoothed"] = path
    return _shortcut(scene, path, limits, deadline, floors=floors)


RETREAT_MAX = 0.10  # m, R23: palm travel cap of the retreat
RETREAT_DAMPING = (
    1e-3  # palm tasks only (no posture): damp the arm null space, as make_init_pose (daqp fails without)
)


def _retreat(
    scene: Scene, q0: np.ndarray, limits: Limits, deadline: float, floors: np.ndarray | None = None
) -> np.ndarray:
    """R23: from a start with table geoms under margin + SOLVER_PAD, move the palms straight up (+z in the take-over frame,
    x and y kept) with mink under every solve_path limit and the R22 per-geom floors of the start, until every table geom
    is >= margin + SOLVER_PAD. Returns the samples (the first is q0). Raises Refused("retreat: ...") when that is not
    reached within RETREAT_MAX of palm travel, the solve stalls or the QP fails; Refused("timeout"). floors: the path's
    self floors (path_floors); None = pair_floors(limits)."""
    import mink

    pad = limits.margin + SOLVER_PAD
    m, mink_limits, freeze = _ik_problem(scene, q0, limits, table_floors(scene, q0, limits), floors)
    arm_dof = scene.robot.vadr[15:29]
    bodies = [b for s in ("left", "right") for b in scene.robot.palm[s]]
    cfg = mink.Configuration(m, q0.copy())
    p0 = cfg.data.xpos[bodies].copy()
    tasks = []
    for b, p in zip(bodies, p0, strict=True):
        t = mink.FrameTask(m.body(b).name, "body", position_cost=1.0, orientation_cost=0.0)
        t.set_target(mink.SE3.from_translation(p + [0.0, 0.0, RETREAT_MAX]))
        tasks.append(t)
    path, best, since = [q0.copy()], -np.inf, 0
    while True:
        d = scene.table_distances(cfg.q)
        if (d >= pad).all():
            return np.array(path)
        rise = float((cfg.data.xpos[bodies][:, 2] - p0[:, 2]).min())
        if d.min() > best + 1e-4:
            best, since = d.min(), 0
        else:
            since += 1
        if not rise < RETREAT_MAX - 1e-3 or since >= STALL_STEPS:
            g = int(np.argmin(d))
            raise Refused(
                f"retreat: {scene.table_names[g]} at {d[g] * 100:.2f} cm after {rise * 100:.1f} cm of palm rise "
                f"(need {pad * 100:.1f} cm within {RETREAT_MAX * 100:.0f} cm)"
            )
        if not time.monotonic() <= deadline:
            raise Refused("timeout")
        try:
            v = mink.solve_ik(
                cfg, tasks, IK_DT, "daqp", damping=RETREAT_DAMPING, limits=mink_limits, constraints=freeze
            )
        except mink.NoSolutionFound as e:
            raise Refused("retreat: solver") from e
        q = cfg.q.copy()
        q[scene.arm_qadr] += v[arm_dof] * IK_DT  # every non-arm entry stays exactly q0
        cfg.update(q)
        path.append(q)


def _solve_one(
    scene: Scene,
    q0: np.ndarray,
    goal: np.ndarray,
    limits: Limits,
    vias: bool,
    deadline: float,
    floors: np.ndarray | None = None,
) -> np.ndarray:
    """One mink search q0 -> goal (14 arm values, in range): plain, then each via set; floors as _ik_problem. Raises
    Refused("solver" | "stalled" | "timeout")."""
    import mink

    q_goal = q0.copy()
    q_goal[scene.arm_qadr] = goal
    arm_dof = scene.robot.vadr[15:29]
    m, mink_limits, freeze = _ik_problem(scene, q0, limits, floors=floors)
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
        """Step until error() < 0 (reached, True) or stalled (False). Fail-closed: a NaN error is never "reached"."""
        best, since = np.inf, 0
        while not (err := error(cfg)) < 0:
            if err < best - STALL_PROGRESS:
                best, since = err, 0
            elif (since := since + 1) >= STALL_STEPS:
                return False
            if not time.monotonic() <= deadline:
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


SHORTCUT_TRIES = (
    45  # shortcut smoothing: candidate segments tried (R20: fixed, repeatable; the wall cap backs it up)
)
SHORTCUT_STEP = (
    0.005  # rad, max-joint step between the checked samples of a candidate segment (= v_max * IK_DT)
)


def _shortcut(
    scene: Scene, path: np.ndarray, limits: Limits, deadline: float, floors: np.ndarray | None = None
) -> np.ndarray:
    """R17 shortcut smoothing: try replacing path[i..j] by the straight joint segment (the whole path first, then random
    pairs, seeded) and keep it only if its samples, SHORTCUT_STEP apart, pass: joint limits (widened to the start, as in
    the solve), the R15 table rule at margin + SOLVER_PAD on the segment (given the running maximum before it), the R15
    rule at margin over the whole new path, and the per-pair floors (floors: path_floors; None = R14). Stops after
    SHORTCUT_TRIES or at the deadline
    and returns the path so far (never a partial path: every kept piece passed)."""
    rng = np.random.default_rng(0)
    lo = np.minimum(scene.arm_range[:, 0], path[0, scene.arm_qadr])
    hi = np.maximum(scene.arm_range[:, 1], path[0, scene.arm_qadr])
    table_cap = limits.margin + SOLVER_PAD + VERIFY_CAP_PAD
    pair_cap = scene.pair_floors(limits).max() + VERIFY_CAP_PAD
    d = np.array([scene.table_distances(q, table_cap) for q in path])
    for t in range(SHORTCUT_TRIES):
        if not time.monotonic() <= deadline or len(path) < 3:
            break
        i, j = (0, len(path) - 1) if t == 0 else np.sort(rng.choice(len(path), 2, replace=False))
        arms = path[i : j + 1, scene.arm_qadr]
        # gain in the Euclidean joint norm: a bang-bang path can be max-joint-norm straight while the other joints wiggle
        if (
            j - i < 2
            or not np.linalg.norm(arms[-1] - arms[0])
            < np.linalg.norm(np.diff(arms, axis=0), axis=1).sum() - 1e-6
        ):
            continue
        n = max(math.ceil(np.abs(arms[-1] - arms[0]).max() / SHORTCUT_STEP), 1)
        seg = path[i] + np.linspace(0, 1, n + 1)[1:-1, None] * (
            path[j] - path[i]
        )  # non-arm entries stay exact
        if not ((seg[:, scene.arm_qadr] >= lo) & (seg[:, scene.arm_qadr] <= hi)).all():
            continue
        d_seg = np.array([scene.table_distances(q, table_cap) for q in seg]).reshape(len(seg), d.shape[1])
        new_d = np.vstack([d[: i + 1], d_seg, d[j:]])
        if table_rule_violation(
            np.vstack([d[: i + 1].max(0), d_seg]), limits.margin + SOLVER_PAD, limits.start_min
        ) or table_rule_violation(new_d, limits.margin, limits.start_min):
            continue
        if any(scene.self_collision(q, limits, scene.pair_distances(q, pair_cap), floors) for q in seg):
            continue
        path, d = np.vstack([path[: i + 1], seg, path[j:]]), new_d
    return path


LIFT_OUT_DY = 0.05  # m, out: palms sideways away from the hips
LIFT_SPREAD = 0.05  # m, up: extra sideways spread when stuck
LIFT_SPREADS = 3  # at most this many spreads
LIFT_ABOVE = 0.08  # m, over-the-table height above the highest goal palm
LIFT_SIDE_MARGIN = 0.18  # m, table distance kept in out and up (a geom already closer keeps its start distance)
LIFT_BODY_MIN = 0.03  # m, arm/hand-body floor on the whole lift path (ALLOWED_BODY_PAIRS keep their own)
FIST_SPLIT_DZ = 0.10  # m, the hands switch once both palms are this far above their start height
FIST_SWEEP_PAD = 0.003  # m, the closing sweep must clear every floor by this much
LIFT_TOL = 0.01  # m, a palm phase ends when every palm is this close to its target
LIFT_POSTURE_STALL = 200  # IK steps without STALL_PROGRESS in the final posture phase: refuse
LIFT_SWITCH_EVERY = 5  # IK steps between fist-switch tests (11 samples of the closing motion)


def lift_path(
    scene: Scene,
    q_low: np.ndarray,
    arms_high: np.ndarray,
    hands_high: np.ndarray,
    limits: Limits,
    deadline: float,
    marks: list | None = None,
) -> tuple[np.ndarray, int]:
    """User 12-10: the path from q_low (arms low, hands as in q_low) to arms_high (within GOAL_TOL) as (K, nq) rows, and
    the row where the hands switch to hands_high. A fixed sequence of palm moves solved with mink (the _ik_problem
    limits and freezing): out (LIFT_OUT_DY sideways), up (straight up to the highest goal palm + LIFT_ABOVE; spread
    LIFT_SPREAD sideways when stuck, at most LIFT_SPREADS times), over (above the goal palms), down (onto them), then the
    joint posture to arms_high. In out and up every geom keeps min(LIFT_SIDE_MARGIN, max(d_start - TABLE_TOL, margin +
    SOLVER_PAD)) from the table, after that margin + SOLVER_PAD; arm/hand-body pairs keep LIFT_BODY_MIN throughout
    (path_floors of the lift path's ends: a pair under it at q_low or the end keeps min(ends) - SELF_SLACK). The
    hands close (switch) once both palms are FIST_SPLIT_DZ up and the whole closing motion at those arms clears every
    floor + FIST_SWEEP_PAD (tested every LIFT_SWITCH_EVERY steps). marks (if given) is filled with the phase marks
    (name, row, residual m). No shortcut smoothing. Raises Refused("lift: ..." |
    "timeout")."""
    import mink

    lim = dataclasses.replace(limits, body_min=max(limits.body_min, LIFT_BODY_MIN))
    arm_dof = scene.robot.vadr[15:29]
    q_high = q_low.copy()
    q_high[scene.arm_qadr] = arms_high
    palm = scene.robot.palm
    kin = scene.robot.kin

    def palms(q):
        kin.qpos[:] = q
        scene._mj.mj_kinematics(scene.m, kin)
        return {s: kin.xpos[palm[s]].mean(0).copy() for s in palm}

    p_low, p_high = palms(q_low), palms(q_high)
    z_top = max(p[2] for p in p_high.values()) + LIFT_ABOVE
    d0 = scene.table_distances(q_low)
    q_end = q_high.copy()
    q_end[scene.hand_qadr] = hands_high
    floors = path_floors(scene, lim, q_low, q_end)  # user 12-11: from the lift path's own ends, on LIFT_BODY_MIN
    side = _ik_problem(
        scene, q_low, lim, np.minimum(LIFT_SIDE_MARGIN, np.maximum(d0 - TABLE_TOL, lim.margin + SOLVER_PAD)), floors
    )
    norm = _ik_problem(scene, q_low, lim, floors=floors)
    m = side[0]
    tasks = {
        s: [mink.FrameTask(m.body(b).name, "body", position_cost=1.0, orientation_cost=0.0) for b in palm[s]]
        for s in palm
    }
    lean = mink.PostureTask(m, cost=VIA_POSTURE_COST)
    lean.set_target(q_high)
    post = mink.PostureTask(m, cost=1.0)
    post.set_target(q_high)
    cfg = mink.Configuration(m, q_low.copy())
    path, switch = [q_low.copy()], []
    marks = [] if marks is None else marks
    h0 = q_low[scene.hand_qadr].copy()
    floors = floors + FIST_SWEEP_PAD

    def sweep_ok(q):
        for f in np.linspace(0, 1, 11):
            r = q.copy()
            r[scene.hand_qadr] = h0 + f * (hands_high - h0)
            if (scene.pair_distances(r) < floors).any() or scene.table_distances(r).min() < lim.margin + FIST_SWEEP_PAD:
                return False
        return True

    def step(task_list, prob):
        if time.monotonic() > deadline:
            raise Refused("timeout")
        v = mink.solve_ik(cfg, task_list, IK_DT, "daqp", limits=prob[1], constraints=prob[2])
        q = cfg.q.copy()
        q[scene.arm_qadr] += v[arm_dof] * IK_DT
        if (
            not switch
            and len(path) % LIFT_SWITCH_EVERY == 0
            and min(palms(q)[s][2] - p_low[s][2] for s in p_low) >= FIST_SPLIT_DZ
            and sweep_ok(q)
        ):
            q[scene.hand_qadr] = hands_high
            switch.append(len(path))
        cfg.update(q)
        path.append(q)

    def go(name, target, prob):
        for s in tasks:
            for t in tasks[s]:
                t.set_target(mink.SE3.from_translation(target[s]))
        best, since = np.inf, 0
        while True:
            err = max(np.linalg.norm(cfg.data.xpos[palm[s]].mean(0) - target[s]) for s in tasks)
            since = since + 1 if err >= best - STALL_PROGRESS else 0
            if err < LIFT_TOL or since >= STALL_STEPS:
                marks.append((name, len(path), round(float(err), 4)))
                return err < LIFT_TOL
            best = min(best, err)
            step([*tasks["left"], *tasks["right"], lean], prob)

    out = {"left": 1.0, "right": -1.0}
    go("out", {s: p_low[s] + [0, LIFT_OUT_DY * out[s], 0] for s in tasks}, side)
    here = {s: cfg.data.xpos[palm[s]].mean(0).copy() for s in tasks}
    for k in range(LIFT_SPREADS + 1):
        if go(f"up{k}", {s: np.array([here[s][0], here[s][1], z_top]) for s in tasks}, side):
            break
        here = {s: here[s] + [0, LIFT_SPREAD * out[s], 0] for s in tasks}
    go("over", {s: np.array([p_high[s][0], p_high[s][1], z_top]) for s in tasks}, norm)
    go("down", p_high, norm)
    best, since = np.inf, 0
    while (err := np.abs(cfg.q[scene.arm_qadr] - arms_high).max()) > GOAL_TOL:
        if err < best - STALL_PROGRESS:
            best, since = err, 0
        else:
            since += 1
        if since >= LIFT_POSTURE_STALL:
            raise Refused(f"lift: posture stalled at {err:.3f} rad; {marks}")
        step([post], norm)
    marks.append(("posture", len(path), 0.0))
    if not switch:
        raise Refused(f"lift: the hands never closed; {marks}")
    return np.array(path), switch[0]


PATH_FPS = 30  # Hz, the played path
DENSE_HZ = 200  # verify: check rate
DENSE_STEP = 0.005  # m, verify: largest arm/hand geom travel between two checks
VERIFY_CAP_PAD = 0.01  # m, verify: distances computed up to threshold + this; larger ones read as the cap
RETIME_DS = 0.005  # rad, retime: speed-profile grid step along the path
RETIME_TRIES = 40  # retime: profile passes that may lower the speed at corners
ENCODE_THREADS = 8  # encoder rows run in parallel (one ONNX run per row, ~4 ms)


def retime(
    path, v_max: float, a_max: float, hold_s: float, fps: float = PATH_FPS, min_s: float = 0.0
) -> np.ndarray:
    """Time a geometric path [K, J] at fps, keeping its geometry: arc length s in the max-joint norm (|dq_j/ds| <= 1), a
    speed profile on s that starts and ends at rest with |ds/dt| <= v_max and |d2s/dt2| <= a_max (forward/backward
    pass), uniformly slowed down to at least min_s of motion, and hold_s at both ends. The first and last rows are the
    path's own. The path's corners (IK active-set changes, via-point switches) add acceleration the profile on s does not
    see: wherever the sampled acceleration is over a_max, the speed there is lowered (the corner part scales with speed
    squared) and the profile is redone, at most RETIME_TRIES times, else Refused("retime")."""
    path = np.asarray(path, float)
    if path.ndim != 2 or not len(path) or not np.isfinite(path).all():
        raise Refused("retime: the path must be finite [K, J]")
    step = np.abs(np.diff(path, axis=0)).max(1)
    knots, path = np.r_[0.0, np.cumsum(step[step > 0])], path[np.r_[True, step > 0]]
    length = knots[-1]
    # profile grid: the knots plus points every RETIME_DS, at least one inside (both ends are at rest)
    grid = np.unique(np.r_[knots, np.linspace(0, length, max(math.ceil(length / RETIME_DS), 2) + 1)])
    ds = np.diff(grid)
    v, a = v_max * (1 - 1e-9), a_max * (1 - 1e-9)  # 1e-9: float rounding stays under the caps
    cap = np.full(len(grid), v)
    cap[[0, -1]] = 0.0
    hold = math.ceil(hold_s * fps - 1e-9)
    for _ in range(RETIME_TRIES):
        speed = cap.copy()
        for i in range(1, len(grid)):
            speed[i] = min(speed[i], math.sqrt(speed[i - 1] ** 2 + 2 * a * ds[i - 1]))
        for i in range(len(grid) - 2, -1, -1):
            speed[i] = min(speed[i], math.sqrt(speed[i + 1] ** 2 + 2 * a * ds[i]))
        # constant acceleration on each piece
        t_grid = np.r_[0.0, np.cumsum(2 * ds / (speed[:-1] + speed[1:]))]
        total = t_grid[-1]
        n = math.ceil(max(total, min_s) * fps - 1e-9)
        s = np.interp(total * np.arange(n + 1) / max(n, 1), t_grid, grid)  # n / fps s: a uniform slow-down
        s[-1] = length
        motion = np.column_stack([np.interp(s, knots, path[:, j]) for j in range(path.shape[1])])
        out = np.vstack([np.repeat(path[:1], hold, 0), motion, np.repeat(path[-1:], hold, 0)])
        vel = np.abs(np.diff(out, axis=0)).max() * fps
        acc = np.abs(np.diff(out, 2, axis=0)).max(1) * fps**2
        if vel <= v_max and acc.max() <= a_max:
            return out
        for k in np.flatnonzero(~(acc <= a)):  # out row k + 1 is the centre of the over-cap second difference
            m = k + 1 - hold
            near = (grid >= s[max(m - 1, 0)]) & (grid <= s[min(m + 1, n)])
            cap[near] = np.minimum(cap[near], speed[near] * 0.9 * math.sqrt(a / acc[k]))
    raise Refused(
        f"retime: acceleration {acc.max():.2f} rad/s2 still over the cap {a_max} after {RETIME_TRIES} tries"
    )


def hand_rule(lim: Limits) -> tuple[float, float, float, float]:
    """(margin, start_min, tol, floor) of the R15 rule for a "hands" path: no geom drops more than hand_table_tol under
    min(its running max, margin) unless it stays >= hand_floor (user 12-11), never under start_min."""
    return lim.margin - lim.hand_table_tol, lim.start_min, lim.hand_table_tol, lim.hand_floor


def verify(
    scene: Scene,
    q0: np.ndarray,
    arms_t,
    hands_t,
    limits: Limits,
    fps: float = PATH_FPS,
    hand: bool = False,
    goal_contact: bool = False,
) -> dict:
    """THE final check of a timed path: exactly the arms and hands that will be sent, on the full-state model q0.
    Start at the measured state, joint limits (the measured start may sit outside, as validated), speed and
    acceleration caps at fps on every arm and hand joint; then, linearly interpolated at DENSE_HZ and subdivided until no
    arm/hand geom moves more than DENSE_STEP between checks: the R15 per-geom table rule (table_rule_violation) and the
    per-pair self-collision floors (path_floors of q0 and the last row) at every check, with no tolerance beyond
    theirs (hand: a "hands"
    path, R15 per hand_rule). Raises
    Refused("verify: ..."); returns the clearances (capped VERIFY_CAP_PAD over margin / the largest floor: a value
    at the cap means "at least that") and the speed and acceleration reached."""
    x = np.c_[np.asarray(arms_t, float), np.asarray(hands_t, float)]
    n = len(x)
    if np.shape(arms_t) != (n, 14) or np.shape(hands_t) != (n, 14) or n < 3 or not np.isfinite(x).all():
        raise Refused("verify: arms and hands must be finite [N, 14] each, N >= 3")
    x0 = np.r_[q0[scene.arm_qadr], q0[scene.hand_qadr]]
    if not np.abs(x[0] - x0).max() <= 1e-9:
        raise Refused("verify: the path does not start at the measured state")
    rng = np.r_[scene.arm_range, scene.hand_range]
    if not ((x >= np.minimum(rng[:, 0], x0)) & (x <= np.maximum(rng[:, 1], x0))).all():
        raise Refused("verify: joint limit")
    speed = np.abs(np.diff(x, axis=0)).max() * fps
    acc = np.abs(np.diff(np.vstack([x[:1], x, x[-1:]]), 2, axis=0)).max() * fps**2  # at rest before and after
    if not speed <= limits.v_max:
        raise Refused(f"verify: joint speed {speed:.3f} rad/s (max {limits.v_max})")
    if not acc <= limits.a_max:
        raise Refused(f"verify: joint acceleration {acc:.3f} rad/s2 (max {limits.a_max})")

    mj, kin = scene._mj, scene.robot.kin

    def configs(u):  # u: fractional sample index -> full qpos rows
        i = np.minimum(u.astype(int), n - 2)
        xs = x[i] + (u - i)[:, None] * (x[i + 1] - x[i])
        q = np.repeat(q0[None], len(u), 0)
        q[:, scene.arm_qadr], q[:, scene.hand_qadr] = xs[:, :14], xs[:, 14:]
        return q

    rbound = scene.m.geom_rbound[scene.table_geoms]

    def travel(
        qs,
    ):  # bound on any point's travel per geom between consecutive rows: centre + rbound * rotation angle
        pos = np.empty((len(qs), len(scene.table_geoms), 3))
        rot = np.empty((len(qs), len(scene.table_geoms), 3, 3))
        for k, q in enumerate(qs):
            kin.qpos[:] = q
            mj.mj_kinematics(scene.m, kin)
            pos[k] = kin.geom_xpos[scene.table_geoms]
            rot[k] = kin.geom_xmat[scene.table_geoms].reshape(-1, 3, 3)
        cos = (np.einsum("tgij,tgij->tg", rot[:-1], rot[1:]) - 1) / 2  # trace(R1^T R2) = 1 + 2 cos(angle)
        angle = np.arccos(np.clip(cos, -1, 1))
        return (np.linalg.norm(np.diff(pos, axis=0), axis=2) + rbound * angle).max(1)

    u = np.linspace(0, n - 1, math.ceil((n - 1) / fps * DENSE_HZ) + 1)
    for _ in range(10):
        qs = configs(u)
        moved = travel(qs)
        over = np.flatnonzero(~(moved <= DENSE_STEP))
        if not len(over):
            break
        extra = [np.linspace(u[i], u[i + 1], math.ceil(moved[i] / DENSE_STEP) + 1)[1:-1] for i in over]
        u = np.sort(np.r_[u, *extra])
    else:
        raise Refused("verify: could not subdivide the path to the dense step")

    # distances capped just above every threshold: the table rule and the floors give the same verdicts as uncapped
    table_cap = limits.margin + VERIFY_CAP_PAD
    pair_cap = scene.pair_floors(limits).max() + VERIFY_CAP_PAD
    floors = path_floors(scene, limits, q0, configs(np.array([n - 1.0]))[0], goal_contact)  # user 12-11, 12-14
    table = np.empty((len(qs), len(scene.table_geoms)))
    pairs = np.empty((len(qs), len(scene.self_pairs)))
    for k, q in enumerate(qs):
        table[k], pairs[k] = scene.table_distances(q, table_cap), scene.pair_distances(q, pair_cap)
        if why := scene.self_collision(q, limits, pairs[k], floors):
            raise Refused(f"verify: self-collision at {u[k] / fps:.3f} s: {why}")
    rule = hand_rule(limits) if hand else (limits.margin, limits.start_min, TABLE_TOL)
    if why := table_rule_violation(table, *rule, names=scene.table_names):
        raise Refused(f"verify: {why}")
    return {
        "min_table": float(table.min()),
        "min_body": float(pairs[:, ~scene.left_right].min()),
        "min_arm_arm": float(pairs[:, scene.left_right].min()),
        "max_speed": float(speed),
        "max_acc": float(acc),
        "n_checked": len(qs),
    }


@dataclass
class PlanResult:
    request_id: int
    ok: bool
    reason: str
    arms: np.ndarray  # [N, 14] at fps
    hands: np.ndarray  # [N, 14] at fps, command order
    tokens: np.ndarray  # [N, 64]; (0, 64) for a hand path (the held token is kept)
    fps: float
    stats: dict


def stance_lower(req: PlanRequest, waist=None) -> np.ndarray:
    """Lower body (15, motor order) a planned token holds: the take-over legs and an upright (nominal) waist, or the given
    waist. User 12-11: with nominal legs NVIDIA's stance (a leg 0.38 rad off) made a held token turn the planted robot in
    place (gate sim -0.49 deg/s, deploy sim -0.65 deg/s at the init pose). The measured waist on the path (+0.15 rad,
    leaned) brought the fingers under their hip floors (deploy sim c3), so the path keeps the waist upright and only the
    hold token after the path takes the measured waist (hold_token_for)."""
    from sonic_targets import NOMINAL_BODY

    return np.r_[req.takeover.legs, NOMINAL_BODY[12:15] if waist is None else waist]


HOLD_SWITCH_S = 1.0  # s, linear token blend from an arm path's last token to the hold token


def hold_token_for(req: PlanRequest, arms, hands, encoder) -> np.ndarray:
    """Hold token at the end of a startup or return (64): the request's hold_token (the streamer sends the one of its
    startup), else the path's last row encoded with the take-over legs and the measured waist. Gate sim, deploy-sim c5
    start, 30 s hold at the init pose: -0.08 deg/s (upright-waist path token: +0.36, nominal legs+waist: -0.34)."""
    if req.hold_token is not None:
        hold = np.asarray(req.hold_token, np.float32)
        if hold.shape != (64,) or not np.isfinite(hold).all():
            raise Refused("hold_token: must be 64 finite values")
        return hold
    return encode_path(arms[-1:], hands[-1:], encoder, stance_lower(req, req.state.body_q[12:15]))[0][-1]


def encode_path(arms, hands, encoder=None, lower=None):
    """SONIC tokens [N, 64] for a 30 Hz joint path (build_encoder_inputs, no slew limit) and the encoder report.
    encoder: a SonicEncoder to reuse (built here when None). lower: stance_lower(req), or None for the nominal stance."""
    from sonic_roundtrip_audit import CONVERTER_XML, MODEL
    from sonic_targets import SonicEncoder, build_encoder_inputs, load_joint_limits

    encoder = encoder or SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    inputs, _, report = build_encoder_inputs(
        np.c_[arms, hands],
        load_joint_limits(CONVERTER_XML),
        arm_speed_limit=None,
        hand_speed_limit=None,
        fps=PATH_FPS,
        lower=lower,
    )
    with ThreadPoolExecutor(ENCODE_THREADS) as pool:  # the ONNX session is thread-safe
        parts = pool.map(encoder.encode, np.array_split(inputs, min(ENCODE_THREADS, len(inputs))))
        return np.concatenate(list(parts)), report


def _lift_plan(scene: Scene, q0, goal, kind: str, limits: Limits, deadline: float, stats: dict, end_hands=None):
    """arms and hands rows of a startup or descent (user 12-10): [arm segment, hands-only segment with the arms held, arm
    segment], the segments retimed separately (the arms stop at the switch). Startup: open hands (as held) -> FIST_HANDS.
    Descent: the lift path built from the goal (low, fist) up to the start (fist, as held), reversed, then the exact start
    prepended like solve_path's backward branch; fist -> end_hands (the take-over hands, user 12-14: open hands at
    NVIDIA's stance put the thumbs into the hips). A descent whose start has a table geom under
    margin + SOLVER_PAD (a trial-end cleanup) first retreats straight up (_retreat, as solve_path does) and the lift path
    runs from the retreat end; the two are joined and verified as one path. stats["lift"]: the phase marks (name, row,
    residual; rows of the path as built, a descent upward from the goal), "switch_path_row" (the same, in the played
    path before re-timing) and "switch_row" (the first row of the hands-only segment in the played arms/hands)."""
    hands0 = q0[scene.hand_qadr].copy()
    marks = []
    q_low = q0.copy()
    if kind == "descent":
        pre = q0[None]
        if not (scene.table_distances(q0) >= limits.margin + SOLVER_PAD).all():
            pre = _retreat(scene, q0, limits, deadline)
        q_start = pre[-1]
        h_end = hands0 if end_hands is None else np.asarray(end_hands, float)
        q_low[scene.arm_qadr], q_low[scene.hand_qadr] = goal, h_end
        up, switch = lift_path(
            scene, q_low, np.clip(q_start[scene.arm_qadr], *scene.arm_range.T), hands0, limits, deadline, marks
        )
        path = np.vstack([pre, up[::-1]])
        k, h1, h2 = len(pre) + len(up) - 1 - switch, hands0, h_end
    else:
        path, switch = lift_path(scene, q_low, goal, FIST_HANDS, limits, deadline, marks)
        k, h1, h2 = switch, hands0, FIST_HANDS
    a0 = q0[scene.arm_qadr]  # IK steps may land 1e-16 past a limit: clip into the range, widened to the measured start
    arm = np.clip(path[:, scene.arm_qadr], np.minimum(scene.arm_range[:, 0], a0), np.maximum(scene.arm_range[:, 1], a0))
    rt = lambda p: retime(p, limits.v_max, limits.a_max, limits.hold_s, PATH_FPS)  # noqa: E731
    a1, a2 = rt(arm[: k + 1]), rt(np.vstack([arm[k:], goal]))
    hp = retime(np.array([h1, h2]), limits.v_max, limits.a_max, limits.hold_s, PATH_FPS, limits.hand_path_s)
    stats["lift"] = {"marks": marks, "switch_path_row": int(k), "switch_row": len(a1), "rows": len(path)}
    arms = np.vstack([a1, np.tile(a1[-1], (len(hp), 1)), a2])
    hands = np.vstack([np.tile(h1, (len(a1), 1)), hp, np.tile(h2, (len(a2), 1))])
    return arms, hands


def plan(req: PlanRequest, encoder=None, allow_v_max: float = Limits.v_max, gate=None) -> PlanResult:
    """validate -> path ("return": solve_path + the exact goal, hands held at hands_cmd; "startup"/"descent": the lift
    path with a hands-only segment (_lift_plan); "hands": straight hands_cmd -> goal over >= hand_path_s, arms held) -> retime -> verify -> encode (arm kinds) -> gate (if given:
    gate(req, result, encoder=encoder) -> PlanResult, e.g. closed_loop_gate.close_loop). Never raises: a refusal or any
    error gives ok=False and empty arrays. encoder: a SonicEncoder to reuse (built here when None and needed)."""
    t_start = time.monotonic()
    try:
        lim = req.limits
        if problems := limits_problems(lim, allow_v_max) or table_problems(
            req.table
        ):  # R16: before the Scene
            raise Refused("; ".join(problems))
        scene = Scene(req.table)
        validate(req, scene, allow_v_max)
        q0 = scene.set_state(req.state, req.takeover)
        arms0, hands0 = req.state.body_q[15:29], req.state.hands_cmd
        stats = {}
        if req.kind == "hands":
            goal = np.clip(np.asarray(req.goal, float), *scene.hand_range.T)  # R9
            hands = retime(
                np.array([hands0, goal]), lim.v_max, lim.a_max, lim.hold_s, PATH_FPS, lim.hand_path_s
            )
            arms = np.tile(arms0, (len(hands), 1))
        elif req.kind in ("startup", "descent"):
            goal = np.clip(np.asarray(req.goal, float), *scene.arm_range.T)  # R9
            t = time.monotonic()
            arms, hands = _lift_plan(scene, q0, goal, req.kind, lim, t_start + lim.wall_s, stats, descent_hands(req))
            stats["solve_s"] = time.monotonic() - t
        else:
            goal = np.clip(np.asarray(req.goal, float), *scene.arm_range.T)  # R9
            t = time.monotonic()
            path = solve_path(scene, q0, goal, lim, info=stats)
            raw = stats.pop("unsmoothed")
            stats["solve_s"] = time.monotonic() - t

            def timed(p):
                """solve_path stops within GOAL_TOL of the goal: append the exact goal, verified like the rest."""
                arms = retime(
                    np.vstack([p[:, scene.arm_qadr], goal]), lim.v_max, lim.a_max, lim.hold_s, PATH_FPS
                )
                return arms, np.tile(hands0, (len(arms), 1))

        t = time.monotonic()
        if req.kind == "hands":
            stats.update(verify(scene, q0, arms, hands, lim, PATH_FPS, hand=True))
        elif req.kind in ("startup", "descent"):
            stats.update(verify(scene, q0, arms, hands, lim, PATH_FPS, goal_contact=req.kind == "descent"))
        else:
            try:
                arms, hands = timed(path)
                stats.update(verify(scene, q0, arms, hands, lim, PATH_FPS), smoothed=True)
            except Refused as e:  # the smoothed path failed: use the unsmoothed one, verified the same way
                stats.update(smoothed=False, smoothed_refused=e.reason)
                arms, hands = timed(raw)
                stats.update(verify(scene, q0, arms, hands, lim, PATH_FPS))
        stats["verify_s"] = time.monotonic() - t
        tokens = np.zeros((0, 64), np.float32)
        if req.kind != "hands":
            t = time.monotonic()
            tokens, report = encode_path(arms, hands, encoder, stance_lower(req))
            if req.kind in ("startup", "return"):
                hold = hold_token_for(req, arms, hands, encoder)
                stats.update(hold_token=hold.tolist(), hold_switch_s=HOLD_SWITCH_S)
            stats["encode_s"] = time.monotonic() - t
            stats["encoder_clipped"] = report[
                "clipped_values"
            ]  # a start up to LIMIT_TOL outside the range is clipped
        path_rad = float(np.abs(np.diff(np.c_[arms, hands], axis=0)).max(1).sum())  # max-joint norm
        stats.update(
            n_rows=len(arms),
            duration_s=len(arms) / PATH_FPS,
            path_rad=path_rad,
            plan_s=time.monotonic() - t_start,
        )
        stats["gated"] = False  # R25: True only from a closed-loop gate that ran and passed
        res = PlanResult(req.request_id, True, "ok", arms, hands, tokens, PATH_FPS, stats)
        return res if gate is None else gate(req, res, encoder=encoder)
    except Refused as e:
        reason = e.reason
    except Exception as e:  # noqa: BLE001 - plan() never raises: any error is a refusal
        reason = f"error: {type(e).__name__}: {e}"
    empty = np.zeros((0, 14))
    return PlanResult(
        getattr(req, "request_id", -1),
        False,
        reason,
        empty,
        empty.copy(),
        np.zeros((0, 64), np.float32),
        PATH_FPS,
        {},
    )
