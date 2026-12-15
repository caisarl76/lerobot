"""Closed-loop gate for planned arm and hand paths (spec "Closed-loop gate and correction", user 2026-12-04).

A kinematically verified path is not enough: SONIC tracks it loosely (constant arm offsets at holds, pelvis yaw while
the arms move). Before a segment is sent, its exact tokens and hands run through the decoder+physics harness of
sonic_table_startup.check (sonic_roundtrip_audit Robot.step + Decoder, the same 50 Hz look-ahead interpolation as
play()), from the request's measured pose, with the table in the take-over frame (arm_motion_planner.Scene: the robot
turns by yaw - take-over yaw, the table stays). The 2 s warm-up hold is not judged (user 2026-12-04): the reached
motion must pass the gate from the 0.5 s blend into the path, over the path and the end hold; and at the warm-up end
every arm and hand geom must be within MISMATCH_M of where it is in the measured pose ("sim mismatch" otherwise).
Fixed passes, not a time budget (the result must not depend on CPU load): full speed pass 0 and one correction pass
(commanded arms += planned - reached, clipped to the joint range and the speed and acceleration caps; the kinematic
verify stays on the planned path), then the same at half speed, stopping at the first pass that passes; then a
refusal with the reached numbers. A wall-time backstop (BACKSTOP_S) refuses ("time") inside the client's 40 s
timeout: it counts plan()'s own time (stats plan_s) and the predicted length of the next step.

Addition to the check harness: the Dex3 fingers are position-controlled here (a PD on their torque motors to the
commanded hands, as the real hands are). check leaves them unactuated; simulate(finger_pd=False) matches check exactly.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

import numpy as np

HOLD_S = 2.0  # start hold (held token) and end hold, s
BLEND_S = 0.5  # held token -> first path token (the streamer's blend into an arm path)
TICK_HZ = 50
# gate (spec, no tolerance beyond these)
REACHED_TABLE_MIN = 0.015  # m, every arm, hand and finger geom
FOOT_CONTACTS = 8
FEET_MOVED_MAX = 0.04  # m (user 12-10: 1 -> 4 cm)
TILT_MAX_DEG = 5.0  # strictly below
REACHED_SPEED_MAX = 1.5  # rad/s, arm joints over SPEED_WINDOW_S windows
SPEED_WINDOW_S = 0.1
TABLE_CAP = 0.05  # m: reached table distances are computed up to this (larger read as the cap)
FINGER_KP, FINGER_KD = 2.0, 0.1  # Nm/rad, Nm s/rad: finger PD on the scene's hand torque motors
SMOOTH_ROWS = 9  # correction: moving average over 0.3 s
CORRECTIONS = 1  # correction passes per speed: pass 0 + pass 1 at full speed, then at half speed (user 12-04)
# s from the plan() start to the predicted end of the next gate step, else "time" (the client waits 40 s). Measured 12-04,
# gap 0.20, every pass run: plan 2.9 s, passes 6.6 / 7.1 / 8.1 / 9.3 s (0.4 s wall per simulated s), re-time 1.7 s:
# the 4th pass ends at 37.2 s (predicted 36.0 s)
BACKSTOP_S = 37.0
HALF_RETIME_S = 3.0  # s, predicted half_speed_result time (measured 1.5-1.7 s, a lift plan 2.5 s: 12-10)
MISMATCH_M = 0.02  # m: an arm/hand geom this far from the measured pose at the warm-up end -> "sim mismatch"
# Deploy sim only (arm_motion_service --sim-feet-tol, user 12-14): {"mismatch_m": m, "contacts": n}. After the NVIDIA
# deploy in MuJoCo drifts (legs 0.11 rad off the take-over legs; the real G1 did not drift), the gate sim lifts a foot
# corner from the measured pose (8 -> 6 contacts) and the arms drift 1.3-7.5 cm over the warm-up. With it, the start
# may be that far off, and the judged ticks need min(8, max(n, contacts at the warm-up end)) contacts (a path may not
# lose more). Empty for the robot.
SIM_START: dict = {}
DECODER_THREADS = 4


def load_encoder():
    from sonic_roundtrip_audit import MODEL
    from sonic_targets import SonicEncoder

    return SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")


def pose_token(arms, encoder) -> np.ndarray:
    """Token of the nominal standing body with these arms held still (stands in for the planner token offline)."""
    from sonic_roundtrip_audit import DEFAULT, Robot, generic_encoder_inputs

    body = DEFAULT.copy()
    body[15:29] = arms
    return encoder.encode(generic_encoder_inputs(body[None], 50, Robot().limits)[0])[
        0
    ]  # as check's stance token


@dataclass
class Reached:
    t: np.ndarray  # [T] s from the sim start, one per 50 Hz tick
    phase: np.ndarray  # [T] "hold" | "blend" | "segment" | "end"
    row: np.ndarray  # [T] fractional 30 Hz path row (segment), last row (end), nan before
    arms: np.ndarray  # [T, 14]
    hands: np.ndarray  # [T, 14]
    table: np.ndarray  # [T, G] per-geom table distance, m (capped at TABLE_CAP)
    pairs: np.ndarray  # [T, P] self-pair distances, m (capped just above the largest floor)
    floor_contacts: np.ndarray  # [T]
    feet_moved: np.ndarray  # [T] largest foot geom travel since the sim start, m
    tilt: np.ndarray  # [T] deg
    table_names: list
    pair_names: list
    floors: np.ndarray  # [P] the path's self floors (arm_motion_planner.path_floors)
    end_state: dict  # the reached state after the end hold: body_q [29], base_quat [4], hands [14] (measured)
    path_start: dict  # legs [12] and yaw (deg) when the path starts (after the start hold and the blend)
    # (geom, m): the arm/hand geom farthest from its place in the measured pose at the warm-up end
    mismatch: tuple = ("", 0.0)


class FingerPD:
    """PD on the scene's Dex3 torque motors toward the commanded hands (command order; hand_qadr = Scene.hand_qadr)."""

    def __init__(self, m, hand_qadr):
        jid = [m.jnt_qposadr.tolist().index(a) for a in hand_qadr]
        self.qadr, self.vadr = np.asarray(hand_qadr), m.jnt_dofadr[jid]
        act = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.act = np.array([act[j] for j in jid])
        self.lim = m.actuator_ctrlrange[self.act].T

    def __call__(self, d, hands) -> None:
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        d.ctrl[self.act] = np.clip(FINGER_KP * (hands - q) - FINGER_KD * dq, *self.lim)


class Sim:
    """One decoder+physics run on the Scene model (robot + table in the take-over frame)."""

    def __init__(self, req, finger_pd: bool = True):
        import mujoco
        from arm_motion_planner import Scene, path_floors, request_ends

        self.mj, self.req, self.finger_pd = mujoco, req, finger_pd
        self.scene = scene = Scene(req.table)
        rob = scene.robot
        # user 12-11: the plan's per-pair path floors (from the request's start and goal), not the plain R14 floors;
        # before the placement below (set_state writes the model's data)
        self.floors = path_floors(scene, req.limits, *request_ends(req, scene), goal_contact=req.kind == "descent")
        self.pair_cap = float(scene.pair_floors(req.limits).max()) + 0.01
        q0 = scene.set_state(req.state, req.takeover)  # measured pose, pelvis on the floor
        q0[scene.hand_qadr] = (
            req.state.hands_meas
        )  # the fingers start where they were measured (not the command)
        mujoco.mj_resetData(scene.m, rob.d)
        rob.d.qpos[:] = q0
        self.q0 = q0
        mujoco.mj_forward(scene.m, rob.d)
        self.dec = _decoder()
        _warm(self.dec, rob)
        self.fingers = FingerPD(scene.m, scene.hand_qadr)
        self.foot0 = rob.d.geom_xpos[rob.foot_geoms].copy()
        self.rec = {
            k: [] for k in ("phase", "row", "arms", "hands", "table", "pairs", "floor", "feet", "tilt")
        }

    def step(self, token, hands, phase: str, row: float = np.nan):
        from arm_motion_planner import tilt_deg

        rob, d = self.scene.robot, self.scene.robot.d
        if self.finger_pd:
            self.fingers(d, hands)
        rob.step(self.dec(token, *rob.state()))
        r, q = self.rec, d.qpos
        r["phase"].append(phase)
        r["row"].append(row)
        r["arms"].append(q[rob.qadr[15:29]].copy())
        r["hands"].append(q[self.scene.hand_qadr].copy())
        r["table"].append(self.scene.table_distances(q, TABLE_CAP))
        r["pairs"].append(self.scene.pair_distances(q, self.pair_cap))
        r["floor"].append(rob.floor_contacts())
        r["feet"].append(float(np.linalg.norm(d.geom_xpos[rob.foot_geoms] - self.foot0, axis=1).max()))
        r["tilt"].append(tilt_deg(q[3:7]))

    def state(self) -> dict:
        rob, d = self.scene.robot, self.scene.robot.d
        return {
            "body_q": d.qpos[rob.qadr].copy(),
            "base_quat": d.qpos[3:7].copy(),
            "hands": d.qpos[self.scene.hand_qadr].copy(),
        }

    def reached(self) -> Reached:
        r, s = self.rec, self.scene
        return Reached(
            np.arange(1, len(r["phase"]) + 1) / TICK_HZ,
            np.array(r["phase"]),
            np.array(r["row"], float),
            np.array(r["arms"]),
            np.array(r["hands"]),
            np.array(r["table"]),
            np.array(r["pairs"]),
            np.array(r["floor"]),
            np.array(r["feet"]),
            np.array(r["tilt"]),
            list(s.table_names),
            list(s.pair_names),
            self.floors,
            self.state(),
            getattr(self, "path_start", {}),
            getattr(self, "mismatch", ("", 0.0)),
        )

    def warmed_up(self) -> None:
        """End of the warm-up hold: note the arm/hand geom farthest from its place in the measured pose (same Scene, same
        frame), and measure foot travel from here (the warm-up is not judged)."""
        s, d = self.scene, self.scene.robot.d
        k = s.robot.kin
        k.qpos[:] = self.q0
        self.mj.mj_kinematics(s.m, k)
        dist = np.linalg.norm(d.geom_xpos[s.table_geoms] - k.geom_xpos[s.table_geoms], axis=1)
        g = int(np.argmax(dist))
        self.mismatch = (s.table_names[g], float(dist[g]))
        self.foot0 = d.geom_xpos[s.robot.foot_geoms].copy()


_DEC = None


def _decoder():
    """The check harness's Decoder, loaded once per process (150 MB), its session on DECODER_THREADS threads (8.9 ms
    -> 4.9 ms per call on the workstation; the decoder is ~80 % of the simulation time)."""
    global _DEC
    if _DEC is None:
        import onnxruntime as ort
        from sonic_roundtrip_audit import MODEL, Decoder

        dec = Decoder()
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = DECODER_THREADS, 1
        dec.s = ort.InferenceSession(
            str(MODEL / "model_decoder.onnx"), so, providers=["CPUExecutionProvider"]
        )
        _DEC = dec
    return _DEC


def _warm(dec, rob) -> None:
    """Decoder history as if the robot had been standing still at its current pose (the real robot is): joint
    positions, zero velocities, gravity from the base, and previous actions that hold the pose. A zero history (reset())
    means "previous action = default pose" and jolts the arms at the start."""
    from sonic_roundtrip_audit import DEFAULT, HIST, ISAAC_FROM_MOTOR, SCALE, gravity

    q, _, quat, _ = rob.state()
    hold = ((q - DEFAULT) / SCALE)[ISAAC_FROM_MOTOR]
    dec.reset()
    dec.h = {
        "ang": [np.zeros(3)] * HIST,
        "q": [q[ISAAC_FROM_MOTOR] - DEFAULT[ISAAC_FROM_MOTOR]] * HIST,
        "dq": [np.zeros(29)] * HIST,
        "act": [hold] * HIST,
        "g": [gravity(quat)] * HIST,
    }
    dec.last = hold.copy()


def start(req, first_token, hold_s: float = HOLD_S, finger_pd: bool = True) -> Sim:
    """Place the robot at the request's measured pose, hold its held token for hold_s, blend to first_token over
    BLEND_S (hands at the held command throughout)."""
    if req.held_token is None or np.shape(req.held_token) != (64,) or not np.isfinite(req.held_token).all():
        from arm_motion_planner import Refused

        raise Refused("gate: the request has no valid held_token (64 finite values)")
    held = np.asarray(req.held_token, np.float32)
    hands0 = req.state.hands_cmd
    sim = Sim(req, finger_pd)
    for _ in range(round(hold_s * TICK_HZ)):
        sim.step(held, hands0, "hold")
    sim.warmed_up()
    n = round(BLEND_S * TICK_HZ)
    for i in range(n):
        w = (i + 1) / n
        sim.step((1 - w) * held + w * first_token, hands0, "blend")
    return sim


def simulate(req, tokens, hands, hold_s: float = HOLD_S, finger_pd: bool = True, hold=None) -> Reached:
    """Reached motion of one segment: start hold, blend, the 30 Hz path played at 50 Hz with look-ahead linear
    interpolation (as sonic_table_startup.play and the streamer), end hold on the last row. hold (stats["hold_token"],
    user 12-11: the deploy's own token captured at the init pose): a HOLD_SWITCH_S blend from the last token to it
    ("switch", judged), and the end hold on it."""
    from sonic_table_startup import FPS

    tokens, hands = np.asarray(tokens, np.float32), np.asarray(hands, float)
    sim = start(req, tokens[0], hold_s, finger_pd)
    from arm_motion_planner import yaw_deg

    st = sim.state()
    sim.path_start = {"legs": st["body_q"][:12], "yaw": yaw_deg(st["base_quat"])}
    for x in np.arange(0, len(tokens) - 1, FPS / TICK_HZ):  # the loop of sonic_table_startup.play
        i = int(x)
        f = x - i
        sim.step(
            tokens[i] + f * (tokens[i + 1] - tokens[i]),
            hands[i] + f * (hands[i + 1] - hands[i]),
            "segment",
            x,
        )
    end = tokens[-1]
    if hold is not None:
        from arm_motion_planner import HOLD_SWITCH_S

        hold, n = np.asarray(hold, np.float32), round(HOLD_SWITCH_S * TICK_HZ)
        for i in range(n):
            w = (i + 1) / n
            sim.step((1 - w) * end + w * hold, hands[-1], "switch", len(tokens) - 1)
        end = hold
    for _ in range(round(hold_s * TICK_HZ)):
        sim.step(end, hands[-1], "end", len(tokens) - 1)
    return sim.reached()


def settle_request(req):
    """R33: req measured the way a robot state is: the harness holds req.held_token for HOLD_S from req's pose, and the
    request takes that reached state (measured hands = reached, the hand command kept) and the take-over from it."""
    from arm_motion_planner import RobotState, Takeover, yaw_deg

    st = start(req, np.asarray(req.held_token, np.float32)).state()
    state = RobotState(st["body_q"], st["hands"], req.state.hands_cmd, st["base_quat"], 0.0)
    takeover = Takeover(st["body_q"][:12].copy(), yaw_deg(st["base_quat"]), req.takeover.hands)
    return dataclasses.replace(req, state=state, takeover=takeover)


def request_from_reached(reached: Reached, prev, kind: str, goal, held_token, takeover=None, limits=None):
    """The next segment's request as the streamer would send it after `prev` (the simulated request): the measured state
    is the reached state at the end of the end hold, with prev's held hand command. The take-over is the one fixed at
    the POSE switch, from the measured sim state: by default the state when prev's path started (pass `takeover` to
    keep an earlier one along a longer chain)."""
    from arm_motion_planner import PlanRequest, RobotState, Takeover

    end = reached.end_state
    if takeover is None:
        takeover = Takeover(reached.path_start["legs"].copy(), reached.path_start["yaw"], prev.takeover.hands)
    state = RobotState(end["body_q"], end["hands"], prev.state.hands_cmd, end["base_quat"], 0.0)
    return PlanRequest(
        prev.request_id + 1, kind, state, np.asarray(goal, float), prev.table, takeover, limits or prev.limits,
        held_token=np.asarray(held_token, np.float32),
    )  # fmt: skip


def _when(r: Reached, k: int) -> str:
    """Phase and time inside it for tick k."""
    first = int(np.flatnonzero(r.phase == r.phase[k])[0])
    return f"{r.phase[k]} t={(k - first + 1) / TICK_HZ:.2f}s"


def judged(r: Reached) -> Reached:
    """The ticks the gate judges: from the blend into the segment on (the warm-up hold is not judged)."""
    keep = r.phase != "hold"
    fields = ("t", "phase", "row", "arms", "hands", "table", "pairs", "floor_contacts", "feet_moved", "tilt")
    return dataclasses.replace(r, **{k: getattr(r, k)[keep] for k in fields})


def gate_problems(r: Reached, limits) -> list[str]:
    """Spec gate over every tick after the warm-up hold (phase "hold" is not judged): reached table clearance >= 1.5 cm
    per geom, the path's self floors (path_floors), 8 foot contacts, feet moved <= 1 cm, tilt < 5 deg, reached arm joint speed <= 1.5 rad/s
    over 0.1 s windows; and the warm-up end within MISMATCH_M of the measured pose. NaN fails."""
    out = []
    max_mismatch = SIM_START.get("mismatch_m", MISMATCH_M)
    if not r.mismatch[1] <= max_mismatch:
        out.append(
            f"sim mismatch: {r.mismatch[0]} {r.mismatch[1] * 100:.1f} cm from the measured pose at the warm-up end "
            f"(max {max_mismatch * 100:.0f} cm)"
        )
    need = FOOT_CONTACTS
    if "contacts" in SIM_START:
        warm = r.floor_contacts[r.phase == "hold"]
        need = min(FOOT_CONTACTS, max(SIM_START["contacts"], int(warm[-1]) if len(warm) else FOOT_CONTACTS))
    r = judged(r)
    if not len(r.t):
        return out + ["no ticks after the warm-up"]
    short = np.where(np.isnan(r.table), -np.inf, r.table)
    if not short.min() >= REACHED_TABLE_MIN:
        k, g = np.unravel_index(np.argmin(short), short.shape)
        bad = sorted({r.table_names[j] for j in np.flatnonzero((short < REACHED_TABLE_MIN).any(0))})
        out.append(
            f"reached table: {r.table_names[g]} at {short[k, g] * 100:.2f} cm at {_when(r, k)} "
            f"(min {REACHED_TABLE_MIN * 100:.1f} cm; under it: {', '.join(bad)})"
        )
    under = np.where(np.isnan(r.pairs), np.inf, r.floors - r.pairs)
    if under.max() > 0:
        k, p = np.unravel_index(np.argmax(under), under.shape)
        a, b = r.pair_names[p]
        out.append(
            f"self-collision: {a} to {b} at {r.pairs[k, p] * 100:.2f} cm (floor {r.floors[p] * 100:.2f} cm) at {_when(r, k)}"
        )
    if not r.floor_contacts.min() >= need:
        k = int(np.argmin(r.floor_contacts))
        out.append(f"foot contacts: {r.floor_contacts[k]} at {_when(r, k)} (need {need})")
    if not r.feet_moved.max() <= FEET_MOVED_MAX:
        out.append(f"feet moved: {r.feet_moved.max() * 100:.2f} cm (max {FEET_MOVED_MAX * 100:.0f} cm)")
    if not r.tilt.max() < TILT_MAX_DEG:
        k = int(np.argmax(r.tilt))
        out.append(f"tilt: {r.tilt[k]:.2f} deg at {_when(r, k)} (max < {TILT_MAX_DEG:.0f})")
    if (speed := reached_speed(r)) is None or not speed <= REACHED_SPEED_MAX:
        out.append(f"reached arm speed: {speed} rad/s over {SPEED_WINDOW_S} s (max {REACHED_SPEED_MAX})")
    return out


def reached_speed(r: Reached) -> float | None:
    w = round(SPEED_WINDOW_S * TICK_HZ)
    if len(r.arms) <= w or not np.isfinite(r.arms).all():
        return None
    return float(np.abs(r.arms[w:] - r.arms[:-w]).max() / SPEED_WINDOW_S)


def _reached_rows(r: Reached, n: int) -> np.ndarray:
    """Reached arms at the n path rows: interpolated over the played path; the last row = the mean of the last 1 s of
    the end hold (the settled offset)."""
    seg = r.phase == "segment"
    end = np.flatnonzero(r.phase == "end")[-TICK_HZ:]
    xp = np.r_[r.row[seg], n - 1]
    fp = np.vstack([r.arms[seg], r.arms[end].mean(0)])
    return np.column_stack([np.interp(np.arange(n), xp, fp[:, j]) for j in range(14)])


def retime_lift(x, hands, limits, fps, hand_rows=None):
    """Re-time a lift path (startup or descent, user 12-10) segment by segment, keeping its structure [arm segment,
    hands-only segment with the arms held, arm segment]: split at the hands-only rows (first row where the hands change
    to the row where they stop), re-time each arm segment on its own (the arms stop at the switch), keep the hands as
    hand_rows (the planned rows k0..k1) or, when None, re-time them straight from the first to the last hands with
    hand_path_s. x: [n, m] arm columns, constant over the hands-only rows. Returns (x, hands) at fps: no row where
    both change."""
    from arm_motion_planner import retime

    x, hands = np.asarray(x, float), np.asarray(hands, float)
    change = np.flatnonzero(np.abs(np.diff(hands, axis=0)).max(1) > 0)
    if not len(change):  # the hands never change: a plain re-time
        x = retime(x, limits.v_max, limits.a_max, limits.hold_s, fps)
        return x, np.tile(hands[0], (len(x), 1))
    k0, k1 = int(change[0]), int(change[-1]) + 1
    a1 = retime(x[: k0 + 1], limits.v_max, limits.a_max, limits.hold_s, fps)
    a2 = retime(x[k1:], limits.v_max, limits.a_max, limits.hold_s, fps)
    if hand_rows is None:
        hand_rows = retime(
            np.array([hands[k0], hands[k1]]), limits.v_max, limits.a_max, limits.hold_s, fps, limits.hand_path_s
        )
    return (
        np.vstack([a1, np.tile(a1[-1], (len(hand_rows), 1)), a2]),
        np.vstack([np.tile(hands[k0], (len(a1), 1)), hand_rows, np.tile(hands[k1], (len(a2), 1))]),
    )


def lift_switch_row(arms, hands) -> int | None:
    """First row of the hands-only segment of a lift path's played rows (the row after the arms stop); None when the
    hands do not change (a descent to take-over hands equal to the fist)."""
    arm_moves = np.flatnonzero(np.abs(np.diff(arms, axis=0)).max(1) > 0)
    hand_moves = np.flatnonzero(np.abs(np.diff(hands, axis=0)).max(1) > 0)
    if not len(hand_moves):
        return None
    first_hand = int(hand_moves[0])
    return int(arm_moves[arm_moves < first_hand][-1]) + 2


def corrected(planned, cmd, reached_rows, arm_range, limits, fps, hands=None):
    """One correction: target = cmd + planned - reached (per row), the correction smoothed over SMOOTH_ROWS and clipped
    into the joint range, then the pair (target, planned) re-timed together with retime (caps on both: the commanded
    path keeps the speed and acceleration caps; the planned path keeps its geometry, so the kinematic verify of the
    planned path still holds, only its timing follows the commanded path). hands (the planned hand rows): for a lift path
    (hands that change) the pair is re-timed per segment (retime_lift: the commanded arms are held over the hands-only
    rows at their value at the switch, the hand rows stay as planned); otherwise they stay constant. Returns (cmd,
    planned) at fps, plus the hand rows when hands is given."""
    from arm_motion_planner import retime

    c = cmd - reached_rows  # target - planned, with target = cmd + (planned - reached)
    k, pad = np.ones(SMOOTH_ROWS) / SMOOTH_ROWS, SMOOTH_ROWS // 2
    c = np.column_stack(
        [np.convolve(np.pad(c[:, j], pad, mode="edge"), k, "valid") for j in range(c.shape[1])]
    )
    target = np.clip(planned + c, *arm_range.T)
    if hands is None:
        out = retime(np.c_[target, planned], limits.v_max, limits.a_max, limits.hold_s, fps)
        return out[:, :14], out[:, 14:]
    hands = np.asarray(hands, float)
    change = np.flatnonzero(np.abs(np.diff(hands, axis=0)).max(1) > 0)
    rows = None
    if len(change):
        k0, k1 = int(change[0]), int(change[-1]) + 1
        target[k0 : k1 + 1] = target[k0]  # the commanded arms are held while the hands move
        rows = hands[k0 : k1 + 1]
    out, hand_rows = retime_lift(np.c_[target, planned], hands, limits, fps, rows)
    return out[:, :14], out[:, 14:], hand_rows


class _Attempt:
    """One planned path through the gate: pass 0 = the planned tokens, then correction passes (arm kinds)."""

    def __init__(self, req, res, lim, half, passes, encoder, log):
        self.req, self.res, self.lim, self.half, self.passes, self.encoder, self.log = (
            req, res, lim, half, passes, encoder, log,
        )  # fmt: skip
        self.planned, self.hands = np.asarray(res.arms, float), np.asarray(res.hands, float)
        n = len(self.hands)
        held = np.repeat(np.asarray(req.held_token, np.float32)[None], n, 0)
        self.tokens = held if req.kind == "hands" else res.tokens
        self.cmd, self.arm_range, self.reached, self.p = self.planned.copy(), None, None, 0
        self.done, self.ok, self.corrected, self.mismatch = False, False, False, False

    def run(self) -> None:
        """Simulate the current tokens and gate them; if refused and a correction pass remains, prepare it. Sets done /
        ok (and mismatch: no correction can change the warm-up)."""
        import arm_motion_planner as amp

        ts = time.monotonic()
        self.reached = r = simulate(self.req, self.tokens, self.hands, hold=self.res.stats.get("hold_token"))
        problems = gate_problems(r, self.req.limits)
        rows = _reached_rows(r, len(self.planned))
        self.log.append({
            "half_speed": self.half,
            "pass": self.p,
            "duration_s": len(self.tokens) / self.res.fps,
            "sim_s": time.monotonic() - ts,
            "reached_min_table": float(judged(r).table.min()),
            "reached_max_speed": reached_speed(judged(r)),
            "hold_err_rad": float(np.abs(rows[-1] - self.planned[-1]).max()),
            "max_correction_rad": float(np.abs(self.cmd - self.planned).max()),
            "problems": problems,
        })  # fmt: skip
        if not problems:
            self.done = self.ok = True
            return
        self.mismatch = any(q.startswith("sim mismatch") for q in problems)
        if self.req.kind == "hands" or self.p == self.passes or self.mismatch:
            self.done = True  # no correction for a hand path, out of passes, or a mismatch no pass can change
            return
        if self.arm_range is None:
            self.arm_range = amp.Scene(self.req.table).arm_range
        try:
            self.cmd, self.planned, hands = corrected(
                self.planned, self.cmd, rows, self.arm_range, self.lim, self.res.fps, self.hands
            )
        except amp.Refused as e:  # retime could not time the commanded path: stop correcting
            self.log[-1]["problems"] = problems + [f"correction: {e.reason}"]
            self.done = True
            return
        self.hands = hands
        self.tokens, _ = amp.encode_path(self.cmd, self.hands, self.encoder, amp.stance_lower(self.req))
        self.p += 1
        self.corrected = True


def half_speed_result(req, result, lim, encoder):
    """The half-speed retry: the planned (verified) geometry re-timed with lim (v_max / 2, a_max / 2), verified again and
    re-encoded. No new mink solve: at half the speed cap each IK step is half as long, and a fresh solve ran into wall_s
    ("timeout") on the 15 cm case. Returns a PlanResult (ok=False with the reason if re-time or verify refuses)."""
    import arm_motion_planner as amp

    t0 = time.monotonic()
    try:
        scene = amp.Scene(req.table)
        q0 = scene.set_state(req.state, req.takeover)
        min_s = lim.hand_path_s if req.kind == "hands" else 0.0
        if req.kind in ("startup", "descent"):  # per segment: the arms stop at the switch, the hands move alone
            arms, hands = retime_lift(result.arms, result.hands, lim, result.fps)
        else:
            x = amp.retime(np.c_[result.arms, result.hands], lim.v_max, lim.a_max, lim.hold_s, result.fps, min_s)
            arms, hands = x[:, :14], x[:, 14:]
        stats = dict(result.stats)
        stats.update(
            amp.verify(scene, q0, arms, hands, lim, result.fps, hand=req.kind == "hands", goal_contact=req.kind == "descent")
        )
        if "lift" in stats:
            stats["lift"] = {**stats["lift"], "switch_row": lift_switch_row(arms, hands)}
        tokens = np.zeros((0, 64), np.float32)
        if req.kind != "hands":
            tokens, _ = amp.encode_path(arms, hands, encoder, amp.stance_lower(req))
        stats.update(
            duration_s=len(arms) / result.fps, n_rows=len(arms), half_speed_plan_s=time.monotonic() - t0
        )
        return dataclasses.replace(result, arms=arms, hands=hands, tokens=tokens, stats=stats)
    except amp.Refused as e:
        return dataclasses.replace(result, ok=False, reason=e.reason)


def close_loop(
    req,
    result,
    passes: int = CORRECTIONS,
    encoder=None,
    half_speed: bool = True,
    backstop_s: float = BACKSTOP_S,
):
    """Gate a planned PlanResult with fixed passes (user 12-04): full speed pass 0 and `passes` correction passes (arm
    kinds), then, if none passed, the half-speed retry (the planned geometry re-timed with v_max / 2, a_max / 2: stricter
    limits, R16; re-verified) with the same passes; it stops at the first pass that passes. A sim mismatch at the
    warm-up end refuses at once. Before each step (each simulation and the half-speed re-time) the time since the
    plan() start (result.stats plan_s + gate time) plus the step's predicted length (the slowest wall time per simulated
    second so far; the re-time also needs the first half-speed pass to fit) must stay within backstop_s, else "time": a
    refusal comes before the client's 40 s. Otherwise the clock plays no part. Returns a PlanResult: ok with the gate-passed tokens and stats["gated"] = True (arms = the
    planned path, re-timed with the commanded one and re-verified when corrected; duration_s, max_speed, min_table
    describe that returned path), or ok=False with "gate: ..." and the reached numbers of the last simulation. stats gains
    reached_min_table, reached_max_speed, passes, half_speed, half_speed_ran, gated, gate_s and gate_log (one entry per
    simulation or skipped step)."""
    import arm_motion_planner as amp

    if not result.ok:
        return result
    t0 = time.monotonic()
    log = []
    try:
        encoder = encoder or load_encoder()

        # plan() ran before the gate: the client's timeout covers both
        spent0 = float(result.stats.get("plan_s", 0.0))
        rate = [0.0]  # wall s per simulated s, the slowest so far

        def sim_seconds(n_rows: int) -> float:
            return n_rows / result.fps + 2 * HOLD_S + BLEND_S + 1.0  # + the hold switch

        def late(next_s: float, half: bool, p: int) -> bool:
            """Log a "time" refusal if the next step (next_s predicted) would end past backstop_s."""
            if spent0 + time.monotonic() - t0 + next_s <= backstop_s:
                return False
            log.append({"half_speed": half, "pass": p, "problems": [f"time: {backstop_s:.0f} s backstop"]})
            return True

        def play(att) -> bool:
            """Run att's passes; False if the backstop stopped them."""
            while not att.done:
                n = sim_seconds(len(att.tokens))
                if late(rate[0] * n, att.half, att.p):
                    return False
                ts = time.monotonic()
                att.run()
                rate[0] = max(rate[0], (time.monotonic() - ts) / n)
            return True

        full = _Attempt(req, result, req.limits, False, passes, encoder, log)
        in_time = play(full)
        win = full if full.ok else None
        slow = None
        # no re-time when it cannot end in time; play(slow) then checks its first pass with the real half-speed row count
        if (
            win is None
            and half_speed
            and in_time
            and not full.mismatch
            and full.reached is not None
            and not late(HALF_RETIME_S, True, 0)
        ):
            lim = dataclasses.replace(req.limits, v_max=req.limits.v_max / 2, a_max=req.limits.a_max / 2)
            planned_slow = half_speed_result(req, result, lim, encoder)
            if not planned_slow.ok:
                log.append(
                    {"half_speed": True, "problems": [f"half-speed plan refused: {planned_slow.reason}"]}
                )
            else:
                slow = _Attempt(req, planned_slow, lim, True, passes, encoder, log)
                play(slow)
                win = slow if slow.ok else None
        sims = [x for x in log if "reached_min_table" in x]
        last = win or (slow if sims and sims[-1]["half_speed"] else full)  # the last simulated attempt
        stats = dict(last.res.stats)
        stats.update(
            reached_min_table=None if last.reached is None else float(judged(last.reached).table.min()),
            reached_max_speed=None if last.reached is None else reached_speed(judged(last.reached)),
            passes=last.p,
            half_speed=last.half,
            half_speed_ran=slow is not None and slow.reached is not None,
            gated=win is not None,
            gate_s=time.monotonic() - t0,
            gate_log=log,
        )
        if win is None:
            why = [q for x in log for q in x["problems"] if q.startswith("time:") or "half-speed plan" in q]
            tail = sims[-1]["problems"] if sims else []
            ran = (
                [f"half-speed retry ran: {'; '.join(x['problems'])}" for x in sims if x["half_speed"]][-1:]
                if last is not slow
                else []
            )  # fmt: skip
            return dataclasses.replace(
                last.res, ok=False, reason="gate: " + ("half-speed retry: " if last is slow else "") + "; ".join(tail + ran + why), arms=last.res.arms[:0],
                hands=last.res.hands[:0], tokens=np.zeros((0, 64), np.float32), stats=stats,
            )  # fmt: skip
        if req.kind == "hands":  # a hand path sends the held token: no token rows
            return dataclasses.replace(win.res, stats=stats)
        if (
            win.corrected
        ):  # the returned planned path is re-timed: re-verify it and describe it (same geometry)
            scene = amp.Scene(req.table)
            q0 = scene.set_state(req.state, req.takeover)
            stats.update(amp.verify(scene, q0, win.planned, win.hands, win.lim, win.res.fps, goal_contact=req.kind == "descent"))
            if "lift" in stats:
                stats["lift"] = {**stats["lift"], "switch_row": lift_switch_row(win.planned, win.hands)}
            stats.update(
                duration_s=len(win.planned) / win.res.fps,
                n_rows=len(win.planned),
                path_rad=float(np.abs(np.diff(np.c_[win.planned, win.hands], axis=0)).max(1).sum()),
                cmd_max_speed=float(np.abs(np.diff(win.cmd, axis=0)).max() * win.res.fps),
            )
        # arms: the planned path (same geometry as verified; timed with the commanded path), tokens: the commanded one
        return dataclasses.replace(win.res, arms=win.planned, hands=win.hands, tokens=win.tokens, stats=stats)
    except amp.Refused as e:
        reason = e.reason
    except Exception as e:  # noqa: BLE001 - the gate never raises: any error refuses
        reason = f"gate: error: {type(e).__name__}: {e}"
    empty = np.zeros((0, 14))
    stats = {"gate_log": log, "gate_s": time.monotonic() - t0, "gated": False}
    return amp.PlanResult(
        result.request_id,
        False,
        reason,
        empty,
        empty.copy(),
        np.zeros((0, 64), np.float32),
        result.fps,
        stats,
    )
