"""Table-safe startup for tabletop evaluation: planner stance (arms down) -> a scenario's initial pose, hands never in
the table.

NVIDIA's standing token (LATENT_INITIAL_MOTION_TOKEN) raises the hands to ~0.8 m, 0.28-0.36 m in front of the
pelvis: into an 80 cm table whose near edge is 5-12 cm from the torso. At the table the streamer skips it and
plays this precomputed path instead (legs stay at SONIC's nominal standing):

  plan:  the startup and shutdown paths between the stance and an init pose (make_init_pose.py) for one table, planned
         and verified with arm_motion_planner.plan (mink; table margin, self-collision floors, speed and acceleration
         caps) and encoded to SONIC tokens. Arm paths keep the hands fixed; a separate hand path (token held) moves
         the hands. Writes the startup .npz (30 Hz arms, hands, tokens, rev_*; meta names the hands-only rows).
  check: MuJoCo closed loop with the v1.1 decoder (offline harness, validated against NVIDIA's deploy) and a
         physical table: min reached clearance, table contacts, tilt, foot contacts, per table-edge distance.
  session: the whole --plan-server session (take-over, hand paths, startup, policy ease-in, scripted trials, trial
         end, descent, hand-back blend, PLANNER mode) through the real SonicBackend, its publisher stepping the same
         decoder+physics one tick per message and the real plan service (closed-loop gate on) in a thread. Only Enter
         is scripted (1 s per gate). JSON per gap: pass per criterion (spec "Verification"), per-phase numbers, the
         trial (policy) phase reported apart (R31), every plan reply.

Stance = the arm pose the official deploy reaches in planner mode (measured in sim, streamer logs 2026-09-24).
Usage (GEAR_ROOT=<GR00T-WholeBodyControl checkout>, or the audit container with /gear_sonic mounted):
  python make_init_pose.py init.npz --gap 0.20 --left 0.30 0.20 0.95 --right 0.30 -0.20 0.95
  python sonic_table_startup.py plan --init-pose init.npz --gap 0.20 --out startup.npz
  python sonic_table_startup.py check --startup startup.npz --gaps 0.20 0.25 0.30
  python sonic_table_startup.py session --init-pose init.npz --gaps 0.20 0.25 0.30 0.15 --trials 3 --out res.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import threading
import time
from pathlib import Path

import closed_loop_gate as cg
import mujoco
import numpy as np
from sonic_roundtrip_audit import (
    DEFAULT,
    MODEL,
    SCENE,
    Decoder,
    Robot,
    generic_encoder_inputs,
    gravity,
    startup_hang,
)
from sonic_targets import SonicEncoder

FPS = 30
TORSO_FRONT_X = 0.08  # torso mesh max x, pelvis frame (G1 43dof scene)
TABLE_TOP_Z = 0.80
# Planner-mode arm pose in the official deploy (motor order, left 7 then right 7), measured in MuJoCo.
STANCE_ARMS = np.array(
    [-0.028, 0.296, -0.648, 0.985, -0.149, -0.117, 0.117, -0.033, -0.299, 0.634, 1.019, 0.3, -0.035, -0.269]
)


def with_table(robot: Robot, gap: float) -> int:
    """Add an 80 cm table (3 cm top, no apron) whose near edge is `gap` in front of the torso; return its geom id."""
    spec = mujoco.MjSpec.from_file(SCENE)
    edge = robot.d.xpos[robot.pelvis][0] + TORSO_FRONT_X + gap
    body = spec.worldbody.add_body(name="table", pos=[edge + 0.4, 0, TABLE_TOP_Z - 0.015])
    body.add_geom(
        name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.8, 0.015], rgba=[0.6, 0.45, 0.3, 1]
    )
    qpos, qvel, ctrl = robot.d.qpos.copy(), robot.d.qvel.copy(), robot.d.ctrl.copy()
    robot.m = spec.compile()
    robot.m.opt.timestep = 0.005
    robot.d, robot.kin = mujoco.MjData(robot.m), mujoco.MjData(robot.m)
    robot.d.qpos[:], robot.d.qvel[:], robot.d.ctrl[:] = qpos, qvel, ctrl
    mujoco.mj_forward(robot.m, robot.d)
    return mujoco.mj_name2id(robot.m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")


def collision_geoms(m, keys):
    return [
        g
        for g in range(m.ngeom)
        if (m.geom_contype[g] or m.geom_conaffinity[g])
        and any(k in m.body(m.geom_bodyid[g]).name for k in keys)
    ]


class Clearance:
    """Kinematic clearance of one arm's collision geoms to the table and to the torso/pelvis/legs."""

    def __init__(self, robot: Robot, table: int, side: str):
        self.r, self.table = robot, table
        m = robot.m
        self.arm = collision_geoms(m, [f"{side}_{k}" for k in ("elbow", "wrist", "hand", "shoulder_yaw")])
        self.body = collision_geoms(m, ("torso", "pelvis", "hip", "knee"))
        self.base = robot.d.qpos.copy()
        self.col = slice(15, 22) if side == "left" else slice(22, 29)

    def __call__(self, arm7: np.ndarray, table_only: bool = False) -> tuple[float, float]:
        k = self.r.kin
        k.qpos[:] = self.base
        k.qpos[self.r.qadr[self.col]] = arm7
        mujoco.mj_kinematics(self.r.m, k)
        return self.distances(k, table_only)

    def distances(self, data, table_only: bool = False) -> tuple[float, float]:
        ft = np.zeros(6)
        table = min(mujoco.mj_geomDistance(self.r.m, data, g, self.table, 0.5, ft) for g in self.arm)
        if table_only:
            return table, 1.0
        body = min(mujoco.mj_geomDistance(self.r.m, data, g, b, 0.5, ft) for g in self.arm for b in self.body)
        return table, body


def concat(parts, held) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Concatenate planned segments [(kind, PlanResult)] into the rows the streamer plays: arms, hands, tokens and one
    segment dict each (rows [a, b), hands_only). A hand path has no tokens: its rows repeat the token held at that
    point (the previous segment's last token, or `held` for a first segment)."""
    arms, hands, tokens, segs, n = [], [], [], [], 0
    for kind, res in parts:
        hands_only = kind == "hands"
        if hands_only:
            last = tokens[-1][-1] if tokens else held
            if last is None:
                raise ValueError("a hand path needs a held token before it")
            toks = np.repeat(np.asarray(last, np.float32)[None], len(res.hands), 0)
        else:
            toks = np.asarray(res.tokens, np.float32)
        arms.append(res.arms)
        hands.append(res.hands)
        tokens.append(toks)
        segs.append({"kind": kind, "rows": [n, n + len(toks)], "start_s": n / FPS, "duration_s": len(toks) / FPS,
                     "hands_only": hands_only, "stats": res.stats})  # fmt: skip
        n += len(toks)
    return np.concatenate(arms), np.concatenate(hands), np.concatenate(tokens), segs


def plan(a):
    """Startup and shutdown paths for one init pose and table, planned with arm_motion_planner.plan from a settled sim
    state (R33): the nominal stance (legs and waist DEFAULT) held on the stance token in the gate's decoder+physics
    harness (closed_loop_gate.settle_request), take-over from that state; every later request starts from the state the
    harness reaches after playing the previous segment (closed_loop_gate.simulate, as the streamer would measure it),
    the same take-over. Forward (user 12-10): the startup lift path stance -> init arms (hands 0, ends with the fist),
    then always a hand path fist -> init hands. Reverse: a hand path init hands -> FIST_HANDS, then the descent to the
    stance arms measured at the take-over (ends with open hands). In a lift path the arms and hands never change in the
    same row (arm segment, hands alone, arm segment).
    Each segment passes the closed-loop gate (closed_loop_gate.close_loop; --no-gate skips it, offline comparison only)
    from the token held before it: the startup from the stance token (stands in for the planner token), every later
    segment from the previous segment's last token (the reverse from the forward path's last token).
    --gap and --top-z must give the table the init pose was made for (its meta), else refused."""
    import arm_motion_planner as amp
    from make_init_pose import load_init_pose

    init_arms, init_hands = load_init_pose(a.init_pose)
    init_meta = json.loads(str(np.load(a.init_pose)["meta"]))
    table = amp.TableBox.from_gap(a.gap, a.top_z)
    made_for = init_meta.get("table") or {}
    if not all(
        np.isclose(v, made_for.get(k, np.nan), atol=1e-6) for k, v in dataclasses.asdict(table).items()
    ):
        raise SystemExit(
            f"[plan] --gap {a.gap} --top-z {a.top_z} give table {dataclasses.asdict(table)}, but {a.init_pose} was made "
            f"for {made_for or 'an unknown table'}: use the init pose's --gap and --top-z"
        )
    enc = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    zero = np.zeros(14)
    gate = None if a.no_gate else cg.close_loop

    def run(req):
        t0 = time.monotonic()
        res = amp.plan(req, enc, gate=gate)
        res.stats["plan_and_gate_s"] = time.monotonic() - t0
        if not res.ok:
            raise SystemExit(
                f"[plan] {req.kind} refused after {res.stats['plan_and_gate_s']:.1f} s: {res.reason}"
            )
        reached = "" if gate is None else (
            f", reached min table {res.stats['reached_min_table'] * 100:.2f} cm, passes {res.stats['passes']}, "
            f"half speed {res.stats['half_speed']}"
        )  # fmt: skip
        print(f"[plan] {req.kind}: {res.stats['duration_s']:.1f} s, min table {res.stats['min_table'] * 100:.2f} cm"
              f"{reached}, planned in {res.stats['plan_and_gate_s']:.1f} s", flush=True)  # fmt: skip
        return res

    def after(req, res, kind, goal, held):
        """The next request: the state the harness reaches after req's segment (its played tokens and hands), the
        hand command at the segment end, the first request's take-over."""
        toks = (
            np.repeat(np.asarray(req.held_token, np.float32)[None], len(res.hands), 0)
            if req.kind == "hands"
            else res.tokens
        )
        nxt = cg.request_from_reached(
            cg.simulate(req, toks, res.hands), req, kind, goal, held, takeover=req0.takeover
        )
        hands_cmd = np.asarray(res.hands[-1], float)
        return dataclasses.replace(nxt, state=dataclasses.replace(nxt.state, hands_cmd=hands_cmd))

    body = DEFAULT.copy()
    body[15:29] = STANCE_ARMS
    nominal = amp.RobotState(body, zero, zero, np.array([1.0, 0, 0, 0]), 0.0)
    req0 = cg.settle_request(
        amp.PlanRequest(0, "startup", nominal, init_arms, table, amp.Takeover(body[:12].copy(), 0.0, zero), amp.Limits(),
                        held_token=cg.pose_token(STANCE_ARMS, enc))
    )  # fmt: skip
    start = run(req0)
    fwd = [("startup", start)]
    last = (req0, start)
    held = start.tokens[-1]
    req = after(*last, "hands", init_hands, held)  # the startup ends with the fist: always open to the init hands
    last = (req, run(req))
    fwd.append(("hands", last[1]))
    arms, hands, tokens, segments = concat(fwd, held=None)
    # the reverse starts where the streamer rests: the forward path's last token and hands (clipped, R9)
    rev = []
    req = after(*last, "hands", amp.FIST_HANDS, tokens[-1])  # the descent starts with the fist
    last = (req, run(req))
    rev.append(("hands", last[1]))
    stance_arms = req0.state.body_q[15:29]  # the streamer's descent goal: the arms measured at the take-over
    rev.append(("descent", run(after(*last, "descent", stance_arms, tokens[-1]))))
    rev_arms, rev_hands, rev_tokens, rev_segments = concat(rev, held=tokens[-1])
    for x, h, t, segs in ((arms, hands, tokens, segments), (rev_arms, rev_hands, rev_tokens, rev_segments)):
        both = (np.abs(np.diff(x, axis=0)).max(1) > 0) & (np.abs(np.diff(h, axis=0)).max(1) > 0)
        assert not both.any(), f"arms and hands change together at rows {np.flatnonzero(both)[:5]}"
        for sg in segs:  # a hand path holds one token: the one held before it
            if sg["hands_only"]:
                a0, b0 = sg["rows"]
                held_tok = tokens[-1] if t is rev_tokens and a0 == 0 else t[a0 - 1]
                assert (t[a0:b0] == held_tok).all(), "a hand path must hold the token held before it"
    meta = {
        "fps": FPS,
        "duration_s": len(arms) / FPS,
        "reverse_duration_s": len(rev_arms) / FPS,
        "max_joint_speed_rad_s": float(np.abs(np.diff(np.c_[arms, hands], axis=0)).max() * FPS),
        "planner": "arm_motion_planner.plan (mink), settled sim state (R33)",
        "takeover": {"legs": req0.takeover.legs.tolist(), "yaw_deg": req0.takeover.yaw},
        "stance_arms_measured": stance_arms.tolist(),
        "init_pose": {
            "file": str(a.init_pose),
            "arms": init_arms.tolist(),
            "hands": init_hands.tolist(),
            "meta": init_meta,
        },  # fmt: skip
        "table": {**dataclasses.asdict(table), "planned_gap_from_torso_m": a.gap},
        "limits": dataclasses.asdict(amp.Limits()),
        # hands-only rows: the hands move, the token is held (the last token before them); arms constant
        "hands_only_rows": {
            "forward": [s["rows"] for s in segments if s["hands_only"]],
            "reverse": [s["rows"] for s in rev_segments if s["hands_only"]],
        },  # fmt: skip
        # token change where the reverse leaves the held forward token for the descent's own first token
        "held_to_descent_token_jump_max": float(np.abs(tokens[-1] - rev[-1][1].tokens[0]).max()),
        "segments": segments,
        "reverse_segments": rev_segments,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out, arms=arms, hands=hands, tokens=tokens, rev_arms=rev_arms, rev_hands=rev_hands, rev_tokens=rev_tokens,
        meta=json.dumps(meta, default=float),
    )  # fmt: skip
    print(json.dumps({k: v for k, v in meta.items() if k not in ("segments", "reverse_segments")}, indent=1,
                     default=float))  # fmt: skip


def play(robot, dec, table, clears, rec, tokens, t0):
    """Play 30 Hz tokens at 50 Hz (look-ahead linear interpolation); return clearance/contact/balance."""
    min_clear, contacts, tilt, feet = 1.0, 0, 0.0, 8
    for t in np.arange(0, len(tokens) - 1, FPS / 50):
        i = int(t)
        robot.step(dec(tokens[i] + (t - i) * (tokens[i + 1] - tokens[i]), *robot.state()))
        clear = min(c.distances(robot.d, table_only=True)[0] for c in clears.values())
        min_clear = min(min_clear, clear)
        contacts += any(
            table in (robot.d.contact[j].geom1, robot.d.contact[j].geom2) for j in range(robot.d.ncon)
        )
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(-gravity(robot.state()[2])[2], -1, 1)))))
        feet = min(feet, robot.floor_contacts())
        rec["t"].append(t0 + t / FPS)
        rec["qpos"].append(robot.d.qpos.copy())
        rec["clear"].append(clear)
    return {
        "min_reached_table_clearance_cm": round(100 * min_clear, 1),
        "table_contact_ticks": contacts,
        "tilt_max_deg": round(tilt, 2),
        "floor_contacts_min": feet,
    }


def stand_at_stance(robot, dec, enc) -> tuple[dict, np.ndarray]:
    """Release and settle on the standing token (startup_hang), a 2 s token blend to the planner-stance arms (stands in
    for the planner handoff), 1 s on the stance token. Returns (startup_hang info, stance token)."""
    stand = enc.encode(generic_encoder_inputs(DEFAULT[None], 50, robot.limits)[0])[0]
    body0 = DEFAULT.copy()
    body0[15:29] = STANCE_ARMS
    stance = enc.encode(generic_encoder_inputs(body0[None], 50, robot.limits)[0])[0]
    info = startup_hang(robot, dec, stand)
    for i in range(100):
        w = (i + 1) / 100
        robot.step(dec((1 - w) * stand + w * stance, *robot.state()))
    for _ in range(50):
        robot.step(dec(stance, *robot.state()))
    return info, stance


def check(a):
    z = np.load(a.startup)
    meta = json.loads(str(z["meta"]))
    enc = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    results = {}
    for gap in a.gaps:
        robot, dec = Robot(), Decoder()
        info, _ = stand_at_stance(robot, dec, enc)
        table = with_table(robot, gap)
        clears = {s: Clearance(robot, table, s) for s in ("left", "right")}
        rec = {"t": [], "qpos": [], "clear": []}

        fwd = play(robot, dec, table, clears, rec, z["tokens"], 0.0)
        fwd["final_arm_error_rad_max"] = round(
            float(np.abs(robot.state()[0][15:29] - z["arms"][-1]).max()), 3
        )
        rev = None
        if "rev_tokens" in z:
            rev = play(robot, dec, table, clears, rec, z["rev_tokens"], meta["duration_s"])
            rev["final_arm_error_rad_max"] = round(
                float(np.abs(robot.state()[0][15:29] - meta.get("stance_arms_measured", STANCE_ARMS)).max()),
                3,
            )
        if a.record:
            edge = float(robot.m.body("table").pos[0] - 0.4)
            segs = meta.get("segments", []) + [
                {**sg, "start_s": sg["start_s"] + meta["duration_s"]}
                for sg in meta.get("reverse_segments", [])
            ]
            np.savez(f"{a.record}/gap_{gap * 100:.0f}cm.npz", **{k: np.asarray(v) for k, v in rec.items()},
                     table_edge_x=edge, gap=gap, segments=json.dumps(segs))  # fmt: skip
        results[f"gap_{gap * 100:.0f}cm"] = {
            "startup": fwd,
            "reverse": rev,
            "settle": {k: v for k, v in info.items() if k in ("fell", "settle_tilt_max_deg")},
        }
    print(json.dumps({"startup_duration_s": meta["duration_s"], "results": results}, indent=1))


# ---------------------------------------------------------------- session: the whole streamer session, offline
TICK_HZ = 50
TRIAL_PHASES = ("blend in", "episode")  # the policy's own motion (R31): reported, not judged
ARM_KINDS = ("startup", "return", "descent")
# token boundaries (spec "Token boundaries"): the first tick of these phases, and the first tick after an arm path.
# Not the hand-back blend (nor "after descent" when it follows): it blends tokens to the planner token, whose arm
# reference is not a joint pose the harness knows (the decoder output is a PD setpoint), so a commanded-arm model of it
# (Commanded: linear to the take-over arms) gives false fails. It is still judged by clearance, contacts, feet, tilt and
# reached speed.
PLAN_BLENDS = tuple(f"{k} blend" for k in ARM_KINDS)
BOUNDARY_PHASES = PLAN_BLENDS + ("blend in",)
GATE_TICKS = 50  # each operator gate (Enter) is pressed after 1 s
WAIT_TICKS = 25  # 0.5 s on the rest pose before the first chunk (wait_tick)
CHUNK_S = 2.0  # the scripted trial: one chunk, init pose -> end pose
PLANNER_HOLD_S = 5.0  # PLANNER mode after the hand back
SETTLE_MAX_S, SETTLE_YAW_DEG = (
    150.0,
    0.05,
)  # before the table: stand until the heading turns less than this per 5 s
HANDOFF_BLEND_S = 2.0  # the streamer's --handoff-blend-s default
# pass criteria over the whole session (spec "Verification"); table, feet, tilt and speed as the closed-loop gate
BOUNDARY_TOL, BOUNDARY_TICKS = 0.05, 10  # rad; 0.2 s after the switch
HOLD_TOL, HOLD_TICKS = 0.10, 50  # rad at the end of a hold; an unchanged arm command this long is a hold
# trial end poses (R31): test inputs 4-8 cm above the top, made with mink IK whose margin is relaxed to END_MARGIN only for
# making them. (palm x past the near edge, palm z, half-closed hands), palms at y +-0.20
END_GRID = ((0.02, 0.89, False), (0.06, 0.91, True), (0.02, 0.93, False), (0.06, 0.89, True), (0.02, 0.91, False),
            (0.06, 0.93, True))  # fmt: skip
END_MARGIN, END_CLEAR = 0.04, (0.04, 0.08)
GRASP = np.array(
    [0, 0.4, 0.8, -0.8, -0.8, -0.8, -0.8, 0, -0.4, -0.8, 0.8, 0.8, 0.8, 0.8]
)  # half-closed, command order


class SessionAbortedError(Exception):
    pass


class LockstepPub:
    """SonicBackend's publisher in the offline session: each pose message is one 50 Hz tick of decoder + physics (with
    the closed-loop gate's finger PD on the commanded hands). In PLANNER mode (before the POSE command and after the
    hand back) a tick plays the planner stance token. rec, per tick: phase ("holding" unless the backend's record
    callback names it: holding() thread sends are not recorded), qpos, commanded arms (cmd_arms), the robot geom touching
    the table ("" for none), floor contacts."""

    def __init__(self, robot, dec, planner_token, scene, table_geom):
        from stream_backends import HEADER_SIZE

        self.robot, self.dec, self.planner_token, self.scene, self.table = (
            robot,
            dec,
            planner_token,
            scene,
            table_geom,
        )
        self.fingers = cg.FingerPD(robot.m, scene.hand_qadr)
        self.hdr = len(b"pose") + HEADER_SIZE
        self.planner_mode, self.on_pose_switch, self.cmd_arms = True, None, np.full(14, np.nan)
        self.lock, self.wall, self.n = threading.Lock(), time.monotonic(), 0
        self.rec = {k: [] for k in ("phase", "qpos", "cmd", "contact", "floor")}

    def send(self, msg: bytes) -> None:
        from stream_backends import RIGHT_ORDER

        if msg.startswith(b"command"):
            start, _, planner = msg[-3:]
            self.planner_mode = bool(planner) or not start
            if not self.planner_mode and self.on_pose_switch is not None:
                self.on_pose_switch()
            return
        p = msg[self.hdr :]
        right = np.empty(7)
        right[RIGHT_ORDER] = np.frombuffer(p[292:320], "<f4")  # back to command order
        self.tick(np.frombuffer(p[:256], "<f4"), np.r_[np.frombuffer(p[264:292], "<f4"), right])

    def tick(self, token, hands, phase: str = "holding") -> None:
        r = self.robot
        with self.lock:
            self.fingers(r.d, np.asarray(hands, float))
            r.step(self.dec(self.planner_token if self.planner_mode else token, *r.state()))
            hit = ""
            for i in range(r.d.ncon):
                c = r.d.contact[i]
                if self.table in (c.geom1, c.geom2):
                    hit = self.scene.geom_key(c.geom2 if c.geom1 == self.table else c.geom1)
                    break
            for k, v in zip(
                self.rec, (phase, r.d.qpos.copy(), self.cmd_arms.copy(), hit, r.floor_contacts()), strict=True
            ):
                self.rec[k].append(v)
            self.n += 1
            self.wall = time.monotonic()

    def close(self) -> None:
        pass


class SimState:
    """The streamer's g1_debug source: latest() from the sim (measured hands in the deploy's slot order, which
    observation_state maps back to command order), token_state = the planner stance token; age() = time since the last
    tick."""

    def __init__(self, pub):
        self.pub = pub

    def latest(self) -> dict:
        from stream_backends import RIGHT_ORDER

        p = self.pub
        with p.lock:
            q = p.robot.d.qpos.copy()
        h = q[p.scene.hand_qadr]
        right = h[7:][np.argsort(RIGHT_ORDER)]  # observation_state: right_hand_q[RIGHT_ORDER] = command order
        return {"body_q": q[p.robot.qadr], "left_hand_q": h[:7], "right_hand_q": right, "base_quat": q[3:7],
                "token_state": p.planner_token.copy()}  # fmt: skip

    def age(self) -> float:
        return time.monotonic() - self.pub.wall


class Commanded:
    """The backend's record callback: names the tick's phase and tracks the commanded arms (cmd_arms): the planned arms of
    a played reply (its blend and rows, as _play_reply plays them), the scripted chunk's arms (blend in, episode), the
    hand-back blend to the stance measured at the take-over; unchanged otherwise (holds, hand paths)."""

    def __init__(self, pub):
        self.pub, self.be, self.rep, self.chunk_arms = pub, None, None, None
        self.prev, self.i, self.start = None, 0, None

    def pose_switch(self) -> None:
        self.pub.cmd_arms = np.asarray(self.be.stance_arms, float).copy()

    def __call__(self, token, hands, phase, t_ep=-1.0, *_):
        from stream_backends import PLAN_BLEND_TICKS

        p = self.pub
        k = p.n - 1
        if self.prev != (phase, k - 1):
            self.i, self.start = 0, p.cmd_arms.copy()
            if phase in PLAN_BLENDS and k:
                # a plan starts at the measured arms: its blend starts at the reached arms, not at a held command
                # the arm never reached (the policy's last command sits up to 0.3 rad off; 12-10)
                self.start = p.rec["qpos"][k - 1][p.robot.qadr[15:29]].copy()
        self.prev, i = (phase, k), self.i
        self.i += 1
        arms = p.cmd_arms
        if phase in ("startup blend", "return blend", "descent blend"):
            w = (i + 1) / PLAN_BLEND_TICKS
            arms = (1 - w) * self.start + w * np.asarray(self.rep["arms"][0], float)
        elif phase in ARM_KINDS:
            rows, fps = np.asarray(self.rep["arms"], float), float(self.rep["fps"])
            xs = np.r_[np.arange(0, len(rows) - 1, fps / TICK_HZ), len(rows) - 1]
            x = xs[min(i, len(xs) - 1)]
            j = min(int(x), len(rows) - 2)
            arms = rows[j] + (x - j) * (rows[j + 1] - rows[j])
        elif phase == "blend in":
            w = (i + 1) / TICK_HZ
            arms = (1 - w) * self.start + w * self.chunk_arms[0]
        elif phase == "episode":
            t = np.arange(len(self.chunk_arms)) / FPS
            arms = np.array([np.interp(t_ep, t, self.chunk_arms[:, j]) for j in range(14)])
        elif phase == "handback blend":
            w = (i + 1) / round(HANDOFF_BLEND_S * TICK_HZ)
            arms = (1 - w) * self.start + w * self.be.stance_arms
        p.cmd_arms = np.asarray(arms, float).copy()
        p.rec["phase"][k], p.rec["cmd"][k] = phase, p.cmd_arms.copy()


def face_forward(robot, dec, token) -> dict:
    """Stand on `token` until the heading stops turning (< SETTLE_YAW_DEG per 5 s, at most SETTLE_MAX_S): the harness has
    no heading control, and after the release the stance token turns the robot ~16 deg over ~70 s (measured 12-04; the
    real planner holds the heading). Then move the free joint to x = y = 0, yaw 0: on the flat floor the physics and the
    decoder inputs (joints, body-frame gravity and angular velocity) are unchanged, and the take-over frame is the world
    frame, as with_table and TableBox.from_gap assume."""
    import arm_motion_planner as amp

    d, t0 = robot.d, amp.yaw_deg(robot.d.qpos[3:7])
    waited = 0.0
    while waited < SETTLE_MAX_S:
        y0 = amp.yaw_deg(d.qpos[3:7])
        for _ in range(5 * TICK_HZ):
            robot.step(dec(token, *robot.state()))
        waited += 5.0
        if abs(amp.yaw_deg(d.qpos[3:7]) - y0) < SETTLE_YAW_DEG:
            break
    yaw = amp.yaw_deg(d.qpos[3:7])
    d.qpos[3:7] = amp._qmul(amp._qz(-yaw), d.qpos[3:7])
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    d.qvel[0:2] = [
        c * d.qvel[0] + s * d.qvel[1],
        -s * d.qvel[0] + c * d.qvel[1],
    ]  # world linear velocity, by -yaw
    d.qpos[0:2] = 0.0
    mujoco.mj_forward(robot.m, d)
    return {"heading_settle_s": waited, "heading_turned_deg": round(yaw - t0, 2)}


def end_poses(gap: float, n: int) -> list:
    """The first n END_GRID poses whose IK pose (nominal state, take-over frame) has its table clearance in END_CLEAR:
    [(arms, hands, info)] (fewer if the grid runs out; trials cycle through them)."""
    import arm_motion_planner as amp
    from make_init_pose import _nominal, solve_init_pose

    table = amp.TableBox.from_gap(gap, TABLE_TOP_Z)
    scene, lim, out = amp.Scene(table), amp.Limits(margin=END_MARGIN), []
    for dx, z, grasp in END_GRID:
        hands = GRASP if grasp else np.zeros(14)
        try:
            arms, _ = solve_init_pose(table, [table.near_x + dx, 0.2, z], [table.near_x + dx, -0.2, z], hands, lim,
                                      check=False)  # fmt: skip
        except amp.Refused:
            continue
        clear = float(scene.clearances(_nominal(scene, arms, hands)[2])[0])
        if END_CLEAR[0] <= clear <= END_CLEAR[1]:
            info = {
                "palm_x_past_edge_m": dx,
                "palm_z_m": z,
                "grasp": grasp,
                "table_clearance_cm": round(100 * clear, 2),
            }
            out.append((arms, hands, info))
        if len(out) == n:
            break
    if not out:
        raise SystemExit(f"[session] no end pose {END_CLEAR} above the top at gap {gap}")
    return out


def trial_chunk(arms0, hands0, arms1, hands1, enc, lower=None) -> tuple[np.ndarray, np.ndarray]:
    """The scripted policy chunk: 30 Hz rows from the init pose to an end pose (cosine, the last 0.3 s still), encoded
    like a planned path (lower: encode_path's, None = nominal). Returns (chunk [N, 78] = tokens + hands, arms [N, 14])."""
    import arm_motion_planner as amp

    n = round(CHUNK_S * FPS) + 1
    s = (0.5 - 0.5 * np.cos(np.pi * np.clip(np.arange(n) / (n - 10), 0, 1)))[:, None]
    arms, hands = arms0 + s * (arms1 - arms0), hands0 + s * (hands1 - hands0)
    tokens, _ = amp.encode_path(arms, hands, enc, lower)
    return np.c_[tokens, hands].astype(np.float32), arms


def _where(phase, k: int, **kw) -> dict:
    return {"t_s": round((k + 1) / TICK_HZ, 2), "phase": str(phase[k]), **kw}


def session_criteria(tl: dict) -> dict:
    """Pass criteria over a recorded session timeline (pure). tl, per 50 Hz tick: phase, arms [T, 14] reached, cmd
    [T, 14] commanded (nan before the take-over), table [T, G] m per geom (table_names), contact (robot geom name or ""),
    floor (foot contacts), feet (m moved), tilt (deg). Trial phases (TRIAL_PHASES) are not judged (R31), except that a
    token boundary at the policy blend in is. Returns {"criteria": {name: {value, pass, where}}, "pass"}."""
    ph = np.asarray(tl["phase"])
    n = len(ph)
    judged = ~np.isin(ph, TRIAL_PHASES)
    arms, cmd = np.asarray(tl["arms"], float), np.asarray(tl["cmd"], float)
    c = {}
    hit = np.flatnonzero(judged & (np.asarray(tl["contact"]) != ""))
    c["table_contact_ticks"] = {"value": int(len(hit)), "pass": not len(hit),
                                **(_where(ph, hit[0], geom=tl["contact"][hit[0]]) if len(hit) else {})}  # fmt: skip
    tab = np.where(judged[:, None], np.nan_to_num(np.asarray(tl["table"], float), nan=-np.inf), np.inf)
    k, g = np.unravel_index(np.argmin(tab), tab.shape)
    c["reached_clearance_cm"] = {"value": round(100 * float(tab[k, g]), 2), "min": 100 * cg.REACHED_TABLE_MIN,
                                 "pass": bool(tab[k, g] >= cg.REACHED_TABLE_MIN),
                                 **_where(ph, k, geom=tl["table_names"][g])}  # fmt: skip
    floor = np.where(judged, np.asarray(tl["floor"]), 10**6)
    k = int(np.argmin(floor))
    c["foot_contacts_min"] = {"value": int(floor[k]), "min": cg.FOOT_CONTACTS,
                              "pass": bool(floor[k] >= cg.FOOT_CONTACTS), **_where(ph, k)}  # fmt: skip
    feet = np.where(judged, np.nan_to_num(np.asarray(tl["feet"], float), nan=np.inf), -np.inf)
    k = int(np.argmax(feet))
    c["feet_moved_cm"] = {"value": round(100 * float(feet[k]), 2), "max": 100 * cg.FEET_MOVED_MAX,
                          "pass": bool(feet[k] <= cg.FEET_MOVED_MAX), **_where(ph, k)}  # fmt: skip
    tilt = np.where(judged, np.nan_to_num(np.asarray(tl["tilt"], float), nan=np.inf), -np.inf)
    k = int(np.argmax(tilt))
    c["tilt_max_deg"] = {"value": round(float(tilt[k]), 2), "max_below": cg.TILT_MAX_DEG,
                         "pass": bool(tilt[k] < cg.TILT_MAX_DEG), **_where(ph, k)}  # fmt: skip
    w = round(cg.SPEED_WINDOW_S * TICK_HZ)
    speed = np.full(n, -np.inf)
    speed[w:] = np.where(judged[w:] & judged[:-w], np.nan_to_num(np.abs(arms[w:] - arms[:-w]).max(1), nan=np.inf),
                         -np.inf) / (w / TICK_HZ)  # fmt: skip
    k = int(np.argmax(speed))
    c["reached_arm_speed_rad_s"] = {"value": round(float(speed[k]), 3), "max": cg.REACHED_SPEED_MAX,
                                    "pass": bool(speed[k] <= cg.REACHED_SPEED_MAX), **_where(ph, k)}  # fmt: skip
    # token boundaries: reached vs commanded arm change over the 0.2 s after the switch (k - 1 -> k - 1 + 0.2 s)
    starts = [
        k
        for k in range(1, n)
        if ph[k] != ph[k - 1]
        and (ph[k] in BOUNDARY_PHASES or ph[k - 1] in ARM_KINDS)
        and ph[k] != "handback blend"
    ]
    each = []
    for k in starts:
        a0, a1 = k - 1, min(k - 1 + BOUNDARY_TICKS, n - 1)
        # a plan blend starts at the reached arms (Commanded), not at the held command the arm may never have reached
        c0 = arms[a0] if ph[k] in PLAN_BLENDS else cmd[a0]
        err = float(np.abs((arms[a1] - arms[a0]) - (cmd[a1] - c0)).max())
        what = f"after {ph[k - 1]}" if ph[k - 1] in ARM_KINDS else str(ph[k])
        each.append(
            {**_where(ph, k), "boundary": what, "err_rad": round(err, 4) if np.isfinite(err) else None}
        )
    errs = [e["err_rad"] for e in each]
    c["boundary_err_rad"] = {"value": max((e for e in errs if e is not None), default=0.0), "max": BOUNDARY_TOL,
                             "pass": all(e is not None and e <= BOUNDARY_TOL for e in errs), "n": len(each),
                             "each": each}  # fmt: skip
    # holds: runs of judged ticks with an unchanged (finite) arm command, >= HOLD_TICKS long; error at the run's end vs
    # the command. A hold right after the trial holds the policy's last command (a test input, not a planned goal): its
    # end error is reported in policy_holds, not judged (its clearance, contacts, feet, tilt and speed are)
    still = np.r_[
        False, judged[1:] & judged[:-1] & np.isfinite(cmd[1:]).all(1) & (cmd[1:] == cmd[:-1]).all(1)
    ]
    # A hold inside a lift path (Task 7c: arms held while the hands close or open, the path moves on after it) has no
    # goal: its end error is reported in switch_holds, not judged (SONIC lags 0.14-0.29 rad there with the arms raised)
    each, policy, switch, k = [], [], [], 1
    while k < n:
        if not still[k]:
            k += 1
            continue
        s = k - 1
        while k < n and still[k]:
            k += 1
        e = k - 1
        if e - s + 1 >= HOLD_TICKS:
            err = float(np.abs(arms[e] - cmd[e]).max())
            hold = {**_where(ph, e), "hold_s": round((e - s + 1) / TICK_HZ, 2), "err_rad": round(err, 4)}
            if s > 0 and ph[s - 1] in TRIAL_PHASES:
                policy.append(hold)
            elif ph[e] in ("startup", "descent") and ph[s] == ph[e] and e + 1 < n and ph[e + 1] == ph[e]:
                switch.append(hold)
            else:
                each.append(hold)
    c["hold_end_err_rad"] = {"value": max((x["err_rad"] for x in each), default=0.0), "max": HOLD_TOL,
                             "pass": all(x["err_rad"] <= HOLD_TOL for x in each), "n": len(each), "each": each}  # fmt: skip
    return {"criteria": c, "pass": all(v["pass"] for v in c.values()), "policy_holds": policy, "switch_holds": switch}


def phase_stats(tl: dict, idx) -> dict:
    """Min reached clearance (and its geom), table contact ticks, min foot contacts, max foot travel, tilt and reached arm
    speed over the ticks idx."""
    idx = np.asarray(idx)
    if not len(idx):
        return {}
    tab = np.asarray(tl["table"])[idx]
    k, g = np.unravel_index(np.argmin(tab), tab.shape)
    arms, w = np.asarray(tl["arms"]), round(cg.SPEED_WINDOW_S * TICK_HZ)
    lo = np.maximum(idx - w, 0)
    speed = float((np.abs(arms[idx] - arms[lo]).max(1) / (w / TICK_HZ)).max())
    return {
        "ticks": int(len(idx)),
        "min_clearance_cm": round(100 * float(tab[k, g]), 2),
        "min_clearance_geom": tl["table_names"][g],
        "min_clearance_t_s": round((idx[k] + 1) / TICK_HZ, 2),
        "contact_ticks": int(sum(bool(tl["contact"][i]) for i in idx)),
        "foot_contacts_min": int(np.asarray(tl["floor"])[idx].min()),
        "feet_moved_max_cm": round(100 * float(np.asarray(tl["feet"])[idx].max()), 2),
        "tilt_max_deg": round(float(np.asarray(tl["tilt"])[idx].max()), 2),
        "reached_arm_speed_max_rad_s": round(speed, 3),
    }


def timeline(scene, rec) -> dict:
    """Per-tick reached numbers from the recorded qpos (scene: Scene with the session's table in world coordinates)."""
    import arm_motion_planner as amp

    q = np.asarray(rec["qpos"])
    table, feet = [], []
    kin, foot = scene.robot.kin, scene.robot.foot_geoms
    for x in q:
        table.append(scene.table_distances(x, 0.2))  # runs the kinematics of x on kin
        feet.append(kin.geom_xpos[foot].copy())
    feet = np.asarray(feet)
    return {
        "phase": list(rec["phase"]), "arms": q[:, scene.arm_qadr], "cmd": np.asarray(rec["cmd"]),
        "table": np.asarray(table), "table_names": scene.table_names, "contact": list(rec["contact"]),
        "floor": np.asarray(rec["floor"]), "feet": np.linalg.norm(feet - feet[0], axis=2).max(1),
        "tilt": np.array([amp.tilt_deg(x[3:7]) for x in q]),
    }  # fmt: skip


def start_service() -> str:
    """The real plan service (closed-loop gate on) in a thread on a free localhost port; returns its address."""
    import socket

    import arm_motion_service as ams

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=ams.serve, kwargs={"port": port, "bind": "tcp://127.0.0.1"}, daemon=True).start()
    addr, deadline = f"tcp://127.0.0.1:{port}", time.monotonic() + 300
    client = ams.PlanClient(addr)
    while not client.ping():
        if time.monotonic() > deadline:
            raise SystemExit("[session] the plan service did not answer within 300 s")
    client._close()
    return addr


def _plan_entry(req: dict, rep, rpc_s: float, sim_t: float) -> dict:
    out = {"kind": req["kind"], "sim_t_s": round(sim_t, 2), "rpc_s": round(rpc_s, 2)}
    if not isinstance(rep, dict):
        return {**out, "ok": False, "reason": "no reply (timeout)" if rep is None else repr(rep)}
    st = rep.get("stats") or {}
    keep = ("gated", "passes", "half_speed", "half_speed_ran", "reached_min_table", "reached_max_speed", "min_table",
            "duration_s", "plan_s", "gate_s")  # fmt: skip
    return {
        **out,
        "ok": bool(rep.get("ok")),
        "reason": str(rep.get("reason"))[:400],
        **{k: st[k] for k in keep if k in st},
    }


def run_session(a, gap: float, addr: str, enc, ends: list) -> dict:
    """One session at one gap through the real SonicBackend (plan mode), as sonic_policy_streamer runs it with --trials,
    --plan-server, --init-pose and --table; only Enter (stream_backends.enter_pressed and the gate input) is scripted:
    each operator gate is pressed after 1 s, and more than PLAN_GATE_DIR_GATES refusals in a row abort the session."""
    import arm_motion_planner as amp
    import stream_backends as sb

    robot, dec = Robot(), Decoder()
    settle, stance_tok = stand_at_stance(robot, dec, enc)
    settle.update(face_forward(robot, dec, stance_tok))
    table_geom = with_table(robot, gap)
    edge = float(robot.m.body("table").pos[0] - 0.4)
    scene = amp.Scene(
        amp.TableBox(edge, TABLE_TOP_Z)
    )  # the same table in world coordinates: the reached numbers
    pub = LockstepPub(robot, dec, stance_tok, scene, table_geom)
    tracker = Commanded(pub)
    ns = argparse.Namespace(
        action_space="sonic78", ready_pose=None, init_pose=a.init_pose, debug_cut=None, max_token_step=0.0,
        gate_dir=None, handoff_blend_s=HANDOFF_BLEND_S, start="standing", end="planner", plan_server=addr,
        table=amp.TableBox.from_gap(gap, TABLE_TOP_Z), chunk_anchor_s=0.0,
    )  # fmt: skip
    be = sb.SonicBackend(ns, pub, SimState(pub), tracker, FPS, None)
    tracker.be, pub.on_pose_switch = be, tracker.pose_switch
    plans, refusals, last_reason = [], [0], [""]
    # observers only (the call goes through unchanged): reply logging, the played reply for the commanded arms
    rpc, try_plan, play_reply = be._rpc, be._try_plan, be._play_reply

    def logged_rpc(req):
        t0 = time.monotonic()
        rep = rpc(req)
        plans.append(_plan_entry(req, rep, time.monotonic() - t0, pub.n / TICK_HZ))
        return rep

    def counted_try(kind, goal):
        reason = try_plan(kind, goal)
        refusals[0] = 0 if reason is None else refusals[0] + 1
        last_reason[0] = f"{kind}: {reason}"
        return reason

    def kept_reply(kind, rep):
        tracker.rep = rep
        return play_reply(kind, rep)

    be._rpc, be._try_plan, be._play_reply = logged_rpc, counted_try, kept_reply

    def enter(pending: bytearray) -> bool:
        pending += b"."  # polled once per tick
        if len(pending) < GATE_TICKS:
            return False
        if refusals[0] > sb.PLAN_GATE_DIR_GATES:
            raise SessionAbortedError(f"{refusals[0]} refusals in a row, the last: {last_reason[0]}")
        return True

    def typed(prompt: str = "") -> str:
        """gate() without --gate-dir: in PLANNER mode the deploy holds the stance for 1 s; in POSE mode holding()
        sends meanwhile, 1 s of its ticks."""
        n0, deadline = pub.n, time.monotonic() + 60
        if pub.planner_mode:
            for _ in range(GATE_TICKS):
                pub.tick(stance_tok, np.zeros(14), "PLANNER")
        while pub.n < n0 + GATE_TICKS:
            if time.monotonic() > deadline:
                raise RuntimeError("no holding() ticks at an operator gate")
            time.sleep(0.005)
        return ""

    saved, sb.enter_pressed, sb.input = sb.enter_pressed, enter, typed
    aborted, wall0 = None, time.monotonic()
    try:
        be.connect()
        for trial in range(a.trials):
            if not be.at_ready:
                be.take_over(trial, a.trials)  # ends at the init pose (planned)
            with be.holding():
                sb.gate(f"ready.{trial}", None, f"trial {trial + 1}/{a.trials}: ", consume=True)
            for _ in range(WAIT_TICKS):
                be.wait_tick()
            arms1, hands1, _ = ends[trial % len(ends)]
            chunk, tracker.chunk_arms = trial_chunk(*be.init, arms1, hands1, enc)
            be.begin(chunk, None)
            for i in range(round(CHUNK_S * TICK_HZ)):
                be.episode_tick(i / TICK_HZ, i, 0.0)
            be.finish(to_ready=True)  # Enter, hands open, planned return to the init pose
            with be.holding():
                sb.gate("verdict", None)
        be.finish()  # Enter, hands open, planned descent, hand-back blend, PLANNER mode
        for _ in range(round(PLANNER_HOLD_S * TICK_HZ)):
            pub.tick(stance_tok, np.zeros(14), "PLANNER")
    except SessionAbortedError as e:
        aborted = str(e)
    finally:
        sb.enter_pressed = saved
        del sb.input
    wall = time.monotonic() - wall0
    tl = timeline(scene, pub.rec)
    res = session_criteria(tl)
    ph = np.asarray(tl["phase"])
    runs, k = [], 0
    while k < len(ph):
        e = k
        while e + 1 < len(ph) and ph[e + 1] == ph[k]:
            e += 1
        runs.append([str(ph[k]), round(k / TICK_HZ, 2), round((e + 1) / TICK_HZ, 2),
                     round(100 * float(tl["table"][k : e + 1].min()), 2)])  # fmt: skip
        k = e + 1
    trial = np.isin(ph, TRIAL_PHASES)
    if a.record:
        Path(a.record).mkdir(parents=True, exist_ok=True)
        g = np.argmin(tl["table"], 1)
        np.savez(Path(a.record) / f"session_gap{gap * 100:.0f}.npz", qpos=np.asarray(pub.rec["qpos"]), phase=ph,
                 table_min=tl["table"].min(1), table_geom=np.asarray(tl["table_names"])[g],
                 contact=np.asarray(tl["contact"]), table_edge_x=edge, gap=gap)  # fmt: skip
    rpc_s = [p["rpc_s"] for p in plans]
    return {
        "pass": bool(res["pass"] and aborted is None),
        "aborted": aborted,
        "criteria": res["criteria"],
        "policy_holds_not_judged": res["policy_holds"],
        "switch_holds_not_judged": res["switch_holds"],
        "trial_phase_not_judged": phase_stats(tl, np.flatnonzero(trial)),
        "judged_phases": phase_stats(tl, np.flatnonzero(~trial)),
        "phases": {p: phase_stats(tl, np.flatnonzero(ph == p)) for p in dict.fromkeys(ph)},
        "plans": plans,
        "refusals": [p for p in plans if not p["ok"]],
        "timings": {
            "sim_s": round(len(ph) / TICK_HZ, 2),
            "wall_s": round(wall, 1),
            "rpcs": len(plans),
            "rpc_s_total": round(sum(rpc_s), 1),
            "rpc_s_max": max(rpc_s, default=0.0),
        },  # fmt: skip
        "end_poses": [e[2] for e in ends],
        "settle": {
            k: settle[k] for k in ("fell", "settle_tilt_max_deg", "heading_settle_s", "heading_turned_deg")
        },
        "table_edge_world_x_m": round(edge, 4),
        "runs": runs,
    }


def session(a):
    """--gaps sessions through the real SonicBackend; prints (and with --out writes) the JSON results."""
    import arm_motion_planner as amp
    from make_init_pose import check_pose, load_init_pose

    enc = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    init_arms, init_hands = load_init_pose(a.init_pose)
    if a.end_poses:
        z = np.load(a.end_poses)
        hands = z["hands"] if "hands" in z else np.zeros_like(z["arms"])
        given = [
            (x, h, {"file": str(a.end_poses), "row": i})
            for i, (x, h) in enumerate(zip(z["arms"], hands, strict=True))
        ]
    addr = start_service()
    results = {}
    for gap in a.gaps:
        key = f"gap_{gap * 100:.0f}cm"
        try:  # the init pose must validate as a goal at this gap (8 cm margin)
            init_clear = check_pose(
                amp.Scene(amp.TableBox.from_gap(gap, TABLE_TOP_Z)), init_arms, init_hands, amp.Limits()
            )
        except amp.Refused as e:
            results[key] = {"pass": False, "init_pose_refused": e.reason}
            continue
        ends = given if a.end_poses else end_poses(gap, a.trials)
        results[key] = {**run_session(a, gap, addr, enc, ends), "init_pose_clearances": init_clear}
        r = results[key]
        print(f"[session] {key}: pass {r['pass']} aborted {r['aborted']} "
              f"{ {k: (v['value'], v['pass']) for k, v in r['criteria'].items()} }", flush=True)  # fmt: skip
    out = json.dumps(
        {"init_pose": str(a.init_pose), "trials": a.trials, "results": results}, indent=1, default=float
    )
    print(out)
    if a.out:
        Path(a.out).write_text(out + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--out", required=True)
    s.add_argument("--init-pose", required=True, type=Path, help="make_init_pose.py file (arms, hands)")
    s.add_argument("--gap", type=float, required=True, help="table near edge in front of the torso, m")
    s.add_argument("--top-z", type=float, default=TABLE_TOP_Z)
    s.add_argument(
        "--no-gate", action="store_true", help="skip the closed-loop gate (offline comparison only)"
    )
    s = sub.add_parser("check")
    s.add_argument("--startup", required=True)
    s.add_argument("--gaps", type=float, nargs="+", default=[0.20, 0.25, 0.30])
    s.add_argument("--record", help="directory: save reached qpos per 50 Hz tick for rendering")
    s = sub.add_parser("session")
    s.add_argument(
        "--init-pose", required=True, type=Path, help="make_init_pose.py file, validated at every gap"
    )
    s.add_argument("--gaps", type=float, nargs="+", default=[0.20, 0.25, 0.30])
    s.add_argument("--trials", type=int, default=3)
    s.add_argument("--end-poses", type=Path, help=".npz arms [K, 14] (hands [K, 14], default open): the trials' end "
                   "poses, in turn; default: END_GRID per gap (mink IK, 4-8 cm above the top)")  # fmt: skip
    s.add_argument(
        "--record", help="directory: reached qpos, phase, clearance and contact per 50 Hz tick (video)"
    )
    s.add_argument("--out", help="also write the JSON results to this file")
    a = p.parse_args()
    {"plan": plan, "check": check, "session": session}[a.cmd](a)
