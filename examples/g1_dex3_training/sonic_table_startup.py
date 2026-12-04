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

Stance = the arm pose the official deploy reaches in planner mode (measured in sim, streamer logs 2026-09-24).
Usage (GEAR_ROOT=<GR00T-WholeBodyControl checkout>, or the audit container with /gear_sonic mounted):
  python make_init_pose.py init.npz --gap 0.20 --left 0.30 0.20 0.92 --right 0.30 -0.20 0.92
  python sonic_table_startup.py plan --init-pose init.npz --gap 0.20 --out startup.npz
  python sonic_table_startup.py check --startup startup.npz --gaps 0.20 0.25 0.30
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import time
from pathlib import Path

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
    """Startup and shutdown paths for one init pose and table, planned with arm_motion_planner.plan from the nominal
    state (R1: legs and waist DEFAULT, upright, take-over = the same state, hands measured = command). Forward: arm path
    stance -> init arms (hands 0), then a hand path 0 -> init hands if they are not 0. Reverse: a hand path init hands
    -> 0 (if needed), then the descent init arms -> stance (hands 0). Hands never move during an arm path.
    Each segment passes the closed-loop gate (closed_loop_gate.close_loop; --no-gate skips it, offline comparison only)
    from the token held before it: the startup from the stance token (stands in for the planner token), every later
    segment from the previous segment's last token (the reverse from the forward path's last token)."""
    import arm_motion_planner as amp
    import closed_loop_gate as cg
    from make_init_pose import load_init_pose

    init_arms, init_hands = load_init_pose(a.init_pose)
    table = amp.TableBox.from_gap(a.gap, a.top_z)
    enc = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    zero = np.zeros(14)
    gate = None if a.no_gate else functools.partial(cg.close_loop, budget_s=a.gate_budget_s)

    def run(kind, arms, hands, goal, held):
        body = DEFAULT.copy()
        body[15:29] = arms
        state = amp.RobotState(body, hands, hands, np.array([1.0, 0, 0, 0]), 0.0)
        # take-over from the state the request uses (here the R1 nominal state), never a separate nominal pose
        takeover = amp.Takeover(state.body_q[:12].copy(), amp.yaw_deg(state.base_quat))
        req = amp.PlanRequest(0, kind, state, goal, table, takeover, amp.Limits(), held_token=held)
        t0 = time.monotonic()
        res = amp.plan(req, enc, gate=gate)
        res.stats["plan_and_gate_s"] = time.monotonic() - t0
        if not res.ok:
            raise SystemExit(
                f"[plan] {kind} refused after {res.stats['plan_and_gate_s']:.1f} s: {res.reason}"
            )
        reached = "" if gate is None else (
            f", reached min table {res.stats['reached_min_table'] * 100:.2f} cm, passes {res.stats['passes']}, "
            f"half speed {res.stats['half_speed']}"
        )  # fmt: skip
        print(f"[plan] {kind}: {res.stats['duration_s']:.1f} s, min table {res.stats['min_table'] * 100:.2f} cm"
              f"{reached}, planned in {res.stats['plan_and_gate_s']:.1f} s", flush=True)  # fmt: skip
        return res

    start = run("startup", STANCE_ARMS, zero, init_arms, cg.pose_token(STANCE_ARMS, enc))
    at_init = start.arms[-1]  # = init arms clipped into the joint range (R9)
    fwd = [("startup", start)]
    held = start.tokens[-1]
    if np.any(init_hands != 0):
        fwd.append(("hands", run("hands", at_init, zero, init_hands, held)))
    arms, hands, tokens, segments = concat(fwd, held=None)
    # the reverse starts where the streamer rests: the forward path's last token and hands (clipped, R9)
    rev = []
    if np.any(hands[-1] != 0):
        rev.append(("hands", run("hands", at_init, hands[-1], zero, tokens[-1])))
    rev.append(("descent", run("descent", at_init, zero, STANCE_ARMS, tokens[-1])))
    rev_arms, rev_hands, rev_tokens, rev_segments = concat(rev, held=tokens[-1])
    for x, h, t, segs in ((arms, hands, tokens, segments), (rev_arms, rev_hands, rev_tokens, rev_segments)):
        both = (np.abs(np.diff(x, axis=0)).max(1) > 0) & (np.abs(np.diff(h, axis=0)).max(1) > 0)
        assert not both.any(), f"arms and hands change together at rows {np.flatnonzero(both)[:5]}"
        for sg in segs:  # a hand path holds one token: the one held before it
            if sg["hands_only"]:
                a0, b0 = sg["rows"]
                held_tok = tokens[-1] if t is rev_tokens and a0 == 0 else t[a0 - 1]
                assert (t[a0:b0] == held_tok).all(), "a hand path must hold the token held before it"
    init_meta = json.loads(str(np.load(a.init_pose)["meta"]))
    meta = {
        "fps": FPS,
        "duration_s": len(arms) / FPS,
        "reverse_duration_s": len(rev_arms) / FPS,
        "max_joint_speed_rad_s": float(np.abs(np.diff(np.c_[arms, hands], axis=0)).max() * FPS),
        "planner": "arm_motion_planner.plan (mink), nominal state (R1)",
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


def check(a):
    z = np.load(a.startup)
    meta = json.loads(str(z["meta"]))
    enc = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    results = {}
    for gap in a.gaps:
        robot, dec = Robot(), Decoder()
        stand = enc.encode(generic_encoder_inputs(DEFAULT[None], 50, robot.limits)[0])[0]
        body0 = DEFAULT.copy()
        body0[15:29] = STANCE_ARMS
        stance = enc.encode(generic_encoder_inputs(body0[None], 50, robot.limits)[0])[0]
        info = startup_hang(robot, dec, stand)
        for i in range(100):  # 2 s token blend to the planner-stance arms (stands in for the planner handoff)
            w = (i + 1) / 100
            robot.step(dec((1 - w) * stand + w * stance, *robot.state()))
        for _ in range(50):
            robot.step(dec(stance, *robot.state()))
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
                float(np.abs(robot.state()[0][15:29] - STANCE_ARMS).max()), 3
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
    s.add_argument("--gate-budget-s", type=float, default=20.0, help="gate wall time; 20 s = the service's (offline "
                   "diagnostics may raise it to see the half-speed retry)")  # fmt: skip
    s = sub.add_parser("check")
    s.add_argument("--startup", required=True)
    s.add_argument("--gaps", type=float, nargs="+", default=[0.05, 0.085, 0.12])
    s.add_argument("--record", help="directory: save reached qpos per 50 Hz tick for rendering")
    a = p.parse_args()
    plan(a) if a.cmd == "plan" else check(a)
