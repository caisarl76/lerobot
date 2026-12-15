"""Task 8 deploy-sim check of the table-safe arm motion (spec 2026-12-03-g1-mink-table-safe-arm-motion-design.md,
"Verification"): NVIDIA's g1_deploy_onnx_ref in MuJoCo (sonic_official_sim_host.py NO_OBJECTS=1 TRIALS=n), the plan
service (arm_motion_service.py) and sonic_policy_streamer.py --trials --plan-server with a scripted policy.

  serve    sonic_policy_server's info/chunk protocol (msgpack over ZMQ REP). Each trial's chunk is the encoded 2 s move
           from the init pose to the trial's end pose (sonic_table_startup.trial_chunk, the offline session's trial):
           row i of --end-poses for trial i (cycling). No images (image_keys []), 28D state. The trial is counted from
           the streamer's info requests: one at its start, then one per trial (the per-trial model check).
  stream   sonic_policy_streamer.main() with a recording hook (the streamer itself unchanged): GATE/stream_log.jsonl gets
           one line per main-thread send (wall, phase), the holding() spans, every plan request and reply summary, every
           played reply's arms, every _try_plan outcome and a --debug-cut; GATE/phase holds the current phase (video
           caption), GATE/cut is written just before a cut, GATE/done at the end. No camera: cv2 is stubbed if absent.
  analyze  one run directory (sim/ + gate/): the per-tick timeline in the offline session's form, judged with
           sonic_table_startup.session_criteria; feet and pivot numbers (ankle_roll links, pelvis yaw) and what the
           planner's feet check (Scene.feet_moved) read at each request; with a cut, the 10 s after it.

Streamer flags for a session (no camera, one chunk per trial, the episode = the 2 s chunk):
  --policy-server tcp://localhost:5560 --images zmq --task scripted --duration-s 2.0 --max-camera-age-s inf
  --replan-s 10 --max-chunk-age-s 3 --trials N --session-dir DIR --gate-dir GATE --dex3-right-order swap
  --plan-server tcp://localhost:5591 --init-pose INIT.npz --table NEAR_X,TOP_Z
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

TICK_HZ = 50


# ---------------------------------------------------------------- serve
def chunks(init_pose: Path, end_poses: Path, legs=None) -> list[np.ndarray]:
    """Encoded trial chunks; legs (12): encode with these legs and an upright waist (the planner's stance_lower)."""
    from make_init_pose import load_init_pose
    from sonic_roundtrip_audit import MODEL
    from sonic_table_startup import trial_chunk
    from sonic_targets import NOMINAL_BODY, SonicEncoder

    enc = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    arms0, hands0 = load_init_pose(init_pose)
    z = np.load(end_poses)
    hands = z["hands"] if "hands" in z else np.zeros_like(z["arms"])
    lower = None if legs is None else np.r_[legs, NOMINAL_BODY[12:15]]
    return [trial_chunk(arms0, hands0, a, h, enc, lower)[0] for a, h in zip(z["arms"], hands, strict=True)]


def takeover_legs(gate_dir: Path | None):
    """The take-over legs of the session's last plan request (GATE/stream_log.jsonl), or None."""
    log = gate_dir / "stream_log.jsonl" if gate_dir else None
    if not (log and log.exists()):
        return None
    legs = [json.loads(x)["takeover_legs"] for x in log.read_text().splitlines() if '"takeover_legs"' in x]
    return np.asarray(legs[-1], float) if legs else None


def serve(a) -> None:
    import msgpack
    import zmq

    table = chunks(a.init_pose, a.end_poses)
    sock = zmq.Context().socket(zmq.REP)
    sock.bind(f"tcp://*:{a.port}")
    print(f"[scripted] ready on port {a.port}: {len(table)} end poses, chunk {table[0].shape}", flush=True)
    infos, legs_used = 0, None
    while True:
        req = msgpack.unpackb(sock.recv(), raw=False)
        if req.get("op") == "info":
            infos += 1
            rep = {
                "image_keys": [],
                "n_obs": 1,
                "shapes": {},
                "model": f"scripted:{a.end_poses}",
                "state_dim": 28,
            }
        else:
            trial = max(
                infos - 2, 0
            )  # info 1 = the streamer's start (then 3 warm-up chunks), info 2 + i = trial i
            legs = takeover_legs(a.gate_dir)  # user 12-11: trial tokens with the take-over legs (sim harness)
            if legs is not None and (legs_used is None or not np.array_equal(legs, legs_used)):
                table, legs_used = chunks(a.init_pose, a.end_poses, legs), legs
                print(f"[scripted] trial chunks encoded with the take-over legs", flush=True)
            c = np.ascontiguousarray(table[trial % len(table)], np.float32)
            rep = {"chunk": c.tobytes(), "shape": list(c.shape), "latency_s": 0.0}
            print(f"[scripted] chunk for trial {trial} (end pose {trial % len(table)})", flush=True)
        sock.send(msgpack.packb(rep, use_bin_type=True))


# ---------------------------------------------------------------- stream
def _j(x):
    return x.tolist() if isinstance(x, np.ndarray) else x


def stream(argv: list[str]) -> None:
    try:
        import cv2  # noqa: F401
    except ImportError:  # no camera and no images: the streamer only imports it
        import types

        sys.modules["cv2"] = types.ModuleType("cv2")
    import sonic_policy_streamer as sps
    import stream_backends as sb
    from wbc_common import write_done

    if "--sim-feet-tol" in argv:  # deploy sim: the streamer's own checks use the plan service's sim caps (user 12-14)
        import arm_motion_planner as amp

        i = argv.index("--sim-feet-tol")
        m, deg, yaw = (float(x) for x in argv[i + 1].split(","))
        amp.SIM_CAPS.update(feet_tol_m=m, feet_tol_deg=deg, takeover_yaw_deg=yaw)
        argv = argv[:i] + argv[i + 2 :]
    gate = Path(argv[argv.index("--gate-dir") + 1])
    gate.mkdir(parents=True, exist_ok=True)
    out, lock, last = open(gate / "stream_log.jsonl", "a", buffering=1), threading.Lock(), [None]  # noqa: SIM115

    def log(**kw):
        with lock:
            out.write(json.dumps({"w": time.time(), **{k: _j(v) for k, v in kw.items()}}) + "\n")

    def phase_file(p):
        if p != last[0]:
            last[0] = p
            (gate / ".phase.tmp").write_text(p)
            (gate / ".phase.tmp").replace(gate / "phase")

    be = sb.SonicBackend
    send, holding, rpc, play, try_plan, cut = (
        be.send,
        be.holding,
        be._rpc,
        be._play_reply,
        be._try_plan,
        be._debug_cut,
    )

    def send_(self, token, hands, phase, *args, **kw):
        send(self, token, hands, phase, *args, **kw)
        log(p=phase)
        phase_file(phase)

    @contextlib.contextmanager
    def holding_(self):
        log(hold=1)
        phase_file("holding")
        try:
            with holding(self):
                yield
        finally:
            log(hold=0)

    def rpc_(self, req):
        st = req["state"]
        log(req=req["kind"], id=req["request_id"], body_q=st["body_q"], base_quat=st["base_quat"],
            takeover_legs=req["takeover"]["legs"], takeover_yaw=req["takeover"]["yaw"], stance=self.stance_arms)  # fmt: skip
        rep = rpc(self, req)
        if isinstance(rep, dict):
            s = rep.get("stats") or {}
            keep = (
                "gated",
                "passes",
                "half_speed",
                "reached_min_table",
                "min_table",
                "duration_s",
                "plan_s",
                "gate_s",
            )
            log(rep=req["kind"], id=req["request_id"], ok=bool(rep.get("ok")), reason=str(rep.get("reason"))[:600],
                stats={k: _j(s[k]) for k in keep if k in s})  # fmt: skip
        else:
            log(
                rep=req["kind"],
                id=req["request_id"],
                ok=False,
                reason="no reply" if rep is None else repr(rep),
            )
        return rep

    def try_plan_(self, kind, goal):
        reason = try_plan(self, kind, goal)
        log(tried=kind, reason=reason)
        return reason

    def play_(self, kind, rep):
        log(reply=kind, arms=np.asarray(rep.get("arms", []), float), fps=rep.get("fps"))
        return play(self, kind, rep)

    def cut_(self, mode):
        log(cut=mode, phase=self.cut[0])
        (gate / "cut").write_text(f"{mode} after {sb.DEBUG_CUT_TICKS} ticks of {self.cut[0]}")
        out.flush()
        return cut(self, mode)

    be.send, be.holding, be._rpc, be._play_reply, be._try_plan, be._debug_cut = (
        send_, holding_, rpc_, play_, try_plan_, cut_
    )  # fmt: skip
    sys.argv = ["sonic_policy_streamer.py", *argv]
    end = "completed"
    try:
        sps.main()
    except BaseException as e:
        end = repr(e)
        raise
    finally:
        log(end=end)
        write_done(gate, end)


# ---------------------------------------------------------------- analyze
def _yaw(rot) -> float:
    return float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))


def _wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def _commanded(ticks, replies, stance, init_arms, chunk_arms, reached_at) -> np.ndarray:
    """Commanded arms per streamer tick, as sonic_table_startup.Commanded models it: nan before the POSE switch (the
    "planner token" ticks), then the take-over stance; plan blends linear from the reached arms to the reply's first
    row over PLAN_BLEND_TICKS; arm paths the reply rows at 50 Hz; blend in to the chunk's first row over 1 s; the episode
    the chunk; the hand-back blend to the stance over 2 s; unchanged otherwise (holds, hand paths)."""
    from sonic_table_startup import ARM_KINDS, FPS, HANDOFF_BLEND_S, PLAN_BLENDS
    from stream_backends import PLAN_BLEND_TICKS

    cmd, cur = np.full((len(ticks), 14), np.nan), np.full(14, np.nan)
    prev, i, start, rep, trial = None, 0, None, None, -1
    for k, (w, ph) in enumerate(ticks):
        if ph != prev:
            i, start = 0, cur.copy()
            if prev == "planner token":
                start = cur = np.asarray(stance, float).copy()
            if ph in PLAN_BLENDS or ph in ARM_KINDS:
                kind = ph.replace(" blend", "")
                rep = next((r for r in reversed(replies) if r["reply"] == kind and r["w"] <= w), None)
            if ph in PLAN_BLENDS:
                start = reached_at(w - 1 / TICK_HZ)
            if ph == "blend in":
                trial += 1
        prev = ph
        if ph in PLAN_BLENDS and rep is not None:
            wgt = min((i + 1) / PLAN_BLEND_TICKS, 1.0)
            cur = (1 - wgt) * start + wgt * np.asarray(rep["arms"][0], float)
        elif ph in ARM_KINDS and rep is not None:
            rows, fps = np.asarray(rep["arms"], float), float(rep["fps"])
            xs = np.r_[np.arange(0, len(rows) - 1, fps / TICK_HZ), len(rows) - 1]
            x = xs[min(i, len(xs) - 1)]
            j = min(int(x), len(rows) - 2)
            cur = rows[j] + (x - j) * (rows[j + 1] - rows[j])
        elif ph == "blend in":
            wgt = min((i + 1) / TICK_HZ, 1.0)
            cur = (1 - wgt) * start + wgt * init_arms
        elif ph == "episode":
            arms = chunk_arms[trial % len(chunk_arms)]
            t = np.arange(len(arms)) / FPS
            cur = np.array([np.interp(i / TICK_HZ, t, arms[:, j]) for j in range(14)])
        elif ph == "handback blend":
            wgt = min((i + 1) / round(HANDOFF_BLEND_S * TICK_HZ), 1.0)
            cur = (1 - wgt) * start + wgt * np.asarray(stance, float)
        i += 1
        cmd[k] = cur
    return cmd


def analyze(a) -> dict:
    import arm_motion_planner as amp
    from make_init_pose import load_init_pose
    from sonic_table_startup import CHUNK_S, FPS, TABLE_TOP_Z, TRIAL_PHASES, phase_stats, session_criteria

    run = Path(a.run)
    sim = np.load(run / "sim" / "sim_state.npz")
    names = dict(json.loads((run / "sim" / "qpos_joints.json").read_text()))
    events = [
        json.loads(x) for x in (run / "gate" / "stream_log.jsonl").read_text().splitlines() if x.strip()
    ]
    ev_text = (run / "sim" / "events.txt").read_text().splitlines()
    placed = next(x for x in ev_text if "table placed" in x)
    edge = float(placed.split("x = ")[1].split(" m")[0])

    # the planner's model (scene_43dof + this table, world frame); the sim's qpos columns mapped by joint name
    table_y = float(sim["pelvis"][0][1])
    scene = amp.Scene(amp.TableBox(edge, TABLE_TOP_Z, y=table_y))
    m = scene.m
    cols = np.zeros(m.nq, int)
    for j in range(m.njnt):
        n, adr = m.joint(j).name, m.jnt_qposadr[j]
        width = 7 if j == 0 else 1
        src = names[n] if j else names[next(k for k in names if names[k] == 0)]
        cols[adr : adr + width] = np.arange(src, src + width)
    q = np.asarray(sim["qpos"])[:, cols]
    wall, n = np.asarray(sim["wall"], float), len(q)

    # streamer ticks and spans
    ticks = [(e["w"], e["p"]) for e in events if "p" in e]
    tw = np.array([t[0] for t in ticks])
    holds, h0 = [], None
    for e in events:
        if e.get("hold") == 1:
            h0 = e["w"]
        elif e.get("hold") == 0 and h0 is not None:
            holds.append((h0, e["w"]))
            h0 = None
    if h0 is not None:
        holds.append((h0, np.inf))
    replies = [e for e in events if "reply" in e]
    reqs = [e for e in events if "req" in e]
    reps = {e["id"]: e for e in events if "rep" in e}
    tried = [e for e in events if "tried" in e]
    cut = next((e for e in events if "cut" in e), None)
    stance = np.asarray(reqs[0]["stance"], float) if reqs else np.full(14, np.nan)
    init_arms, _ = load_init_pose(a.init_pose)
    # trial_chunk's arms (same schedule; its tokens are not needed here)
    nn = round(CHUNK_S * FPS) + 1
    sched = (0.5 - 0.5 * np.cos(np.pi * np.clip(np.arange(nn) / (nn - 10), 0, 1)))[:, None]
    chunk_arms = [init_arms + sched * (arms1 - init_arms) for arms1 in np.load(a.end_poses)["arms"]]

    arm_cols = scene.arm_qadr

    def row_at(w):
        return int(np.clip(np.searchsorted(wall, w), 0, n - 1))

    cmd_t = _commanded(ticks, replies, stance, init_arms, chunk_arms, lambda w: q[row_at(w), arm_cols])

    # per host row: phase and command of the newest streamer tick at or before it
    k_t = np.searchsorted(tw, wall, side="right") - 1
    phase, cmd = [], np.full((n, 14), np.nan)
    end_w = next((e["w"] for e in events if "end" in e), np.inf)
    for r in range(n):
        k = k_t[r]
        in_hold = any(s <= wall[r] <= e for s, e in holds)
        if k < 0:
            phase.append("PLANNER")
            continue
        cmd[r] = cmd_t[k]
        if wall[r] - tw[k] <= 0.06:
            phase.append(ticks[k][1])
        elif in_hold:
            phase.append("holding")
        elif cut is not None and wall[r] >= cut["w"]:
            phase.append("after cut")
        elif ticks[k][1] == "handback blend" or wall[r] >= end_w:
            phase.append("PLANNER")
        else:
            phase.append(ticks[k][1])  # a late tick (<= one missed send): still that phase
    phase = np.asarray(phase)

    # reached numbers
    kin, foot = scene.robot.kin, scene.robot.foot_geoms
    lid, rid = (m.body(f"{s}_ankle_roll_link").id for s in ("left", "right"))
    table, feet, ank = [], [], []
    for x in q:
        table.append(scene.table_distances(x, 0.2))
        feet.append(kin.geom_xpos[foot].copy())
        ank.append([*kin.xpos[lid][:2], _yaw(kin.xmat[lid].reshape(3, 3)), *kin.xpos[rid][:2],
                    _yaw(kin.xmat[rid].reshape(3, 3))])  # fmt: skip
    table, feet, ank = np.asarray(table), np.asarray(feet), np.asarray(ank)
    hits = np.asarray(sim["table_hits"])
    contact = [scene.table_names[int(np.argmin(table[r]))] if hits[r] else "" for r in range(n)]
    pel_yaw = np.array([amp.yaw_deg(x[3:7]) for x in q])
    tl = {
        "phase": list(phase), "arms": q[:, arm_cols], "cmd": cmd, "table": table, "table_names": scene.table_names,
        "contact": contact, "floor": np.asarray(sim["floor_contacts"]),
        "feet": np.linalg.norm(feet - feet[0], axis=2).max(1), "tilt": np.array([amp.tilt_deg(x[3:7]) for x in q]),
    }  # fmt: skip
    out = {"run": str(run), "table_edge_world_x_m": edge, "table_y_m": table_y, "rows": n}

    # take-over: the first POSE-mode row (after the planner-token ticks)
    pose_w = next((t for t, p in ticks if p != "planner token"), None)
    k0 = row_at(pose_w) if pose_w is not None else 0
    out["takeover"] = {"sim_t_s": round(float(sim["t"][k0]), 2), "pelvis_yaw_deg": round(float(pel_yaw[k0]), 2),
                       "pelvis_xy_m": np.round(q[k0, :2], 4).tolist(),
                       "table_near_x_in_takeover_frame_m": round(edge - float(q[k0, 0]), 4)}  # fmt: skip

    def feet_now(r):
        """World truth at row r vs the take-over row: pelvis yaw change, each ankle's yaw change and slide, inter-ankle
        distance change."""
        a0, a1 = ank[k0], ank[r]
        d0, d1 = np.hypot(*(a0[3:5] - a0[:2])), np.hypot(*(a1[3:5] - a1[:2]))
        return {
            "pelvis_yaw_change_deg": round(float(_wrap(pel_yaw[r] - pel_yaw[k0])), 2),
            "left_yaw_change_deg": round(float(_wrap(a1[2] - a0[2])), 2),
            "right_yaw_change_deg": round(float(_wrap(a1[5] - a0[5])), 2),
            "left_slide_cm": round(100 * float(np.hypot(*(a1[:2] - a0[:2]))), 2),
            "right_slide_cm": round(100 * float(np.hypot(*(a1[3:5] - a0[3:5]))), 2),
            "inter_ankle_change_cm": round(100 * float(d1 - d0), 2),
        }

    after = np.arange(k0, n)
    out["feet_pivot"] = {
        "at_end": feet_now(n - 1),
        "max_abs": {
            k: max(abs(feet_now(r)[k]) for r in after[:: max(1, len(after) // 400)]) for k in feet_now(k0)
        },
    }
    # every plan request: what the planner's feet check read (legs + yaw of the request) and the world truth then
    out["requests"] = []
    for e in reqs:
        legs, yaw = np.asarray(e["body_q"], float)[:12], amp.yaw_deg(e["base_quat"])
        moved_m, moved_deg = scene.feet_moved(
            legs, np.asarray(e["takeover_legs"], float), yaw - e["takeover_yaw"]
        )
        rp = reps.get(e["id"], {})
        out["requests"].append({
            "id": e["id"], "kind": e["req"], "sim_t_s": round(float(sim["t"][row_at(e["w"])]), 2),
            "ok": rp.get("ok"), "reason": rp.get("reason"), "stats": rp.get("stats"),
            "planner_feet_check": {"translation_cm": round(100 * moved_m, 2), "relative_yaw_deg": round(moved_deg, 2),
                                   "yaw_since_takeover_deg": round(float(_wrap(yaw - e["takeover_yaw"])), 2)},
            "world": feet_now(row_at(e["w"])),
        })  # fmt: skip
    out["refusals"] = [r for r in out["requests"] if not r["ok"]]
    out["streamer_refusals"] = [
        {"kind": e["tried"], "sim_t_s": round(float(sim["t"][row_at(e["w"])]), 2), "reason": e["reason"]}
        for e in tried
        if e["reason"] is not None
    ]
    out["end"] = next((e["end"] for e in events if "end" in e), None)

    if cut is None:
        res = session_criteria(tl)
        trial = np.isin(phase, TRIAL_PHASES)
        out.update(
            pass_=bool(res["pass"]),
            criteria=res["criteria"],
            policy_holds_not_judged=res["policy_holds"],
            trial_phase_not_judged=phase_stats(tl, np.flatnonzero(trial)),
            judged_phases=phase_stats(tl, np.flatnonzero(~trial)),
            phases={p: phase_stats(tl, np.flatnonzero(phase == p)) for p in dict.fromkeys(phase)},
        )
    else:  # the 10 s after the cut
        kc = row_at(cut["w"])
        win = np.arange(kc, n)
        tok = np.asarray(sim["token_state"], float)
        act = np.asarray(sim["planner_active"], float)
        arms = q[:, arm_cols]
        hq = np.asarray(sim["hand_q"], float)
        out["cut"] = {
            "mode": cut["cut"], "phase": cut["phase"], "sim_t_s": round(float(sim["t"][kc]), 2),
            "after_s": round(float(sim["t"][-1] - sim["t"][kc]), 2),
            "arm_travel_max_rad": round(float(np.abs(arms[win] - arms[kc]).max()), 4),
            "hand_travel_max_rad": round(float(np.abs(hq[win] - hq[kc]).max()), 4),
            "min_clearance_cm": round(100 * float(table[win].min()), 2),
            "min_clearance_geom": scene.table_names[int(np.unravel_index(np.argmin(table[win]), table[win].shape)[1])],
            "contact_rows": int((hits[win] > 0).sum()),
            "foot_contacts_min": int(np.asarray(sim["floor_contacts"])[win].min()),
            "feet_travel_cm": round(100 * float(np.linalg.norm(feet[win] - feet[kc], axis=2).max()), 2),
            "tilt_max_deg": round(float(tl["tilt"][win].max()), 2),
            "planner_active_at_cut": float(act[kc]), "planner_active_values_after": sorted(set(np.unique(act[win][np.isfinite(act[win])]).tolist())),
            "token_change_max": round(float(np.nanmax(np.abs(tok[win] - tok[kc]))), 4) if np.isfinite(tok[kc]).all() else None,
            "feet_pivot": feet_now(n - 1),
        }  # fmt: skip
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "stream":
        stream(sys.argv[2:])
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=5560)
    s.add_argument("--init-pose", type=Path, required=True)
    s.add_argument(
        "--end-poses", type=Path, required=True, help=".npz arms [K, 14] (hands [K, 14], default open)"
    )
    s.add_argument("--gate-dir", type=Path, help="encode trials with the take-over legs read from GATE/stream_log.jsonl")
    s = sub.add_parser("analyze")
    s.add_argument("run", help="run directory with sim/ and gate/")
    s.add_argument("--init-pose", type=Path, required=True)
    s.add_argument("--end-poses", type=Path, required=True)
    s.add_argument("--out", type=Path)
    sub.add_parser("stream", help="sonic_policy_streamer args follow")
    a = p.parse_args()
    if a.cmd == "serve":
        serve(a)
    else:
        res = analyze(a)
        text = json.dumps(res, indent=1, default=float)
        if a.out:
            a.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
