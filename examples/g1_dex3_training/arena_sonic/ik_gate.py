"""Task 6 Step 5 (plan 2026-11-27): G1IK targets tracked through SONIC (g1_sonic_joint) in sim.

run --out OUT g1_sonic_replay --embodiment g1_sonic_joint --spawn_yaw_deg 30 --num_envs N   (Arena container)
check OUT                                                                                   (numpy only)

Grid per hand in the robot's spawn frame: right x 0.30-0.50, y -0.30-0.0, z pelvis + 0.0-0.20 (left: y mirrored),
5 cm steps, palm down (fingers forward, palm normal = wrist -y left / +y right -> world -z). Targets are env-origin
xyzw poses, converted with env_pose_to_pelvis at the measured pelvis pose after a 1 s DEFAULT settle. Each target:
solve from DEFAULT -> 2 s linear ramp from DEFAULT -> 2 s hold, then the look-ahead drained. Measured at the end:
palm point and wrist rotation against fk(solution) placed at the solve-time pelvis pose (env frame; includes base
sway), also against the current pelvis pose (arm tracking alone). Gate per hand:
tracked (palm <= 3 cm, wrist <= 10 deg, env frame) >= 90 % of all targets (review 2026-12-02; was: of converged).
--correct N (closed loop, user decision 2026-12-01): after the hold, N times: measure palm and wrist against the
original env-frame target, add the error to a running correction (position; rotation about the palm point), re-solve
IK from the current solution at the current pelvis pose (the correction is kept only if that solves), 1 s ramp to it, --corr_hold ticks hold (default 100). The
error enters the correction scaled by --corr_gain (default 1.0; rotation scaled on its axis-angle). Then drained and
measured as above against the same original target.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from g1_ik import DEFAULT_Q29, G1IK, SIDES, env_pose_to_pelvis  # noqa: E402
from sonic_roundtrip_audit import BODY_NAMES  # noqa: E402  motor order

SETTLE, RAMP, HOLD, CORR_RAMP = 50, 100, 100, 50
PALM_DOWN = {"right": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), "left": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])}  # fmt: skip
ELBOW = {s: BODY_NAMES.index(f"{s}_elbow_joint") for s in SIDES}  # motor order


def grid():
    out = []
    for s, sign in (("right", -1), ("left", 1)):
        for x in np.arange(0.30, 0.501, 0.05):
            for y in sign * np.arange(0.0, 0.301, 0.05):
                for z in np.arange(0.0, 0.201, 0.05):
                    out.append((s, round(float(x), 3), round(float(y), 3) + 0.0, round(float(z), 3)))
    return out


def goal43(sols) -> np.ndarray:
    """One 43-D goal row per env: the IK solution, or the default pose (unsolved target or empty env slot)."""
    return np.stack([np.r_[s if s is not None else DEFAULT_Q29, np.zeros(14)] for s in sols])


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_to_xyzw(r):
    from freeze_check import rot_to_xyzw as many  # Shepperd: stable at any angle

    return many(np.asarray(r)[None])[0]


def rot_scale(r, g):
    """The rotation r scaled on its axis-angle by g (g = 1: r)."""
    ang = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-9:
        return np.eye(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * np.sin(ang))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = g * ang
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def corr_step(corr_p, corr_r, want_p, want_r, pal, wr, gain):
    """The next running correction (position, rotation about the palm point) from one palm/wrist measurement.
    Returns a candidate; the caller keeps it only if the corrected target solves (else the error would wind up)."""
    return corr_p + gain * (want_p - pal), rot_scale(want_r @ wr.T, gain) @ corr_r


def quat_xyzw_to_rot(q):
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def pelvis_tf(pos, quat_wxyz):
    t = np.eye(4)
    w, x, y, z = quat_wxyz
    t[:3, :3], t[:3, 3] = quat_xyzw_to_rot([x, y, z, w]), pos
    return t


def angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def run(args):
    import torch
    import warp as wp
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    with SimulationAppContext(args):
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.g1_sonic  # noqa: F401

        parser = get_isaaclab_arena_environments_cli_parser(add_args(get_isaaclab_arena_cli_parser()))
        args, hydra = parser.parse_known_args()
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        u = env.unwrapped
        n, dev = u.num_envs, u.device
        robot, term = u.scene["robot"], u.action_manager.get_term("sonic")
        bn, jn = list(robot.body_names), list(robot.joint_names)
        pel_i = bn.index("pelvis")
        palm_i = {s: [bn.index(f"{s}_hand_{f}_0_link") for f in ("index", "middle")] for s in SIDES}
        wrist_i = {s: bn.index(f"{s}_wrist_yaw_link") for s in SIDES}
        elbow_j = {s: jn.index(f"{s}_elbow_joint") for s in SIDES}
        gear = Path(os.environ.get("GEAR_ROOT", "/gear"))
        ik = G1IK(gear / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf")
        default43 = np.r_[DEFAULT_Q29, np.zeros(14)].astype(np.float32)

        def state():
            p = (
                wp.to_torch(robot.data.body_link_pos_w).cpu().double().numpy()
                - u.scene.env_origins.cpu().numpy()[:, None]
            )
            q = wp.to_torch(robot.data.body_link_quat_w).cpu().double().numpy()  # xyzw
            jq = wp.to_torch(robot.data.joint_pos).cpu().double().numpy()
            return p, q, jq

        trace = []  # per tick, with --trace: command (motor order), pelvis, palms, wrists, joints (Isaac order), env frame

        def step(q43):
            env.step(torch.as_tensor(np.asarray(q43, np.float32), device=dev))
            if args.trace:
                p, q, jq = state()
                trace.append([np.asarray(q43, np.float32)[:, :29], p[:, pel_i], q[:, pel_i],
                              *(p[:, palm_i[s]].mean(1) for s in SIDES), *(q[:, wrist_i[s]] for s in SIDES), jq])  # fmt: skip

        targets, rows = grid(), []
        if args.only:  # a subset of the grid, e.g. samples to render
            keep = {tuple(t) for t in json.loads(Path(args.only).read_text())}
            targets = [t for t in targets if t in keep]
        for start in range(0, len(targets), n):
            batch = targets[start : start + n]
            env.reset()
            for _ in range(SETTLE):
                step(np.tile(default43, (n, 1)))
            p, q, _ = state()
            root_yaw = np.radians(args.spawn_yaw_deg)
            sols, tgt_env, pel0, q0 = [None] * n, [None] * n, [None] * n, [None] * n
            for i, (side, x, y, z) in enumerate(batch):
                pw = q[i, pel_i][[3, 0, 1, 2]]
                pel0[i], q0[i] = pelvis_tf(p[i, pel_i], pw), pw
                pos = np.array([p[i, pel_i, 0], p[i, pel_i, 1], 0.0]) + rz(root_yaw) @ np.array([x, y, 0.0])
                pos[2] = p[i, pel_i, 2] + z
                r_env = rz(root_yaw) @ PALM_DOWN[side]
                tgt = env_pose_to_pelvis(pos, rot_to_xyzw(r_env), p[i, pel_i], pw)
                sol, info = ik.solve({side: tgt}, DEFAULT_Q29)
                sols[i] = sol
                rows.append({"side": side, "x": x, "y": y, "z": z, "converged": sol is not None,
                             "ik_pos_err": info["pos_err"], "ik_rot_err": info["rot_err"]})  # fmt: skip
                if sol is not None:
                    fk = ik.fk(sol)
                    t = np.eye(4)
                    t[:3, :3], t[:3, 3] = fk[side][:3, :3], fk[f"{side}_palm"]
                    tgt_env[i] = (t, sol)
            goal = goal43(sols)
            start43 = np.tile(default43, (n, 1))
            for k in range(1, RAMP + 1):
                step(start43 + (goal - start43) * k / RAMP)
            for _ in range(HOLD):
                step(goal)
            corr_p, corr_r = np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1))
            for it in range(1, args.correct + 1):
                p, q, _ = state()
                new = goal.copy()
                for i, (side, *_rest) in enumerate(batch):
                    if tgt_env[i] is None:
                        continue
                    t, sol0 = tgt_env[i]
                    want, w0 = pel0[i] @ t, pel0[i] @ ik.fk(sol0)[side]  # palm point / wrist, env frame
                    pal, wr = p[i, palm_i[side]].mean(0), quat_xyzw_to_rot(q[i, wrist_i[side]])
                    cp, cr = corr_step(
                        corr_p[i], corr_r[i], want[:3, 3], want[:3, :3], pal, wr, args.corr_gain
                    )
                    off = w0[:3, :3].T @ (want[:3, 3] - w0[:3, 3])  # palm point in the wrist frame
                    r_cmd = cr @ w0[:3, :3]
                    pos_cmd = want[:3, 3] + cp - r_cmd @ off
                    # at the current pelvis, the re-solve already takes out the pelvis motion that the
                    # env-frame error (and so the correction) also contains: --corr_at_pel0 solves at pel0
                    pel_p, pel_q = (
                        (pel0[i][:3, 3], q0[i])
                        if args.corr_at_pel0
                        else (p[i, pel_i], q[i, pel_i][[3, 0, 1, 2]])
                    )
                    tgt = env_pose_to_pelvis(pos_cmd, rot_to_xyzw(r_cmd), pel_p, pel_q)
                    sol, info = ik.solve({side: tgt}, goal[i, :29].astype(np.float64))
                    # residual even when it fails, and the inputs to re-solve it offline
                    rows[start + i][f"corr{it}_ik_pos_err_mm"] = 1000 * info["pos_err"]
                    rows[start + i][f"corr{it}_ik_rot_err_deg"] = float(np.degrees(info["rot_err"]))
                    if args.trace:
                        rows[start + i][f"corr{it}_ik_input"] = {
                            "target_pelvis": tgt.tolist(),
                            "q_init": goal[i, :29].tolist(),
                        }
                    rows[start + i][f"corr{it}_palm_cm_before"] = 100 * float(
                        np.linalg.norm(want[:3, 3] - pal)
                    )
                    rows[start + i][f"corr{it}_ik_ok"] = sol is not None
                    if sol is not None:
                        new[i, :29] = sol
                        corr_p[i], corr_r[i] = cp, cr
                for k in range(1, CORR_RAMP + 1):
                    step(goal + (new - goal) * k / CORR_RAMP)
                for _ in range(args.corr_hold):
                    step(new)
                goal = new
            term.finish()
            while term.pending().any():
                step(goal)
            step(goal)
            p, q, jq = state()
            for i, (side, *_rest) in enumerate(batch):
                r = rows[start + i]
                if tgt_env[i] is None:
                    continue
                t, sol = tgt_env[i]
                pal = p[i, palm_i[side]].mean(0)
                wr = quat_xyzw_to_rot(q[i, wrist_i[side]])
                for frame, pel in (
                    ("env", pel0[i]),
                    ("pelvis_now", pelvis_tf(p[i, pel_i], q[i, pel_i][[3, 0, 1, 2]])),
                ):
                    want = pel @ t
                    r[f"palm_cm_{frame}"] = 100 * float(np.linalg.norm(pal - want[:3, 3]))
                    r[f"wrist_deg_{frame}"] = angle(wr.T @ want[:3, :3])
                r["elbow_sim_minus_ik_rad"] = float(jq[i, elbow_j[side]] - sol[ELBOW[side]])
                # final sim state (env frame) and the target, for rendering
                r["sim"] = {"joint_pos": dict(zip(jn, jq[i].tolist(), strict=True)), "pelvis_pos": p[i, pel_i].tolist(),
                            "pelvis_quat_wxyz": q[i, pel_i][[3, 0, 1, 2]].tolist(), "palm": pal.tolist(),
                            "want": (pel0[i] @ t).tolist(), "want_wrist": (pel0[i] @ ik.fk(sol)[side]).tolist()}  # fmt: skip
                r["elbow_sim_minus_cmd_rad"] = float(jq[i, elbow_j[side]] - goal[i, ELBOW[side]])
            if args.trace:  # SIDES order for palm_*/wrist_*; quats xyzw
                keys = ["cmd", "pelvis_pos", "pelvis_quat", *(f"palm_{s}" for s in SIDES), *(f"wrist_{s}" for s in SIDES), "joint_pos"]  # fmt: skip
                Path(args.out).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(args.out) / f"trace_{start:04d}.npz", targets=np.array(batch, dtype=object),
                                    joint_names=np.array(jn), **{k: np.stack([t[j] for t in trace]) for j, k in enumerate(keys)})  # fmt: skip
                trace.clear()
            print(f"[ik_gate] {start + len(batch)}/{len(targets)}", flush=True)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ik_gate.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"[ik_gate] wrote {out / 'ik_gate.jsonl'}", flush=True)
        os._exit(0)


def check(out):
    rows = [json.loads(line) for line in (Path(out) / "ik_gate.jsonl").read_text().splitlines()]
    res, ok = {}, True
    # a --only subset or a repeated target is a diagnostic run, never a gate PASS
    complete = sorted((r["side"], r["x"], r["y"], r["z"]) for r in rows) == sorted(grid())
    for side in SIDES:
        rs = [r for r in rows if r["side"] == side]
        conv = [r for r in rs if r["converged"]]

        def pct(key, nd, conv=conv):
            return np.percentile([r[key] for r in conv], [50, 95]).round(nd).tolist() if conv else None

        tracked = [r for r in conv if r["palm_cm_env"] <= 3.0 and r["wrist_deg_env"] <= 10.0]
        miss = [(r["x"], r["y"], r["z"], round(r["palm_cm_env"], 1), round(r["wrist_deg_env"], 1)) for r in conv if r not in tracked]  # fmt: skip
        h = {"total": len(rs), "converged": len(conv), "tracked": len(tracked),
             "corrected_ik_failed": sum(not all(v for k, v in r.items() if k.endswith("_ik_ok")) for r in conv),
             "palm_cm_env_p50_p95": pct("palm_cm_env", 2), "wrist_deg_env_p50_p95": pct("wrist_deg_env", 1),
             "palm_cm_pelvis_now_p50_p95": pct("palm_cm_pelvis_now", 2),
             "elbow_sim_minus_ik_rad_mean_maxabs": [round(float(np.mean([r["elbow_sim_minus_ik_rad"] for r in conv])), 3),
                                                     round(float(np.max(np.abs([r["elbow_sim_minus_ik_rad"] for r in conv]))), 3)] if conv else None,
             "untracked (x,y,z,palm_cm,wrist_deg)": miss}  # fmt: skip
        h["pass"] = len(tracked) >= 0.9 * len(rs)  # over all targets: IK may not drop the hard ones
        res[side] = h
        ok &= h["pass"]
    res["complete_grid"] = complete
    res["pass"] = bool(ok and complete)
    (Path(out) / "ik_gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(
        "IK GATE PASS" if res["pass"] else "IK GATE FAIL" + ("" if complete else " (not the whole grid once)")
    )


def add_args(p):
    p.add_argument("--out", required=True)
    p.add_argument(
        "--correct", type=int, default=0, help="closed-loop corrections after the hold (0 = open loop)"
    )
    p.add_argument("--corr_gain", type=float, default=1.0)
    p.add_argument("--corr_at_pel0", action="store_true", help="solve corrections at the solve-time pelvis")
    p.add_argument(
        "--trace", action="store_true", help="save per-tick traces (trace_<batch>.npz) for diagnosis"
    )
    p.add_argument(
        "--only", help="JSON list of [side, x, y, z] grid targets to run (default: the whole grid)"
    )
    p.add_argument(
        "--corr_hold", type=int, default=HOLD, help="ticks held after each correction before measuring"
    )
    return p


if __name__ == "__main__":
    if sys.argv[1] == "run":
        sys.argv.pop(1)
        from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser

        run(add_args(get_isaaclab_arena_cli_parser()).parse_known_args()[0])
    else:
        check(sys.argv[2])
