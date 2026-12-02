"""Task 8 (plan 2026-11-27): WS1 acceptance, IK -> g1_sonic_joint -> Dex3 grasp -> lift and shake, held-out placements.

run    --out OUT [--placements 10 --accept_seed 0] --embodiment g1_sonic_joint --device cpu g1_sonic_handover   (Arena)
replay --log OUT/trial_000.npz --out DIR --embodiment g1_sonic --device cpu g1_sonic_handover          (Arena)
check  OUT                                                                                              (numpy only)

Source grasps (numpy, from --grid_root: the 6 lifted grid replays of Task 5): at the first right-hand `grasped` tick,
the right palm point and wrist rotation relative to the bottle in the pelvis-yaw frame, the 14 hand targets
the replay sent on that tick (closed), and the approach (unit palm path over the 1 s before the first touch). Held-out placements: --accept_seed'ed bottle spots (reference world, placed like the
grid replays) in x 0.30-0.36, y -0.10..-0.04, >= 1 cm from every grid spot; each uses the nearest lifted spot's grasp.

Trial (one env, every target through g1_sonic_joint, right arm by G1IK at the current pelvis pose, warm-started
from its own previous solution): settle on DEFAULT; place case + bottle; pre-grasp (palm 8 cm back from the grasp
along the source approach, hands open) 2 s ramp from DEFAULT + WAIT; --correct closed-loop
corrections there (ik_gate.py's, no contact yet); 1.5 s to the grasp pose with the accumulated correction, WAIT, --grasp_correct corrections at the grasp pose (open hand; a correction tuned 8 cm higher leaves the palm
~1.5 cm high there), palm vs grasp pose measured (tracking); close to the source hands over 0.5 s + wait; lift the palm 10 cm over
1 s; +-2 cm sideways (pelvis-yaw y) as two 1 s sine periods (peak 12.6 cm/s); 2 s hold; drain.
WAIT = LOOKAHEAD + 50 ticks before every measurement that feeds a correction (the arm has settled). A correction
is kept only if its target solves; every IK failure (corrections, hold) and any shake IK miss fails the trial as ik.
Reported, not gated: lift_cm_hold_min, the bottle's lowest height over the hold (the last HOLD window rows).
Ticks (rows) count from placement. Commands reach the robot as the centre frame LOOKAHEAD ticks after they are sent,
so the lift-command start is the first lift tick sent + LOOKAHEAD and the window ends (exclusive) LOOKAHEAD + 1 ticks
after the last hold tick sent. Gate per trial (check, recomputed from the log): lift_tick (grasp_metrics.lift_tick,
lowest point 10 +- 1 cm above the case top) within 75 ticks of the lift-command start, then until the window end the
right hand touching on every tick, palm_slip_m <= 1 cm, penetration <= 2 mm. Pass: >= 9/10. Failure class: ik,
tracking (palm > 3 cm from the grasp pose before closing), lift_shortfall, grasp.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_check import low_z, rot_to_xyzw  # noqa: E402
from grasp_metrics import lift_tick, palm_slip_m  # noqa: E402

LOOKAHEAD = 46
SETTLE, PRE_RAMP, CORR_RAMP = 250, 100, 50
WAIT = LOOKAHEAD + 50  # after a ramp, before a measurement: the last target is the centre frame 50 ticks ago
APPROACH, CLOSE, LIFT, SHAKE, HOLD = 75, 25, 50, 100, 100
BACK_M, LIFT_M, SHAKE_M = 0.08, 0.10, 0.02
APPROACH_TICKS = (
    50  # the source approach: palm motion over the 1 s before the first touch (mostly from above)
)
DEADLINE = 75  # 1.5 s
KNOCKED = ("x0.332_y-0.07", "x0.332_y-0.09")
GRID = [(x, y) for x in (0.312, 0.332, 0.352) for y in (-0.05, -0.07, -0.09) if (x, y) != (0.312, -0.09)]


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def yaw_wxyz(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def spot_name(x, y):
    return f"x{x:.3f}_y{y:.2f}"


def sources(grid_root, eval_root):
    """{spot: (palm_rel[3], R_rel[3,3], hands14, approach[3])} for the lifted spots (see the module docstring)."""
    out = {}
    for x, y in GRID:
        name = spot_name(x, y)
        if name in KNOCKED:
            continue
        d = np.load(Path(grid_root) / name / "trial_000_sim.npz", allow_pickle=True)
        sent = np.load(Path(eval_root) / "replay_grid" / name / "streamer.npz", allow_pickle=True)
        rows = np.searchsorted(d["t"], d["det_t"] - 1e-9)
        k = int(np.flatnonzero(d["det_grasped"][:, 1])[0])  # det row k = replayed tick k
        r = rows[k]
        rinv = rz(yaw_wxyz(d["pelvis"][r][3:])).T
        t0 = rows[int(np.flatnonzero(d["det_touching"][:, 1])[0])]
        back = rinv @ (
            d["palm"][t0 - APPROACH_TICKS][1] - d["palm"][t0][1]
        )  # palm path over 1 s before first touch
        out[name] = (
            rinv @ (d["palm"][r][1] - d["bottle_pos"][r]),
            rinv @ d["wrist_R"][r][1],
            np.asarray(sent["hands"][k], np.float64),
            back / np.linalg.norm(back),
        )  # fmt: skip  swap-mode replay: dataset order = HANDS
    return out


def correct_loop(measure, solve, move, corr, target, rot, q, n, gain, before, fails, phase):
    """n closed-loop corrections toward a palm target. measure() -> (palm, wrist R); solve(target, q, corr) -> q or
    None; move(q_old, q_new) drives the robot there and waits. A correction is kept only if its target solves: a
    failed solve is logged in `fails` and ends the loop with the running correction unchanged (no windup)."""
    from ik_gate import corr_step

    for _ in range(n):
        pal, wr = measure()
        before.append(round(100 * float(np.linalg.norm(target - pal)), 2))
        cp, cr = corr_step(corr["p"], corr["r"], target, rot, pal, wr, gain)
        q_new = solve(target, q, {"p": cp, "r": cr})
        if q_new is None:
            fails.append(f"{phase} {len(before)}")
            break
        corr["p"], corr["r"] = cp, cr
        move(q, q_new)
        q = q_new
    return q


def placements(n, seed):
    """n bottle spots (reference world) in the grid region, >= 1 cm from every grid spot; with the nearest lifted spot."""
    rng, out = np.random.default_rng(seed), []
    lifted = [g for g in GRID if spot_name(*g) not in KNOCKED]
    while len(out) < n:
        p = rng.uniform([0.30, -0.10], [0.36, -0.04])
        if min(np.hypot(*(p - g)) for g in GRID) >= 0.01:
            near = min(lifted, key=lambda g: np.hypot(*(p - g)))
            out.append((round(float(p[0]), 4), round(float(p[1]), 4), spot_name(*near)))
    return out


def run(args):
    import types

    import torch
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    with SimulationAppContext(args):
        from g1_ik import DEFAULT_Q29, G1IK, env_pose_to_pelvis
        from handover_trials import Sim
        from ik_gate import quat_xyzw_to_rot
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.handover  # noqa: F401

        parser = get_isaaclab_arena_environments_cli_parser(add_args(arena_parser()))
        args, hydra = parser.parse_known_args()
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        u = env.unwrapped
        sim = Sim(env, types.SimpleNamespace(dex3_right_order="dataset", ref_root=None, jpeg_quality=90))
        term = u.action_manager.get_term("sonic")
        ik = G1IK(
            Path(os.environ.get("GEAR_ROOT", "/gear"))
            / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf"
        )
        fk0 = ik.fk(DEFAULT_Q29)
        off = fk0["right"][:3, :3].T @ (
            fk0["right_palm"] - fk0["right"][:3, 3]
        )  # palm point in the wrist frame
        src = sources(args.grid_root, args.eval_root)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)

        def one_trial(trial, bx, by, spot):
            palm_rel, r_rel, hands_src, approach = src[spot]
            env.reset()
            sim.park()
            label_all, rec, info = (
                [],
                {},
                {"trial": trial, "bottle_xy": [bx, by], "source": spot, "ik_fail": []},
            )
            holds = None
            frames = [] if trial < args.video_trials else None

            last = {}

            def go(q43, phase):
                env.step(torch.as_tensor(np.asarray(q43, np.float32), device=u.device)[None])
                sim.t += 0.02
                last["q43"] = np.asarray(q43, np.float64)
                label_all.append(term.label78[0].copy())
                if holds is None:
                    return
                sim.record(rec, phase)
                sim.record_hold(rec, holds)
                rec.setdefault("label78", []).append(term.label78[0].copy())
                rec.setdefault("decoded_token", []).append(np.asarray(term.decoded_token[0]).copy())
                rec.setdefault("q43", []).append(np.asarray(q43, np.float64))
                rec.setdefault("wrist_quat_xyzw", []).append(
                    sim._t(sim.robot.data.body_link_quat_w)[sim.wrist_ids[1]]
                )
                if frames is not None and len(rec["t"]) % 2 == 0:
                    frames.append(sim.image(jpeg=True))

            def q43(q29, hands):
                return np.r_[q29, hands]

            open14 = np.zeros(14)
            for _ in range(SETTLE):
                go(q43(DEFAULT_Q29, open14), "settle")
            sim.place_case()
            sim.place_bottle([bx, by])
            info["case_pose"] = (sim._t(sim.case.data.root_link_pos_w) - sim.origin).tolist() + sim._t(
                sim.case.data.root_link_quat_w
            ).tolist()
            b0, _ = sim.bottle_state()
            info["bottle_pos_env"], info["placed_tick"] = b0.tolist(), len(label_all)
            holds = sim.hold_detectors()
            ryaw = rz(sim.root_pose2d()[2])
            grasp_p, grasp_r = b0 + ryaw @ palm_rel, ryaw @ r_rel
            pre_p = grasp_p + BACK_M * ryaw @ approach
            corr = {"p": np.zeros(3), "r": np.eye(3)}

            def solve(palm, rot, q_init, c=None):
                c = corr if c is None else c
                r_cmd = c["r"] @ rot
                wrist = palm + c["p"] - r_cmd @ off
                pel, pq = sim.pelvis()
                q, _ = ik.solve(
                    {"right": env_pose_to_pelvis(wrist, rot_to_xyzw(r_cmd[None])[0], pel, pq)}, q_init
                )
                return q

            def measure():
                wq = sim._t(sim.robot.data.body_link_quat_w)[sim.wrist_ids[1]]
                return sim.palms()[1], quat_xyzw_to_rot(wq)

            def ramp(a, b, n, hands_a, hands_b, phase):
                for k in range(1, n + 1):
                    go(q43(a + (b - a) * k / n, hands_a + (hands_b - hands_a) * k / n), phase)

            def finish(reason):
                term.finish()
                while term.pending().any():
                    go(last["q43"], "drain")
                go(last["q43"], "drain")
                info["outcome"] = reason
                save(out, trial, rec, info, label_all, frames)

            q_pre = solve(pre_p, grasp_r, DEFAULT_Q29)
            if q_pre is None:
                finish("ik_pregrasp")
                return
            ramp(DEFAULT_Q29, q_pre, PRE_RAMP, open14, open14, "pregrasp")
            for _ in range(WAIT):
                go(q43(q_pre, open14), "pregrasp")

            def correct(target, q, n, key, phase):
                """n closed-loop corrections toward the palm target (ik_gate.py's); returns the last solution."""

                def move(a, b):
                    ramp(a, b, CORR_RAMP, open14, open14, phase)
                    for _ in range(args.corr_hold):
                        go(q43(b, open14), phase)

                info[key] = []
                return correct_loop(measure, lambda t, q0, c: solve(t, grasp_r, q0, c), move, corr, target,
                                    grasp_r, q, n, args.corr_gain, info[key], info["ik_fail"], phase)  # fmt: skip

            q_pre = correct(pre_p, q_pre, args.correct, "corr_palm_cm_before", "correct")
            pal, _ = measure()
            info["pregrasp_palm_cm"] = round(100 * float(np.linalg.norm(pre_p - pal)), 2)
            q_grasp = solve(grasp_p, grasp_r, q_pre)
            if q_grasp is None:
                finish("ik_grasp")
                return
            ramp(q_pre, q_grasp, APPROACH, open14, open14, "approach")
            for _ in range(WAIT):
                go(q43(q_grasp, open14), "approach")
            q_grasp = correct(
                grasp_p, q_grasp, args.grasp_correct, "grasp_corr_palm_cm_before", "grasp_correct"
            )
            pal, wr = measure()
            info["grasp_palm_cm"] = round(100 * float(np.linalg.norm(grasp_p - pal)), 2)
            info["grasp_wrist_deg"] = round(
                float(np.degrees(np.arccos(np.clip((np.trace(wr.T @ grasp_r) - 1) / 2, -1, 1)))), 1
            )
            ramp(q_grasp, q_grasp, CLOSE, open14, hands_src, "close")
            for _ in range(LOOKAHEAD + 4):
                go(q43(q_grasp, hands_src), "close")
            lift_p = grasp_p + [0, 0, LIFT_M]
            q_lift = solve(lift_p, grasp_r, q_grasp)
            if q_lift is None:
                finish("ik_lift")
                return
            info["lift_cmd_sent"] = len(rec["t"])
            ramp(q_grasp, q_lift, LIFT, hands_src, hands_src, "lift")
            q, ik_miss = q_lift, 0
            for k in range(1, SHAKE + 1):
                q_k = solve(lift_p + ryaw @ [0, SHAKE_M * np.sin(2 * np.pi * k / 50), 0], grasp_r, q)
                ik_miss += q_k is None
                q = q if q_k is None else q_k
                go(q43(q, hands_src), "shake")
            q_end = solve(lift_p, grasp_r, q)
            if q_end is None:
                info["ik_fail"].append("hold")
            q = q if q_end is None else q_end
            for _ in range(HOLD):
                go(q43(q, hands_src), "hold")
            info["shake_ik_miss"] = ik_miss
            info["hold_end_sent"] = len(rec["t"]) - 1
            finish("done")

        for trial, (bx, by, spot) in enumerate(placements(args.placements, args.accept_seed)):
            one_trial(trial, bx, by, spot)
        os._exit(0)


def save(out, trial, rec, info, label_all, frames):
    import isaac_scene as isc

    lc = info.get("lift_cmd_sent")
    info.update(support_z=isc.TABLE_TOP_Z, bottle_h=isc.BOTTLE_H, bottle_r=isc.BOTTLE_R,
                lift_cmd_tick=-1 if lc is None else lc + LOOKAHEAD,
                window_end=-1 if lc is None else info["hold_end_sent"] + 1 + LOOKAHEAD)  # fmt: skip
    arr = {k: np.asarray(v) for k, v in rec.items()}
    z = low_z(arr["bottle_pos"], arr["bottle_quat"], isc.BOTTLE_H, isc.BOTTLE_R)
    lt = lift_tick(z, isc.TABLE_TOP_Z, info["lift_cmd_tick"], DEADLINE) if lc is not None else None
    info["lift_tick"] = -1 if lt is None else lt
    np.savez_compressed(out / f"trial_{trial:03d}.npz", **arr, label78_all=np.asarray(label_all),
                        info=json.dumps(info))  # fmt: skip
    if frames:  # JPEG per 2nd tick (25 fps); mp4 on the host: ffmpeg -framerate 25 (the container's cv2 writes no mp4)
        np.savez(
            out / f"trial_{trial:03d}_frames.npz",
            jpeg=np.array([np.frombuffer(f, np.uint8) for f in frames], dtype=object),
        )
    v = trial_verdict(out / f"trial_{trial:03d}.npz")
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(v) + "\n")
    print(f"[ws1] {json.dumps(v)}", flush=True)


def trial_verdict(npz):
    """The gate on one trial, from its log alone."""
    d = np.load(npz, allow_pickle=True)
    info = json.loads(str(d["info"]))
    v = {k: info.get(k) for k in ("trial", "bottle_xy", "source", "outcome", "pregrasp_palm_cm", "grasp_palm_cm",
                                  "grasp_wrist_deg", "shake_ik_miss", "corr_palm_cm_before", "grasp_corr_palm_cm_before",
                                  "ik_fail")}  # fmt: skip
    if info["outcome"] != "done":
        return {**v, "pass": False, "failure": "ik"}
    z = low_z(d["bottle_pos"], d["bottle_quat"], info["bottle_h"], info["bottle_r"])
    lt = lift_tick(z, info["support_z"], info["lift_cmd_tick"], DEADLINE)
    v["lift_tick"], v["recompute_ok"] = lt, (lt if lt is not None else -1) == info["lift_tick"]
    v["lift_cm_at_deadline"] = round(100 * float(z[info["lift_cmd_tick"] + DEADLINE] - info["support_z"]), 1)
    w1 = info["window_end"]
    if lt is not None:
        v["touching_all"] = bool(d["det_touching"][lt:w1, 1].all())
        v["slip_cm"] = round(
            100 * palm_slip_m(d["bottle_pos"], d["palm"][:, 1], d["wrist_quat_xyzw"], lt, w1 - 1), 2
        )
        v["penetration_mm"] = round(1000 * float(d["det_penetration_m"][lt:w1].max()), 2)
        v["window_ticks"] = w1 - lt
    v["lift_cm_hold_min"] = round(
        100 * float(z[w1 - HOLD : w1].min() - info["support_z"]), 1
    )  # reported, not gated
    ik_failed = bool(info.get("ik_fail")) or info.get("shake_ik_miss", 0) > 0
    ok = (
        not ik_failed
        and lt is not None
        and v["touching_all"]
        and v["slip_cm"] <= 1.0
        and v["penetration_mm"] <= 2.0
    )
    failure = None
    if not ok:
        failure = ("ik" if ik_failed else "tracking" if info["grasp_palm_cm"] > 3.0
                   else "lift_shortfall" if lt is None else "grasp")  # fmt: skip
    return {**v, "pass": bool(ok), "failure": failure}


def replay(args):
    """Step 2: the trial's label78 (every tick from reset) in token mode; case and bottle placed at the logged poses."""
    import types

    import torch
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    with SimulationAppContext(args):
        import isaac_scene as isc
        from handover_trials import Sim
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.handover  # noqa: F401
        from arena_sonic.g1_robot import HoldDetector

        parser = get_isaaclab_arena_environments_cli_parser(add_args(arena_parser()))
        args, hydra = parser.parse_known_args()
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        u = env.unwrapped

        sim = Sim(env, types.SimpleNamespace(dex3_right_order="dataset", ref_root=None, jpeg_quality=90))
        d = np.load(args.log, allow_pickle=True)
        info = json.loads(str(d["info"]))
        env.reset()
        sim.park()
        lab, placed = d["label78_all"], info["placed_tick"]
        z, grasped = [], []
        hold = None
        frames = [] if args.video_trials > 0 else None  # head JPEG per 2nd tick after placement, as in `run`
        for k, a in enumerate(lab):
            if k == placed:
                c = info["case_pose"]
                sim._pose(sim.case, c[:3], c[3:])
                sim._pose(sim.bottle, info["bottle_pos_env"])
                hold = HoldDetector(env, "right", "bottle")
                hold.reset()
            env.step(torch.as_tensor(a, device=u.device)[None])
            if hold is not None:
                _, g = hold.update()
                grasped.append(bool(g[0]))
                z.append(sim.bottle_low_z())
                if frames is not None and len(z) % 2 == 1:
                    frames.append(sim.image(jpeg=True))
        z_log = low_z(d["bottle_pos"], d["bottle_quat"], isc.BOTTLE_H, isc.BOTTLE_R)
        n = min(len(z), len(z_log))
        w1 = info["window_end"] if info["window_end"] > 0 else n
        res = {"log": str(args.log), "ticks": n, "grasped_any_joint": bool(d["det_grasped"][:, 1].any()),
               "grasped_any_token": bool(np.any(grasped)),
               "low_z_window_end_diff_cm": round(100 * float(abs(z[w1 - 1] - z_log[w1 - 1])), 2),
               "low_z_max_diff_cm": round(100 * float(np.abs(np.asarray(z[:n]) - z_log[:n]).max()), 2)}  # fmt: skip
        res["pass"] = (
            res["grasped_any_joint"] == res["grasped_any_token"] and res["low_z_window_end_diff_cm"] <= 1.0
        )
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "replay_check.json").write_text(json.dumps(res, indent=1))
        if frames:
            np.savez(
                Path(args.out) / "replay_frames.npz",
                jpeg=np.array([np.frombuffer(f, np.uint8) for f in frames], dtype=object),
            )
        print(f"[ws1_replay] {json.dumps(res)}", flush=True)
        os._exit(0)


def check(out):
    vs = [trial_verdict(p) for p in sorted(Path(out).glob("trial_[0-9][0-9][0-9].npz"))]
    n_pass = sum(v["pass"] for v in vs)
    res = {"trials": vs, "passed": n_pass, "total": len(vs), "pass": len(vs) == 10 and n_pass >= 9,
           "failures": {c: sum(v["failure"] == c for v in vs) for c in ("ik", "tracking", "lift_shortfall", "grasp")}}  # fmt: skip
    (Path(out) / "ws1_accept.json").write_text(json.dumps(res, indent=1))
    for v in vs:
        print(json.dumps(v))
    print(f"WS1 {'PASS' if res['pass'] else 'FAIL'} {n_pass}/{len(vs)} failures {res['failures']}")


def arena_parser():
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser

    return get_isaaclab_arena_cli_parser()


def add_args(p):
    p.add_argument("--out", required=True)
    p.add_argument("--placements", type=int, default=10)
    p.add_argument("--accept_seed", type=int, default=0)
    p.add_argument("--grid_root", default="/eval/handover_grid_det")
    p.add_argument("--eval_root", default="/g1_isaac_eval")
    p.add_argument("--correct", type=int, default=3)
    p.add_argument("--corr_gain", type=float, default=0.7)
    p.add_argument("--corr_hold", type=int, default=150)
    p.add_argument(
        "--grasp_correct", type=int, default=2, help="corrections at the grasp pose before closing"
    )
    p.add_argument(
        "--video_trials",
        type=int,
        default=0,
        help="head-camera mp4 for the first N trials (needs --enable_cameras)",
    )
    p.add_argument("--log", help="replay: a run's trial_NNN.npz")
    return p


if __name__ == "__main__":
    cmd = sys.argv.pop(1)
    if cmd == "check":
        check(sys.argv[1])
    else:
        {"run": run, "replay": replay}[cmd](add_args(arena_parser()).parse_known_args()[0])
