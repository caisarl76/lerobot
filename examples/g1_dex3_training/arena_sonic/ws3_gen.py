"""WS3 (plan 2026-12-10) Task 3: the generator on the G1 in Isaac Lab-Arena (SONIC in the loop, assisted grasp).

run    --sources H5 --mode D0|D1|source [--source K] --trials N --seed S --out OUT
       --embodiment g1_sonic_joint --device cpu g1_sonic_handover                    (Arena, AutoData on PYTHONPATH)
replay --log OUT/trial_NNN.npz --out DIR --embodiment g1_sonic --device cpu g1_sonic_handover            (Arena)
check  OUT                                                                                               (numpy)

One trial: reset, park case and bottle, settle on DEFAULT_Q29 with open hands, place case + bottle between two ticks,
plan from the measured wrists and bottle (ws3_core), execute (ws3_exec) through ArenaRobot, finish and drain the
stream, save, WS2's record_verdict. Every tick is one env.step: label78 (token + the hands the term applied on that
tick) is the action label, and the weld decides on those applied hands. replay sends the stored label78 rows in token
mode from the first settle tick, with case and bottle restored on the same tick boundary.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

TICK = 0.02
STRICT_Z_CM = 0.2
X_BAND_M = 0.40
CAUSES = ("ok", "ik", "tracking", "grasp", "lift_shortfall", "release", "sim")
_VERDICT_CAUSE = {"ok": "ok", "no_attach": "grasp", "far_attach": "grasp", "tilted": "grasp",
                  "no_lift": "lift_shortfall", "no_release": "release", "reattach": "release"}  # fmt: skip


class ArenaRobot:
    """ws3_exec.Robot on handover_trials.Sim + the g1_sonic_joint term. Rows of `rec` start after place_done."""

    def __init__(self, sim, env, term, ik, rec: dict):
        self.sim, self.env, self.term, self.ik, self.rec = sim, env, term, ik, rec
        self.label78_all, self.placed_tick, self.holds, self.pel_ref = [], None, None, None
        self.last = (None, np.zeros(14))

    def place_done(self, holds) -> None:
        """Marks the placement. Every later solve uses this tick's pelvis as its frame: re-solving at the current
        pelvis fed the sway into commands that act 46 ticks later (the palm never settled in a hold)."""
        self.placed_tick, self.holds, self.pel_ref = len(self.label78_all), holds, self.sim.pelvis()

    def send(self, q29, hands14, phase: str, step: int) -> None:
        import torch

        sim, q43 = self.sim, np.r_[np.asarray(q29, np.float64), np.asarray(hands14, np.float64)]
        self.env.step(torch.as_tensor(q43, dtype=torch.float32, device=sim.dev)[None])
        sim.t += TICK  # exactly once per tick, before anything is recorded
        lab = np.array(self.term.label78[0], np.float64)
        applied = lab[64:]
        sim.last_hands = applied  # the weld (record_hold -> assist.decide) sees the hands the term applied
        if sim.assist is not None:
            sim.assist.apply()
        self.label78_all.append(lab)
        self.last = (np.asarray(q29, np.float64), np.asarray(hands14, np.float64))
        if self.placed_tick is None:
            return
        r = self.rec
        sim.record(r, phase)  # t, phase
        sim.record_hold(r, self.holds)  # det_t, det_attached (decide on `applied`)
        r.setdefault("label78", []).append(lab)
        r.setdefault("ctl_token", []).append(lab[:64])
        r.setdefault("ctl_hands", []).append(applied)
        r.setdefault("q43", []).append(q43)
        r.setdefault("decoded_token", []).append(np.array(self.term.decoded_token[0], np.float64))
        r.setdefault("step", []).append(int(step))

    # ---- ws3_exec.Robot
    def _body(self, i):
        from ik_gate import quat_xyzw_to_rot

        s = self.sim
        m = np.eye(4)
        m[:3, :3] = quat_xyzw_to_rot(s._t(s.robot.data.body_link_quat_w)[i])
        m[:3, 3] = s._t(s.robot.data.body_link_pos_w)[i] - s.origin
        return m

    def wrist(self, side: str) -> np.ndarray:
        return self._body(self.sim.wrist_ids[("left", "right").index(side)])

    def palm(self, side: str) -> np.ndarray:
        return self.sim.palms()[("left", "right").index(side)]

    def solve(self, wrists: dict, q_init):
        from freeze_check import rot_to_xyzw
        from g1_ik import env_pose_to_pelvis

        pel, pq = self.pel_ref if self.pel_ref is not None else self.sim.pelvis()
        t = {
            s: env_pose_to_pelvis(m[:3, 3], rot_to_xyzw(m[None, :3, :3])[0], pel, pq)
            for s, m in wrists.items()
        }
        q, _ = self.ik.solve(t, q_init, stream=True)
        return q

    def lift_m(self) -> float:
        import isaac_scene as isc

        return self.sim.bottle_low_z() - isc.TABLE_TOP_Z

    def attached(self) -> bool:
        return bool(self.sim.assist.attached(1))

    def fallen(self) -> bool:
        return bool(self.sim.pelvis()[0][2] < 0.5)

    def finish(self, q29, hands14) -> None:
        self.term.finish()
        while self.term.pending().any():
            self.send(q29, hands14, "drain", -1)
        self.send(q29, hands14, "drain", -1)


def received_row(action) -> np.ndarray:
    """Row 0 of the action manager's (torch) buffer, copied: the buffer is reused every step, and .cpu() on a CPU
    device is the same tensor, so a view would hold the last action in every row."""
    return action[0].detach().cpu().numpy().astype(np.float32, copy=True)


def start_pose(stances: bool) -> np.ndarray:
    """Arm pose to settle on and start the IK from: WS4 (--stances) tucks the arms so a close case does not appear on
    the hands; WS3 keeps DEFAULT_Q29."""
    from g1_ik import DEFAULT_Q29, TUCK_Q29

    return (TUCK_Q29 if stances else DEFAULT_Q29).copy()


def pick_source(stance_row, srcs, fns, bottle, rng) -> int:
    """WS4 (--stances): the source the stance checker verified, no reselection. Otherwise WS3's AutoData selection."""
    if stance_row is not None:
        return next(i for i, s in enumerate(srcs) if s.name == stance_row["source"])
    return fns.select(srcs, bottle, rng)


def _stance_rows(path, ws3_path) -> tuple[dict, dict]:
    rows = {r["trial"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    ws3 = (
        {r["trial"]: r for r in map(json.loads, Path(ws3_path).read_text().splitlines())} if ws3_path else {}
    )
    return rows, ws3


def cause_of(outcome: str, verdict: str | None) -> str:
    return _VERDICT_CAUSE[verdict] if outcome == "done" else outcome


def case_clear_min_cm(palms, case_pose, case_xy, top_z: float) -> float | None:
    """Lowest palm height above the case top [cm] while the palm is over the case footprint (diagnostic only)."""
    x, y, _, qx, qy, qz, qw = (float(v) for v in case_pose)  # position + quaternion xyzw
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    p = np.asarray(palms, np.float64)
    c, s = np.cos(-yaw), np.sin(-yaw)
    dx, dy = p[:, 0] - x, p[:, 1] - y
    u, v = c * dx - s * dy, s * dx + c * dy
    over = (np.abs(u) <= case_xy[0] / 2) & (np.abs(v) <= case_xy[1] / 2)
    return round(100 * float((p[over, 2] - top_z).min()), 2) if over.any() else None


def summarize(rows: list[dict]) -> dict:
    """Per mode. A rerun appends to trials.jsonl and overwrites the trial's npz, so the last row per (mode, trial)
    counts. ok_no_line: assisted successes without the 6 cm attach line (secondary metric; None for older rows)."""
    rows = list({(r["mode"], r.get("trial", i)): r for i, r in enumerate(rows)}.values())
    out = {}
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        ok = [r["cause"] == "ok" for r in rs]
        causes, verdicts = {}, {}
        for r in rs:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
            verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        near = [r["xy_ref"][0] <= X_BAND_M for r in rs]
        clear = [r["case_clear_min_cm"] for r in rs if r.get("case_clear_min_cm") is not None]
        nl = None
        if all("verdict_no_line" in r for r in rs):
            nl = sum(cause_of(r["outcome"], r["verdict_no_line"]) == "ok" for r in rs)
        out[mode] = {"n": len(rs), "ok": sum(ok), "rate": round(sum(ok) / len(rs), 4), "ok_no_line": nl,
                     "rate_no_line": None if nl is None else round(nl / len(rs), 4), "causes": causes, "verdicts": verdicts,
                     "by_x": {"x<=0.40": [sum(o for o, n in zip(ok, near, strict=True) if n), sum(near)],
                              "x>0.40": [sum(o for o, n in zip(ok, near, strict=True) if not n), len(rs) - sum(near)]},
                     "case_clear_min_cm": [float(np.percentile(clear, 5)), float(np.percentile(clear, 50))]
                     if clear else None}  # fmt: skip
    return out


def replay_report(log: dict, rep: dict) -> dict:
    """labels_identical: the replay sent every stored label78 row, in order. weld_identical: det_attached equal on
    every row. low_z_max_diff_cm over the common rows; <= STRICT_Z_CM is the strict target (reported, not pass)."""
    a, b = np.asarray(log["label78_all"]), np.asarray(rep["labels_sent"])
    labels = a.shape == b.shape and bool(np.array_equal(a, b))
    diff = {"labels_first_diff": None, "labels_max_abs_diff": None}
    if a.shape == b.shape and not labels:
        bad = np.argwhere(a != b)
        diff = {
            "labels_first_diff": [int(v) for v in bad[0]],
            "labels_max_abs_diff": float(np.abs(a - b).max()),
        }
    wa, wb = np.asarray(log["det_attached"]), np.asarray(rep["det_attached"])
    weld = wa.shape == wb.shape and bool(np.array_equal(wa, wb))
    n = min(len(log["low_z"]), len(rep["low_z"]))
    dz = (
        round(100 * float(np.abs(np.asarray(log["low_z"])[:n] - np.asarray(rep["low_z"])[:n]).max()), 4)
        if n
        else None
    )
    return {"labels_identical": labels, "weld_identical": weld, "low_z_max_diff_cm": dz,
            "strict_z": dz is not None and dz <= STRICT_Z_CM, "pass": labels and weld, **diff}  # fmt: skip


def check(out) -> dict:
    out = Path(out)
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines() if line.strip()]
    s = summarize(rows)
    (out / "ws3_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    return s


# ---- Arena
def _arena_parser():
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser

    p = get_isaaclab_arena_cli_parser()
    p.add_argument("--out", required=True)
    p.add_argument("--sources", help="run: WS2 source-demo file")
    p.add_argument("--mode", choices=("D0", "D1", "source"), default="D0")
    p.add_argument("--source", type=int, default=0, help="run --mode source: the demo index")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument(
        "--stances", help="run (WS4): stances.jsonl from ws4_stance.py; no stance -> a no_stance row"
    )
    p.add_argument("--ws3", help="run --stances: WS3 trials.jsonl, to log each trial's WS3 source")
    p.add_argument(
        "--first",
        type=int,
        default=0,
        help="run: index of the first trial (one trial per process: --trials 1)",
    )
    p.add_argument("--log", help="replay: a run's trial_NNN.npz")
    return p


def _make(argv):
    import types

    from handover_trials import Sim
    from isaaclab_arena_environments.cli import (
        get_arena_builder_from_cli,
        get_isaaclab_arena_environments_cli_parser,
    )

    import arena_sonic.handover  # noqa: F401

    args, hydra = get_isaaclab_arena_environments_cli_parser(_arena_parser()).parse_known_args(argv)
    env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
    # "swap": dataset-order hands are the identity in term_hands (as WS2); send() maps nothing itself
    sim = Sim(env, types.SimpleNamespace(dex3_right_order="swap", ref_root=None, jpeg_quality=90,
                                         grasp_mode="assisted"))  # fmt: skip
    return args, env, sim


def _pose7(sim, obj) -> list[float]:
    """Root position (env frame) + quaternion xyzw as the sim stores it (Sim._pose's input)."""
    return (sim._t(obj.data.root_link_pos_w) - sim.origin).tolist() + sim._t(
        obj.data.root_link_quat_w
    ).tolist()


def _mat(p7) -> np.ndarray:
    from ik_gate import quat_xyzw_to_rot

    m = np.eye(4)
    m[:3, :3], m[:3, 3] = quat_xyzw_to_rot(p7[3:]), p7[:3]
    return m


def run(argv) -> None:
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    with SimulationAppContext(_arena_parser().parse_known_args(argv)[0]):
        import isaac_scene as isc
        from g1_ik import DEFAULT_Q29, G1IK
        from ws1_accept import SETTLE
        from ws2_sources import record_verdict
        from ws3_core import autodata_fns, build_plan, load_sources, planar, sample_placement
        from ws3_exec import execute

        args, env, sim = _make(argv)
        term = env.unwrapped.action_manager.get_term("sonic")
        ik = G1IK(
            Path(os.environ.get("GEAR_ROOT", "/gear"))
            / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf"
        )
        fk0 = ik.fk(DEFAULT_Q29)  # palm offset in the wrist frame (independent of the arm pose)
        q_start = start_pose(bool(args.stances))
        palm_off = fk0["right"][:3, :3].T @ (fk0["right_palm"] - fk0["right"][:3, 3])
        srcs, fns = load_sources(Path(args.sources)), autodata_fns()
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        st_rows, ws3_rows = _stance_rows(args.stances, args.ws3) if args.stances else ({}, {})
        for trial in range(args.first, args.first + args.trials):
            rng = np.random.default_rng(
                [args.seed, trial]
            )  # same placement whether the trial runs alone or in a batch
            if args.mode == "source":
                x, y, yaw = (*srcs[args.source].xy_ref, 0.0)
            else:
                x, y, yaw = sample_placement(rng, srcs, args.mode)
            srow, extra = None, {}
            if args.stances:
                srow = st_rows[trial]
                if srow["xy_ref"] != [round(x, 4), round(y, 4)] or srow["yaw_deg"] != round(
                    float(np.degrees(yaw)), 3
                ):
                    raise ValueError(f"trial {trial}: stances row placement differs from the sampled one")
                extra = {"stance": srow["stance"], "stance_reason": srow["reason"],
                         "ws3_source": ws3_rows.get(trial, {}).get("source")}  # fmt: skip
                if srow["stance"] is None:
                    row = {"trial": trial, "mode": args.mode, "xy_ref": srow["xy_ref"], "yaw_deg": srow["yaw_deg"],
                           "source": None, "outcome": "no_stance", "verdict": "no_attach",
                           "verdict_no_line": "no_attach", "cause": "no_stance", **extra}  # fmt: skip
                    with open(out / "trials.jsonl", "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"[ws3] {json.dumps(row)}", flush=True)
                    continue
                sim.stance = tuple(srow["stance"])
            env.reset()
            sim.park()
            rec = {}
            robot = ArenaRobot(sim, env, term, ik, rec)
            for _ in range(SETTLE):
                robot.send(q_start, np.zeros(14), "settle", -1)
            sim.place_case()
            sim.place_bottle([x, y], yaw)
            case7, bottle7 = _pose7(sim, sim.case), _pose7(sim, sim.bottle)
            robot.place_done(sim.hold_detectors())
            bottle = _mat(bottle7)
            k = args.source if args.mode == "source" else pick_source(srow, srcs, fns, bottle, rng)
            root7 = _pose7(sim, sim.robot)
            if (
                args.stances
            ):  # WS4: approach over the near edge from tucked arms (as the stance checker planned)
                from ws3_core import build_plan_tucked
                from ws4_stance import VIA_Z

                plan = build_plan_tucked(srcs[k], bottle, robot.wrist("right"), robot.wrist("left"), fns,
                                         root=planar(root7), via_z=VIA_Z)  # fmt: skip
            else:
                plan = build_plan(
                    srcs[k], bottle, robot.wrist("right"), robot.wrist("left"), fns, root=planar(root7)
                )
            res = execute(plan, robot, palm_off, q0=q_start)
            info = {"trial": trial, "mode": args.mode, "xy_ref": [x, y], "yaw_deg": round(float(np.degrees(yaw)), 3),
                    "source": srcs[k].name, "case_pose": case7, "bottle_pose": bottle7, "root_pose": root7,
                    "placed_tick": robot.placed_tick, "plan_len": len(plan.right), **res, **extra}  # fmt: skip
            npz = out / f"trial_{trial:03d}.npz"
            np.savez_compressed(npz, **{kk: np.asarray(v) for kk, v in rec.items()},
                                label78_all=np.asarray(robot.label78_all), info=json.dumps(info))  # fmt: skip
            v = record_verdict(npz, isc.TABLE_TOP_Z, isc.BOTTLE_R, isc.BOTTLE_H)
            v_no_line = record_verdict(
                npz, isc.TABLE_TOP_Z, isc.BOTTLE_R, isc.BOTTLE_H, far_attach_m=float("inf")
            )
            row = {"trial": trial, "mode": args.mode, "xy_ref": [round(x, 4), round(y, 4)],
                   "yaw_deg": info["yaw_deg"], "source": srcs[k].name, "outcome": res["outcome"],
                   "verdict": v["verdict"], "verdict_no_line": v_no_line["verdict"], "cause": cause_of(res["outcome"], v["verdict"]), "stop": res["stop"],
                   "corr_cm": res["corr_cm"], "ik_miss": res["ik_miss"], "hold_ticks": res["hold_ticks"],
                   "case_clear_min_cm": case_clear_min_cm(np.asarray(rec["palm"])[:, 1], case7, isc.CASE[:2],
                                                          isc.TABLE_TOP_Z), "verdict_detail": v, **extra}  # fmt: skip
            with open(out / "trials.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[ws3] {json.dumps(row)}", flush=True)
        sys.stdout.flush()
        os._exit(0)


def replay(argv) -> None:
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    with SimulationAppContext(_arena_parser().parse_known_args(argv)[0]):
        import torch

        args, env, sim = _make(argv)
        d = np.load(args.log, allow_pickle=True)
        info = json.loads(str(d["info"]))
        labels, placed = np.asarray(d["label78_all"], np.float32), int(info["placed_tick"])
        env.reset()
        sim.park()  # case and bottle parked through the settle, as in the generation
        rec, sent, holds = {}, [], None
        for i, lab in enumerate(labels):
            if i == placed:  # the generation's tick boundary: case and bottle at their logged full poses
                sim._pose(sim.case, info["case_pose"][:3], info["case_pose"][3:])
                sim._pose(sim.bottle, info["bottle_pose"][:3], info["bottle_pose"][3:])
                holds = sim.hold_detectors()
            env.step(torch.as_tensor(lab, device=sim.dev)[None])
            sim.t += TICK
            sim.last_hands = lab[64:].astype(np.float64)
            if sim.assist is not None:
                sim.assist.apply()
            sent.append(received_row(env.unwrapped.action_manager.action))  # what the term received this tick
            if i >= placed:
                sim.record(rec, "replay")
                sim.record_hold(rec, holds)
        rep = replay_report(
            {"label78_all": labels, "det_attached": d["det_attached"], "low_z": d["det_bottle_low_z"]},
            {"labels_sent": np.asarray(sent), "det_attached": np.asarray(rec["det_attached"]),
             "low_z": np.asarray(rec["det_bottle_low_z"])},
        )  # fmt: skip
        rep.update(log=str(args.log), n_rows=len(labels), placed_tick=placed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tag = Path(args.log).stem.split("_")[-1]
        (out / f"replay_{tag}.json").write_text(json.dumps(rep, indent=1))
        np.savez_compressed(
            out / f"replay_{tag}.npz",
            labels_sent=np.asarray(sent),
            **{k: np.asarray(v) for k, v in rec.items()},
        )
        print(f"[ws3] replay {json.dumps(rep)}", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "check":
        check(argv[0])
    else:
        {"run": run, "replay": replay}[cmd](argv)
