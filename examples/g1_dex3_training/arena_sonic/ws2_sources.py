"""WS2 (plan 2026-12-04): AutoData source demos from the real teleop episodes, assisted grasp (#66 for physical).

calibrate GRID_ROOT                                                          (numpy) palm->bottle offset at close_tick
locate --mode replay --refs REFS --out OUT [--episodes 0-42] --device cpu g1_sonic_handover --embodiment g1_sonic
record --mode replay --refs REFS --locate LOC --out OUT [--episodes ...] --grasp_mode assisted --device cpu
       g1_sonic_handover --embodiment g1_sonic                                                               (Arena)
summary OUT                                                                  (numpy) reject / verdict counts
replay --mode replay --h5 H5 --out OUT --grasp_mode assisted --device cpu g1_sonic_handover --embodiment g1_sonic
load H5 TASK_YAML EMBODIMENT_YAML                       (container with AUTODATA_SRC) AutoData's DataGenInfoPool

REFS/ep_NNN/streamer.npz come from teleop_ref.py (a 250-tick planner-token prefix, then the episode's sent sonic78).
Rows: det_* and ctl_* have one row per replayed reference tick (episode tick = row - PREFIX); record rows (t, palm,
...) also hold the 250 settle ticks before placement (rows = searchsorted(t, det_t)).

locate: the bottle parked behind the robot (it falls to the floor, out of reach). close_tick on the sent hands gives
the grasping side and the tick at 50 % of its closure rise; the bottle is estimated from the palm point there and
OFFSET_RIGHT (mirrored in y for the left hand). Rejects: walks (pelvis > 10 cm from its placement xy during the
episode), no_grasp (closure rise < 0.3 rad), off_case (the estimated centre less than 1 cm inside the case top's edge: a cylinder stands while its centre is over
the support; the grid spot x 0.312 overhangs the near edge by ~1 cm and lifts).
Also a hand-order report (inconclusive for the right hand, whose index and middle teleop moves together; the order
is set by handover_trials.term_hands): per hand, the mean correlation of the sim's measured index/middle joints with the dataset's
measured ones (observation.state) as stored (`dataset`) and with index/middle swapped (`swap`).
record: --grasp_mode assisted, the bottle at the estimate, then the 8 neighbours at +-1.5 cm (nearest first) until one
is `ok`: attached and the bottle's lowest point >= 5 cm above the case top before the release, palm point to bottle
centre <= 6 cm at the attach (else far_attach), bottle tilt <= 15 deg at the attach (else tilted). Try i is
trial_00i_sim.npz; record.json names the kept one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assisted_grasp import closure, release_row  # noqa: E402

PREFIX = 250  # teleop_ref settle_ticks
MIN_RISE, PARK_REF_XY = 0.3, (-1.0, 0.0)
WALK_M, LIFT_OK_M, FAR_ATTACH_M, TILT_DEG = 0.10, 0.05, 0.06, 15.0
STEP_M, REPLAY_TOL_M, EDGE_MARGIN_M = 0.015, 0.01, 0.01
# palm point at close_tick minus the bottle centre at placement (pelvis-yaw frame), median over the 6 lifted
# spots of the assisted grid replays (eval/ws2_assisted_grid, `calibrate`, 2026-12-04). Those replays play the same commands with the bottle
# moved, so the per-spot offsets (spread about 4 cm in x and in y) span the window where that motion lifts the
# bottle; the median puts the estimate in its middle.
OFFSET_RIGHT = np.array([0.0056, -0.0445, 0.02])


def close_tick(hands_sent: np.ndarray) -> tuple[str, int] | None:
    """(side, first row at 50 % of the closure rise) of the hand whose index/middle command rises most."""
    rises = []
    for side in (0, 1):
        c = closure(hands_sent, side)
        rises.append((c.max() - c[0], side, c))
    rise, side, c = max(rises, key=lambda r: r[0])
    if rise < MIN_RISE:
        return None
    return ("left", "right")[side], int(np.argmax(c >= c[0] + 0.5 * rise))


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def bottle_estimate(palm_xyz, pelvis_yaw: float, side: str, offset_right) -> np.ndarray:
    off = np.asarray(offset_right, np.float64)[:2] * ([1, -1] if side == "left" else [1, 1])
    return np.asarray(palm_xyz, np.float64)[:2] - _rz(pelvis_yaw) @ off


def ref_to_arena(xy, ref_root, root) -> np.ndarray:
    """handover_trials.Sim.from_ref with the robot's (x, y, yaw) at placement given."""
    rel = _rz(-ref_root[2]) @ (np.asarray(xy, np.float64) - ref_root[:2])
    return np.asarray(root[:2], np.float64) + _rz(root[2]) @ rel


def arena_to_ref(xy, ref_root, root) -> np.ndarray:
    rel = _rz(-root[2]) @ (np.asarray(xy, np.float64) - root[:2])
    return np.asarray(ref_root[:2], np.float64) + _rz(ref_root[2]) @ rel


def _yaw(q_wxyz):
    w, x, y, z = np.asarray(q_wxyz, np.float64).T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _load(npz):
    d = np.load(npz, allow_pickle=True)
    return d, np.searchsorted(d["t"], d["det_t"] - 1e-9)


def palm_offset(npz) -> np.ndarray:
    """Palm point at close_tick minus the bottle centre at placement (pelvis-yaw frame at close_tick)."""
    d, rows = _load(npz)
    side, k = close_tick(d["ctl_hands"])
    r, s = rows[k], ("left", "right").index(side)
    yaw = _yaw(d["pelvis"][r][3:])
    v = d["palm"][r][s] - d["bottle_pos"][rows[0]]  # where it was placed: by close_tick the fingers push it
    return np.r_[_rz(-yaw) @ v[:2], v[2]]


def calibrate(grid_root) -> None:
    lifted = (
        "x0.312_y-0.05",
        "x0.312_y-0.07",
        "x0.332_y-0.05",
        "x0.352_y-0.05",
        "x0.352_y-0.07",
        "x0.352_y-0.09",
    )
    offs = {s: palm_offset(Path(grid_root) / s / "trial_000_sim.npz") for s in lifted}
    med = np.median(np.stack(list(offs.values())), 0)
    print("OFFSET_RIGHT =", np.round(med, 4).tolist())
    for s, o in offs.items():
        print(
            s,
            "offset",
            np.round(o, 4),
            "estimate error (cm)",
            round(100 * float(np.linalg.norm((o - med)[:2])), 2),
        )


def _hand_corr(sim_hand_q, obs_state):
    """{side: {dataset, swap}}: mean corr of index/middle joints, sim (HANDS order) vs dataset state."""
    out = {}
    for s, (h0, s0) in {"left": (0, 14), "right": (7, 21)}.items():
        sim = sim_hand_q[:, h0 + 3 : h0 + 7]  # HANDS: thumb 0-2, then index/middle (4 joints)
        ds = obs_state[:, s0 + 3 : s0 + 7]
        sw = ds[:, [2, 3, 0, 1]]

        def corr(a, b):
            ok = [i for i in range(4) if a[:, i].std() > 1e-6 and b[:, i].std() > 1e-6]
            return round(float(np.mean([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in ok])), 3) if ok else None

        out[s] = {"dataset": corr(sim, ds), "swap": corr(sim, sw)}
    return out


def locate_summary(npz, ref_npz, case_xy_ref, case_size) -> dict:
    d, rows = _load(npz)
    ref = np.load(ref_npz, allow_pickle=True)
    res = json.loads((Path(npz).parent / "results.jsonl").read_text().splitlines()[-1])
    ep_rows = rows[PREFIX:]
    pel = d["pelvis"][ep_rows]
    walk = float(np.linalg.norm(pel[:, :2] - d["pelvis"][rows[0]][:2], axis=1).max())
    out = {"pelvis_path_m": round(walk, 4), "episode_ticks": len(ep_rows), "reject": None,
           "hand_order_corr": _hand_corr(d["hand_q"][ep_rows], ref["obs_state"][: len(ep_rows)])}  # fmt: skip
    ct = close_tick(d["ctl_hands"][PREFIX:])
    if ct is None:
        out["reject"] = "no_grasp"
    else:
        side, k = ct
        r = ep_rows[k]
        est = bottle_estimate(
            d["palm"][r][("left", "right").index(side)], _yaw(d["pelvis"][r][3:]), side, OFFSET_RIGHT
        )
        root = res["root_at_placement"]
        est_ref = arena_to_ref(est, _ref_root(npz), (root[0], root[1], np.radians(root[2])))
        out.update(side=side, close_tick=k, estimate_xy_arena=np.round(est, 4).tolist(),
                   estimate_xy_ref=np.round(est_ref, 4).tolist())  # fmt: skip
        half = np.asarray(case_size[:2]) / 2 - EDGE_MARGIN_M
        if (np.abs(est_ref - np.asarray(case_xy_ref)) > half).any():
            out["reject"] = "off_case"
    if walk > WALK_M:
        out["reject"] = "walks"
    return out


def _ref_root(npz):
    a = json.loads((Path(npz).parent / "args.json").read_text())
    if a.get("ref_root"):
        x, y, yaw = (float(v) for v in a["ref_root"].split(","))
        return (x, y, np.radians(yaw))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from handover_trials import REF_ROOT

    return REF_ROOT


def record_verdict(
    npz, support_z: float, bottle_r: float, bottle_h: float, far_attach_m: float = FAR_ATTACH_M
) -> dict:
    d, rows = _load(npz)
    att = d["det_attached"]
    if not att.any():
        return {"verdict": "no_attach"}
    side = int(np.argmax(att.sum(0)))
    a = int(np.argmax(att[:, side]))
    rel = release_row(d["ctl_hands"], side, a)
    end = rel if rel is not None else len(att)
    lift = d["det_bottle_low_z"][a:end] - support_z
    r = rows[a]
    dist = float(np.linalg.norm(d["palm"][r][side] - d["bottle_pos"][r]))
    w, x, y, z = d["bottle_quat"][r]
    tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))
    lifted = np.flatnonzero(lift >= LIFT_OK_M)
    out = {"side": ("left", "right")[side], "attach_row": a, "release_row": rel,
           "lift_row": int(a + lifted[0]) if len(lifted) else None, "max_lift_m": round(float(lift.max()), 4),
           "palm_bottle_m_at_attach": round(dist, 4), "tilt_deg_at_attach": round(tilt, 2)}  # fmt: skip
    if dist > far_attach_m:
        out["verdict"] = "far_attach"
    elif tilt > TILT_DEG:
        out["verdict"] = "tilted"
    elif not len(lifted):
        out["verdict"] = "no_lift"
    elif rel is None:  # held to the end: no handover
        out["verdict"] = "no_release"
    elif att[rel:].any():  # welded again after the release: a demo cut there ends welded
        out["verdict"] = "reattach"
    else:
        out["verdict"] = "ok"
    return out


def neighbours(xy) -> list[list[float]]:
    xy = np.asarray(xy, np.float64)
    cands = [xy + STEP_M * np.array([i, j]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    cands.sort(key=lambda c: (np.linalg.norm(c - xy), c[0], c[1]))
    return [np.round(c, 4).tolist() for c in cands]


def _episodes(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def arena(mode: str) -> None:
    import os

    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    parser = get_isaaclab_arena_cli_parser()
    import handover_trials as ht

    ht.add_args(parser)
    parser.add_argument("--refs", help="locate/record: teleop_ref.py output root")
    parser.add_argument("--h5", help="replay: the source-demo file")
    parser.add_argument("--demos", help="replay: comma-separated demo names (default: all)")
    parser.add_argument("--episodes", default="0-42")
    parser.add_argument("--locate", help="record: the locate OUT dir")
    argv = sys.argv[2:]  # sys.argv[1] is the mode word (replay mode also passes --mode replay)
    args, _ = parser.parse_known_args(argv)
    with SimulationAppContext(args):
        import isaac_scene as isc
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.handover  # noqa: F401

        parser = get_isaaclab_arena_environments_cli_parser(parser)
        args, hydra = parser.parse_known_args(argv)
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        args.dex3_right_order = "swap"  # dataset-order hands: the identity in handover_trials.term_hands
        sim = ht.Sim(env, args)
        out_root = Path(args.out)
        case_xy_ref = [sim.ref_root[0] + 0.08 + ht.GAP_M + isc.CASE[0] / 2, sim.ref_root[1]]
        if mode == "replay":
            replay_gate(sim, args, ht, isc)
            sys.stdout.flush()
            os._exit(0)
        for ep in _episodes(args.episodes):
            args.ref_run = str(Path(args.refs) / f"ep_{ep:03d}")
            ctl = ht.ReplayController(args)
            ep_out = out_root / f"ep_{ep:03d}"
            if mode == "locate":
                args.out, args.bottle = str(ep_out), ",".join(map(str, PARK_REF_XY))
                ep_out.mkdir(parents=True, exist_ok=True)
                (ep_out / "args.json").write_text(json.dumps(vars(args), default=str, indent=1))
                ht.run_trial(sim, args, 0, ctl)
                s = locate_summary(ep_out / "trial_000_sim.npz", Path(args.ref_run) / "streamer.npz", case_xy_ref,
                                   isc.CASE)  # fmt: skip
                (ep_out / "locate.json").write_text(json.dumps(s, indent=1))
                print(f"[ws2] locate ep {ep}: {json.dumps(s)}", flush=True)
                continue
            loc = json.loads((Path(args.locate) / f"ep_{ep:03d}" / "locate.json").read_text())
            if loc["reject"]:
                continue
            tries = []
            for i, xy in enumerate(neighbours(loc["estimate_xy_ref"])):
                args.out, args.bottle = str(ep_out), f"{xy[0]},{xy[1]}"
                ep_out.mkdir(parents=True, exist_ok=True)
                (ep_out / "args.json").write_text(json.dumps(vars(args), default=str, indent=1))
                row = ht.run_trial(sim, args, i, ctl)
                v = record_verdict(
                    ep_out / f"trial_{i:03d}_sim.npz", isc.TABLE_TOP_Z, isc.BOTTLE_R, isc.BOTTLE_H
                )
                tries.append(
                    {"try": i, "bottle_xy_ref": xy, "root_at_placement": row["root_at_placement"], **v}
                )
                if v["verdict"] == "ok":
                    break
            rec = {"episode": ep, "tries": tries, "kept": tries[-1]["try"] if tries[-1]["verdict"] == "ok" else None,
                   "verdict": tries[-1]["verdict"] if tries[-1]["verdict"] == "ok" else "no_ok"}  # fmt: skip
            (ep_out / "record.json").write_text(json.dumps(rec, indent=1))
            print(f"[ws2] record ep {ep}: {rec['verdict']} after {len(tries)} tries", flush=True)
        sys.stdout.flush()
        os._exit(0)


def replay_gate(sim, args, ht, isc) -> None:
    """Every demo of --h5: its obs/sonic78 (after the planner prefix) with the bottle at its bottle_xy_ref and
    --grasp_mode assisted. Pass: verdict ok and the bottle within REPLAY_TOL_M of obs/object_pos on every tick."""
    import h5py

    p = np.load(args.planner_ref, allow_pickle=True)
    tok = np.asarray(p["token"][p["phase"] == "planner token"][0], np.float32)
    out_root, res = Path(args.out), {}
    with h5py.File(args.h5) as f:
        names = args.demos.split(",") if args.demos else sorted(f["data"], key=lambda n: int(n.split("_")[1]))
        for name in names:
            g = f["data"][name]
            s78 = g["obs/sonic78"][()]
            ref_dir = out_root / name
            ref_dir.mkdir(parents=True, exist_ok=True)
            np.savez(ref_dir / "streamer.npz", args=json.dumps({"dex3_right_order": "swap"}),
                     token=np.concatenate([np.repeat(tok[None], PREFIX, 0), s78[:, :64]]),
                     hands=np.concatenate([np.repeat(s78[:1, 64:], PREFIX, 0), s78[:, 64:]]),
                     phase=np.array(["planner token"] * PREFIX + ["episode"] * len(s78)))  # fmt: skip
            xy = [float(v) for v in g.attrs["bottle_xy_ref"]]
            args.ref_run, args.out, args.bottle = str(ref_dir), str(ref_dir), f"{xy[0]},{xy[1]}"
            ht.run_trial(sim, args, 0, ht.ReplayController(args))
            npz = ref_dir / "trial_000_sim.npz"
            v = record_verdict(npz, isc.TABLE_TOP_Z, isc.BOTTLE_R, isc.BOTTLE_H)
            d, rows = _load(npz)
            stored = g["obs/object_pos"][()]
            err = float(
                np.linalg.norm(d["bottle_pos"][rows[PREFIX : PREFIX + len(stored)]] - stored, axis=1).max()
            )
            res[name] = {"episode": int(g.attrs["source_episode"]), "verdict": v["verdict"],
                         "bottle_err_max_m": round(err, 5), "pass": v["verdict"] == "ok" and err <= REPLAY_TOL_M}  # fmt: skip
            print(f"[ws2] replay {name}: {json.dumps(res[name])}", flush=True)
    out = {
        "n_run": len(res),
        "n_pass": sum(r["pass"] for r in res.values()),
        "demos": res,
    }  # gate: gate_verdict
    (out_root / "replay_gate.json").write_text(json.dumps(out, indent=1))


def load_check(boundaries: dict, lengths: list[int], grasp_arm: str = "right") -> list[bool]:
    """Per demo (loader order): 2 contiguous subtasks on the grasping arm, 1 on the other, each from 0 to the demo's
    length. A missing arm or a demo count unlike the file's fails every demo."""
    n = len(lengths)
    if set(boundaries) != {"left", "right"} or any(len(b) != n for b in boundaries.values()):
        return [False] * n
    out = []
    for i, length in enumerate(lengths):
        ok = True
        for arm, b in boundaries.items():
            iv = [[int(v) for v in seg] for seg in b[i]]
            if len(iv) != (2 if arm == grasp_arm else 1):
                ok = False
                continue
            ok &= iv[0][0] == 0 and iv[-1][1] == length
            ok &= all(s < e for s, e in iv) and all(iv[k][1] == iv[k + 1][0] for k in range(len(iv) - 1))
        out.append(bool(ok))
    return out


def gate_verdict(replay: dict, load: dict, min_demos: int = 10) -> dict:
    """Plan Task 5 Step 3: PASS if at least min_demos demos pass both the replay and the load gate."""
    both = [n for n, r in replay.items() if r["pass"] and load.get(n, False)]
    return {"n_replay_run": len(replay), "n_replay_pass": sum(r["pass"] for r in replay.values()),
            "n_both": len(both), "pass": len(both) >= min_demos}  # fmt: skip


def load_gate(h5, task_yaml, embodiment_yaml) -> None:
    """AutoData's own source loader (the WS0 core) on the demo file."""
    from autodata_core.pool import DataGenInfoPool
    from autodata_interfaces.embodiments import embodiment_adapter_from_yaml
    from autodata_interfaces.tasks.task_descriptor import TaskDescriptor

    pool = DataGenInfoPool.from_hdf5(h5, TaskDescriptor.from_yaml(task_yaml),
                                     embodiment_adapter_from_yaml(embodiment_yaml), "cpu", uses_start_signals=False)  # fmt: skip
    import h5py

    with h5py.File(h5) as f:
        names = list(f["data"])  # the loader's order
        lengths = [int(f["data"][n].attrs["num_samples"]) for n in names]
    b = {
        arm: [[[int(v) for v in seg] for seg in eps] for eps in segs]
        for arm, segs in pool.subtask_boundaries.items()
    }
    oks = load_check(b, lengths) if pool.num_datagen_infos == len(names) else [False] * len(names)
    out = {"num_datagen_infos": pool.num_datagen_infos, "n_demos": len(names), "n_pass": sum(oks),
           "demos": dict(zip(names, oks, strict=True)), "boundaries": b}  # fmt: skip
    Path(h5).with_name(Path(h5).stem + "_load_gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("num_datagen_infos", "n_demos", "n_pass")}))


def summary(out) -> None:
    out = Path(out)
    for name in ("locate.json", "record.json"):
        files = sorted(out.glob(f"ep_*/{name}"))
        if not files:
            continue
        rows = [json.loads(f.read_text()) for f in files]
        key = "reject" if name == "locate.json" else "verdict"
        counts: dict = {}
        for r in rows:
            counts[str(r[key])] = counts.get(str(r[key]), 0) + 1
        print(name, len(rows), counts)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "calibrate":
        calibrate(sys.argv[2])
    elif cmd == "summary":
        summary(sys.argv[2])
    elif cmd == "load":
        load_gate(*sys.argv[2:5])
    elif cmd == "verdict":  # verdict REPLAY_JSON LOAD_JSON
        r, ld = (json.loads(Path(p).read_text())["demos"] for p in sys.argv[2:4])
        print(json.dumps(gate_verdict(r, ld)))
    else:
        arena(cmd)
