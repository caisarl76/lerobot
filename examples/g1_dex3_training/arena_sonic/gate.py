"""Step-2 gate: palm path of the Arena g1_sonic token replays vs the C++ deploy runs (Isaac 5.1 harness) they replay.

Both sides are scored on the reference streamer's "episode" ticks, palms in the pelvis frame (as sonic_stream_eval.py).
Arena is shifted by -3..+3 control ticks and the best shift is reported (the deploy applies a token on its next
50 Hz tick). Also: the C++ runs of one episode against each other (the deploy's own run-to-run spread).
Gate: best-shift palm difference p95 <= 1.0 cm on every run.
Usage: python gate.py ARENA_GATE_DIR REF_ROOT   (runs named <name> in ARENA_GATE_DIR; REF map below)
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

REF = {  # arena run name -> reference run dir (relative to REF_ROOT)
    **{f"ep{e}_r{r}": f"parity_imufix/WBC_I28_ep{e}_r{r}" for e in (27, 35) for r in range(3)},
    "meas_ep30": "replay_meas/ep30",
}
GATE_CM = 1.0


def rot(q):
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)  # fmt: skip


def palms(sim, walls, shift=0):
    j = np.clip(np.searchsorted(sim["wall"], walls) + shift, 0, len(sim["wall"]) - 1)
    p = sim["pelvis"][j]
    return np.einsum("kpi,kij->kpj", sim["palm"][j] - p[:, None, :3], rot(p[:, 3:7]))


def diff(a, b):
    e = np.linalg.norm(a - b, axis=-1).ravel() * 100
    return {
        "p50": round(float(np.median(e)), 2),
        "p95": round(float(np.percentile(e, 95)), 2),
        "max": round(float(e.max()), 2),
    }


def tilt_max(sim):
    q = sim["pelvis"][:, 3:7]
    return round(float(np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1))).max()), 1)


def main():
    arena_root, ref_root = Path(sys.argv[1]), Path(sys.argv[2])
    rows, refs = [], {}
    for name, rel in REF.items():
        run = arena_root / name / "sim" / "sim_state.npz"
        if not run.exists():
            continue
        s = np.load(ref_root / rel / "streamer.npz", allow_pickle=True)
        walls = s["wall"][s["phase"] == "episode"]
        a, r = np.load(run), np.load(ref_root / rel / "sim" / "sim_state.npz")
        pr = palms(r, walls)
        refs.setdefault(name.split("_r")[0], []).append((name, r, walls))
        by_shift = {k: diff(palms(a, walls, k), pr) for k in range(-3, 4)}
        best = min(by_shift, key=lambda k: by_shift[k]["p95"])
        rows.append({"run": name, "ticks": int(len(walls)), "best_shift_ticks": best, "palm_diff_cm": by_shift[best],
                     "palm_diff_cm_shift0": by_shift[0], "tilt_max_deg": {"arena": tilt_max(a), "cpp": tilt_max(r)},
                     "pass": by_shift[best]["p95"] <= GATE_CM})  # fmt: skip
    spread = []
    for runs in refs.values():  # C++ deploy vs itself, same tokens
        for (n1, r1, w1), (n2, r2, w2) in itertools.combinations(
            runs, 2
        ):  # same tokens tick by tick, own clocks
            n = min(len(w1), len(w2))
            spread.append(
                {"pair": f"{n1} vs {n2}", "palm_diff_cm": diff(palms(r1, w1[:n]), palms(r2, w2[:n]))}
            )
    out = {
        "gate_p95_cm": GATE_CM,
        "pass": bool(rows) and all(r["pass"] for r in rows),
        "runs": rows,
        "cpp_vs_cpp": spread,
    }
    (arena_root / "gate.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(
            f"{r['run']:10s} shift {r['best_shift_ticks']:+d}  palm diff {r['palm_diff_cm']}  tilt {r['tilt_max_deg']}  {'PASS' if r['pass'] else 'FAIL'}"
        )
    for s in spread:
        print(f"cpp spread {s['pair']:22s} {s['palm_diff_cm']}")
    print("GATE", "PASS" if out["pass"] else "FAIL")


if __name__ == "__main__":
    main()
