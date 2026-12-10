"""Task 7 Step 1 (plan 2026-11-27): frozen-lift hold trials, each recomputed from its own log (numpy only).

python freeze_check.py ROOT   ROOT/<spot>/trial_000_sim.npz from handover_trials.py --mode replay --freeze_lift_cm 10
From one log alone: the lift tick (grasp_metrics.lift_tick on the bottle's lowest point from the logged pose, before
the finish blend-out), that the hand command stayed the lift tick's closed command for the whole window, and the
palm-frame slip (grasp_metrics.palm_slip_m) over [lift_tick, window_end). Also per trial: touching on every window
tick, drop (lowest point > 3 cm below its lift-tick height), max penetration. More than 2 of 6 lift_shortfall: stop
and report the lift heights (the target height is then a user decision).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grasp_metrics import lift_tick, palm_slip_m  # noqa: E402

RIGHT_CLOSURE = [10, 11, 12, 13]  # dataset hand order: right index_0/1, middle_0/1
CLOSED_RAD = 0.5


def rot_to_xyzw(r):
    """Rotation matrices [T,3,3] -> quaternions xyzw (Shepperd, largest diagonal term)."""
    out = np.empty((len(r), 4))
    for k, m in enumerate(r):
        t = np.trace(m)
        i = int(np.argmax([t, m[0, 0], m[1, 1], m[2, 2]]))
        if i == 0:
            w = np.sqrt(1 + t) / 2
            out[k] = [
                (m[2, 1] - m[1, 2]) / (4 * w),
                (m[0, 2] - m[2, 0]) / (4 * w),
                (m[1, 0] - m[0, 1]) / (4 * w),
                w,
            ]
        else:
            a, b, c = (i - 1, i % 3, (i + 1) % 3)
            v = np.zeros(4)
            v[a] = np.sqrt(1 + 2 * m[a, a] - t) / 2
            v[b] = (m[b, a] + m[a, b]) / (4 * v[a])
            v[c] = (m[c, a] + m[a, c]) / (4 * v[a])
            v[3] = (m[c, b] - m[b, c]) / (4 * v[a])
            out[k] = v
    return out


def low_z(pos, quat_wxyz, h, r):
    x, y = quat_wxyz[:, 1], quat_wxyz[:, 2]
    cos_t = np.abs(1 - 2 * (x * x + y * y))
    return pos[:, 2] - (h / 2 * cos_t + r * np.sqrt(np.clip(1 - cos_t**2, 0, None)))


def trial(npz):
    d = np.load(npz, allow_pickle=True)
    rows = np.searchsorted(d["t"], d["det_t"] - 1e-9)  # watched ticks (= det_*, ctl_* rows) -> record rows
    phase = d["phase"][rows]
    z = low_z(
        d["bottle_pos"][rows], d["bottle_quat"][rows], float(d["ctl_bottle_h"]), float(d["ctl_bottle_r"])
    )
    blend = np.flatnonzero(phase == "blend out")
    deadline = int(blend[0]) - 1 if len(blend) else len(z) - 1
    lt = lift_tick(
        z, float(d["ctl_support_z"]), 0, deadline, target_m=float(d["ctl_freeze_lift_m"]), tol_m=0.01
    )
    logged = int(d["ctl_lift_tick"])
    out = {"outcome": str(d["ctl_outcome"]), "lift_tick_logged": logged, "lift_tick_recomputed": lt,
           "max_lift_cm": round(100 * float(z.max() - d["ctl_support_z"]), 2)}  # fmt: skip
    if logged < 0:
        out["recompute_ok"] = lt is None
        return out
    end = int(d["ctl_window_end"])
    w = slice(logged, end)
    hands = d["ctl_hands"]
    cmd_const = bool(np.all(hands[w] == hands[logged]))
    closed = float(hands[logged, RIGHT_CLOSURE].mean())
    slip = palm_slip_m(
        d["bottle_pos"][rows], d["palm"][rows][:, 1], rot_to_xyzw(d["wrist_R"][rows][:, 1]), logged, end - 1
    )
    out.update({"window": [logged, end], "window_ticks": end - logged, "hand_cmd_constant": cmd_const,
                "hand_cmd_closure_rad": round(closed, 3), "frozen_rows": int(d["ctl_frozen"][w].sum()),
                "touching_all": bool(d["det_touching"][w, 1].all()),
                "touching_ticks": int(d["det_touching"][w, 1].sum()), "palm_slip_cm": round(100 * slip, 2),
                "drop": bool((z[logged] - z[w]).max() > 0.03),
                "max_penetration_mm": round(1000 * float(d["det_penetration_m"][w].max()), 2)})  # fmt: skip
    out["recompute_ok"] = lt == logged and cmd_const and closed >= CLOSED_RAD and end - logged == 101
    return out


def main(root):
    root = Path(root)
    res = {
        p.name: trial(p / "trial_000_sim.npz")
        for p in sorted(root.iterdir())
        if (p / "trial_000_sim.npz").exists()
    }
    shortfall = sum(r["outcome"] == "lift_shortfall" for r in res.values())
    res["summary"] = {"trials": len(res), "lift_shortfall": shortfall,
                      "log_check_pass": all(r["recompute_ok"] for r in res.values()),
                      "stop_for_user": shortfall > 2}  # fmt: skip
    (root / "freeze_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("LOG CHECK PASS" if res["summary"]["log_check_pass"] else "LOG CHECK FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
