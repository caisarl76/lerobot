"""Task 5 Steps 2-3 (plan 2026-11-27): the hold detector on the grid replays against the step-3 answer key (numpy only).

python hold_check.py ROOT   ROOT/<spot>/trial_000_sim.npz for the 8 grid spots, ROOT/miss_*, ROOT/heavy5kg_*
Answer key: lifted at 6 spots, knocked over at x0.332_y-0.07 and x0.332_y-0.09. Expected:
  lifted: touching before the lift (bottle lowest point 2 cm above its start), grasped from the lift until the hand
          opens (the reference's handover release: the measured index/middle closure of the holding hand first falls
          3 % below its value at the lift; before the finish blend-out); knocked over: grasped never true;
  miss (bottle 10 cm sideways): touching never true; heavy (5 kg): touching true, grasped never true.
"""

import json
import sys
from pathlib import Path

import numpy as np

KNOCKED = ("x0.332_y-0.07", "x0.332_y-0.09")
LIFT_M = 0.02
CLOSURE = {0: [3, 4, 5, 6], 1: [10, 11, 12, 13]}  # hand_q (sim_scene.HANDS) index/middle joints per hand


def load(run):
    d = np.load(Path(run) / "trial_000_sim.npz", allow_pickle=True)
    rows = np.searchsorted(d["t"], d["det_t"] - 1e-9)  # det rows -> record rows (same ticks)
    return d, d["phase"][rows]


def spot_scores(run):
    d, phase = load(run)
    touching, grasped = d["det_touching"].any(1), d["det_grasped"].any(1)
    lifted = d["det_bottle_low_z"] - d["det_bottle_low_z"][0] >= LIFT_M
    lift = int(np.argmax(lifted)) if lifted.any() else None
    out = np.flatnonzero(phase == "blend out")
    blend = int(out[0]) if len(out) else len(phase)
    first_touch = int(np.argmax(touching)) if touching.any() else None
    hand = int(np.argmax(d["det_touching"].sum(0)))  # the hand that touched longest
    rows = np.searchsorted(d["t"], d["det_t"] - 1e-9)
    closure = d["hand_q"][rows][:, CLOSURE[hand]].mean(1)
    release = blend
    if lift is not None:
        opened = np.flatnonzero(closure[lift:blend] < 0.97 * closure[lift])
        release = lift + int(opened[0]) if len(opened) else blend
    s = {"first_touch": first_touch, "lift": lift, "release": release, "blend_out": blend,
         "any_touching": bool(touching.any()),
         "any_grasped": bool(grasped.any()), "hands_touching": d["det_touching"].any(0).tolist(),
         "max_penetration_mm": round(1000 * float(d["det_penetration_m"].max()), 2),
         "max_force_n": round(float(d["det_force"][:, :14].max()), 1)}  # fmt: skip
    if lift is not None:
        s["grasped_frac_lift_to_release"] = (
            round(float(grasped[lift:release].mean()), 3) if release > lift else 0.0
        )
    return s


def main(root):
    root = Path(root)
    res, ok = {}, True
    for run in sorted(p for p in root.iterdir() if (p / "trial_000_sim.npz").exists()):
        s = spot_scores(run)
        name = run.name
        if name.startswith("miss_"):
            s["pass"] = not s["any_touching"]
        elif name.startswith("heavy"):
            s["pass"] = s["any_touching"] and not s["any_grasped"]
        elif name in KNOCKED:
            s["pass"] = not s["any_grasped"]
        else:
            s["pass"] = (s["lift"] is not None and s["first_touch"] is not None and s["first_touch"] < s["lift"]
                         and s.get("grasped_frac_lift_to_release", 0) >= 0.95)  # fmt: skip
        res[name] = s
        ok &= s["pass"]
    res["pass"] = bool(ok and len(res) == 10)
    (root / "hold_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("HOLD PASS" if res["pass"] else "HOLD FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
