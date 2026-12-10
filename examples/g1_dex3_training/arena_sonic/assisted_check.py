"""WS2 Task 1 (plan 2026-12-04): the assisted grasp on the grid replays (numpy only).

python assisted_check.py ROOT   ROOT/<spot>/trial_000_sim.npz, run with --grasp_mode assisted
Rows: det_* (one per watched tick) and ctl_hands (the hands sent on that tick, same rows). det_attached[k, side] is
AssistedGrasp's weld state on that row. Expected:
  6 lifted spots: attached before the lift (bottle lowest point 2 cm above its start), attached on every row from the
          attach to the release (assisted_grasp.release_row on the sent hands), detached within 2 rows after it and
          never attached again;
  miss (bottle 10 cm sideways): never attached;
  heavy (5 kg): attached, released as above, and lifted >= 2 cm, the `grasped` height, which physical mode never reached at 5 kg (the
          arm itself sags under 49 N: the weld writes the pose once per control step, and in the 4 substeps between
          writes the bottle loads the fingers; measured 3.1 cm);
  knocked-over spots (physical mode): reported, not gated.
"""

import json
import sys
from pathlib import Path

import numpy as np
from assisted_grasp import release_row

KNOCKED = ("x0.332_y-0.07", "x0.332_y-0.09")
LIFT_M, DETACH_ROWS = 0.02, 2


def detached(att: np.ndarray, rel: int | None) -> bool:
    """A row with both hands free is seen within DETACH_ROWS of the release, and no weld comes back after it."""
    if rel is None:
        return False
    free = np.flatnonzero(~att[rel : rel + DETACH_ROWS + 1].any(1))
    return bool(len(free)) and not att[rel + int(free[0]) :].any()


def spot(run: Path) -> dict:
    d = np.load(run / "trial_000_sim.npz", allow_pickle=True)
    if "det_attached" not in d.files:
        return {"error": "no det_attached column (not an assisted run)"}
    att = d["det_attached"]
    side = int(np.argmax(att.sum(0)))
    a = att[:, side]
    lift = d["det_bottle_low_z"] - d["det_bottle_low_z"][0]
    s = {
        "side": ("left", "right")[side],
        "any_attached": bool(a.any()),
        "max_lift_cm": round(100 * float(lift.max()), 2),
    }
    if not a.any():
        return s
    first = int(np.argmax(a))
    lifted = np.flatnonzero(lift >= LIFT_M)
    rel = release_row(d["ctl_hands"], side, first)
    s.update(attach=first, lift=int(lifted[0]) if len(lifted) else None, release=rel,
             held_to_release=bool(a[first : rel if rel is not None else len(a)].all()),
             detached_after_release=detached(att, rel))  # fmt: skip
    return s


def main(root):
    root = Path(root)
    res, ok = {}, True
    for run in sorted(p for p in root.iterdir() if (p / "trial_000_sim.npz").exists()):
        s, name = spot(run), run.name
        if "error" in s:
            s["pass"] = False
        elif name.startswith("miss_"):
            s["pass"] = not s["any_attached"]
        elif name.startswith("heavy"):
            s["pass"] = (s["any_attached"] and s["max_lift_cm"] >= 100 * LIFT_M
                         and s["held_to_release"] and s["detached_after_release"])  # fmt: skip
        elif name in KNOCKED:
            s["pass"] = None  # reported only
        else:
            s["pass"] = (s["any_attached"] and s["lift"] is not None and s["attach"] < s["lift"]
                         and s["held_to_release"] and s["detached_after_release"])  # fmt: skip
        res[name] = s
        ok &= s["pass"] is not False
    gated = [n for n in res if res[n]["pass"] is not None]
    res["pass"] = bool(ok and len(gated) == 8)
    (root / "assisted_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("ASSISTED PASS" if res["pass"] else "ASSISTED FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
