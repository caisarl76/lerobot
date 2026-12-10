"""WS2 Task 2 (plan 2026-12-04): one LeRobot teleop episode as a handover_trials.py replay reference.

python teleop_ref.py DATASET_ROOT EPISODE OUT_DIR [--planner_npz P]   (numpy + pyarrow, no Isaac)

The episode's `action` rows (sonic78 as sent: token[0:64], Dex3 targets[64:78] in dataset order, 50 Hz) follow a
`settle_ticks` prefix on the planner token (planner_token() needs that phase), whose hands are the first row's.
OUT_DIR/streamer.npz then plays with `handover_trials.py --mode replay --ref_run OUT_DIR` unchanged; its `args` say
dex3_right_order=swap: for dataset-order hands that is the identity in handover_trials.term_hands (`dataset` would
swap the right index and middle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

PLANNER_NPZ = (
    "/g1_isaac_eval/parity_imufix/WBC_I28_ep27_r0/streamer.npz"  # handover_trials --planner_ref default
)


def episode_ref(dataset_root: Path, episode: int, planner_npz: Path, settle_ticks: int = 250) -> dict:
    root = Path(dataset_root)
    tables = [pq.read_table(f, columns=["action", "observation.state", "frame_index", "episode_index"])
              for f in sorted(root.glob("data/*/*.parquet"))]  # fmt: skip
    rows = [t.filter(pc.equal(t["episode_index"], episode)) for t in tables]
    rows = [t for t in rows if t.num_rows]
    if not rows:
        raise ValueError(f"episode {episode} not in {root}")
    order = np.argsort(np.concatenate([t["frame_index"].to_numpy() for t in rows]), kind="stable")
    action = np.concatenate([np.stack(t["action"].to_numpy(zero_copy_only=False)) for t in rows])[order]
    state = np.concatenate([np.stack(t["observation.state"].to_numpy(zero_copy_only=False)) for t in rows])[
        order
    ]
    s = np.load(planner_npz, allow_pickle=True)
    tok = np.asarray(s["token"][s["phase"] == "planner token"][0], np.float32)
    action = action.astype(np.float32)
    return {
        "token": np.concatenate([np.repeat(tok[None], settle_ticks, 0), action[:, :64]]),
        "hands": np.concatenate([np.repeat(action[:1, 64:], settle_ticks, 0), action[:, 64:]]),
        "phase": np.array(["planner token"] * settle_ticks + ["episode"] * len(action)),
        "obs_state": state.astype(np.float32),
        "episode": int(episode),
        "fps": int(json.loads((root / "meta/info.json").read_text())["fps"]),
    }


def write_ref(
    dataset_root: Path, episode: int, out_dir: Path, planner_npz: Path, settle_ticks: int = 250
) -> Path:
    r = episode_ref(dataset_root, episode, planner_npz, settle_ticks)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    args = {"dex3_right_order": "swap", "dataset": str(dataset_root), "episode": episode, "fps": r["fps"]}
    np.savez(
        out / "streamer.npz",
        args=json.dumps(args),
        **{k: r[k] for k in ("token", "hands", "phase", "obs_state")},
    )
    return out / "streamer.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset_root")
    p.add_argument("episode", type=int)
    p.add_argument("out_dir")
    p.add_argument("--planner_npz", default=PLANNER_NPZ)
    a = p.parse_args()
    print(write_ref(Path(a.dataset_root), a.episode, Path(a.out_dir), Path(a.planner_npz)))
