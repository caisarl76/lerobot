"""WS2 Task 4 (plan 2026-12-04): recorded assisted replays -> AutoData source demos (numpy + h5py, no Isaac).

python source_demo.py OUT_H5 SIDE REC_ROOT     every REC_ROOT/ep_*/record.json with verdict ok and that grasp side

Layout of AutoData's datasets/annotated_datasets/dataset_g1_annotated.hdf5 (checked on that file, 2026-12-04):
actions[T,32] = left wrist pose, right wrist pose (position + quaternion xyzw, = target_eef_pose), 14 hands in
AUTODATA_HAND_ORDER, base command (zeros here); obs/*_eef_quat, obs/object_rot and states/*/root_pose use wxyz.
eef = {side}_wrist_yaw_link, position world minus env origin. target_eef_pose = eef_pose: the source is a token
replay, so there is no commanded wrist pose. Our additions: obs/sonic78 (the label as sent, dataset hand order),
obs/attached (the weld, left/right).

Span: the episode's first tick (after the 250-tick planner prefix) to release + TAIL ticks, or the episode end.
Subtask signal grasp_<side>: false before the lift row (bottle lowest point 5 cm above the case top while welded),
true from it. mp_end_step (MoMaGen's pre-grasp) = attach - 50 ticks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_encoder import AUTODATA_HAND_ORDER, dataset_to_autodata_hands  # noqa: E402
from ws2_sources import PREFIX  # noqa: E402

TAIL, PRE_GRASP = 25, 50
ENV_ARGS = {
    "env_name": "g1_sonic_handover",
    "type": 2,
    "sim_args": {"dt": 0.005, "decimation": 4, "num_envs": 1},
}


def _mat(pos, q_xyzw):
    x, y, z, w = np.moveaxis(np.asarray(q_xyzw, np.float64), -1, 0)
    t = np.zeros((*np.shape(pos)[:-1], 4, 4))
    t[..., 0, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1)
    t[..., 1, :3] = np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1)
    t[..., 2, :3] = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    t[..., :3, 3], t[..., 3, 3] = pos, 1.0
    return t


def _wxyz(q_xyzw):
    return np.asarray(q_xyzw)[..., [3, 0, 1, 2]]


def _demo(g, ep_dir: Path, side: str) -> None:
    rec = json.loads((ep_dir / "record.json").read_text())
    tr = next(t for t in rec["tries"] if t["try"] == rec["kept"])
    d = np.load(ep_dir / f"trial_{rec['kept']:03d}_sim.npz", allow_pickle=True)
    rows_all = np.searchsorted(d["t"], d["det_t"] - 1e-9)
    n_det = len(d["det_t"])
    end = n_det if tr["release_row"] is None else min(n_det, tr["release_row"] + TAIL)
    det = np.arange(PREFIX, end)
    rows = rows_all[det]
    wrist = d["wrist_pose"][rows]  # [T, 2, 7] position + xyzw
    names = list(d["joint_names"])
    hands_sent = d["ctl_hands"][det]
    t_n = len(det)
    actions = np.zeros((t_n, 32), np.float32)
    actions[:, 0:7], actions[:, 7:14] = wrist[:, 0], wrist[:, 1]
    actions[:, 14:28] = dataset_to_autodata_hands(hands_sent)
    lift = tr["lift_row"] - PREFIX
    signal = np.arange(t_n) >= lift
    bq = d["bottle_quat"][rows]  # wxyz
    bq_xyzw = bq[:, [1, 2, 3, 0]]
    root = d["root_pose"][rows]  # position + xyzw
    root_wxyz = np.concatenate([root[:, :3], _wxyz(root[:, 3:])], 1)
    bottle = np.concatenate([d["bottle_pos"][rows], bq], 1)

    g.create_dataset("actions", data=actions)
    dg = g.create_group("obs/datagen_info")
    for i, s in enumerate(("left", "right")):
        m = _mat(wrist[:, i, :3], wrist[:, i, 3:]).astype(np.float32)
        dg.create_dataset(f"eef_pose/{s}", data=m)
        dg.create_dataset(f"target_eef_pose/{s}", data=m)
        g.create_dataset(f"obs/{s}_eef_pos", data=wrist[:, i, :3].astype(np.float32))
        g.create_dataset(f"obs/{s}_eef_quat", data=_wxyz(wrist[:, i, 3:]).astype(np.float32))
    dg.create_dataset("object_pose/bottle", data=_mat(d["bottle_pos"][rows], bq_xyzw).astype(np.float32))
    dg.create_dataset(f"subtask_term_signals/grasp_{side}", data=signal)
    g.create_dataset("obs/hand_joint_state", data=d["joint_pos"][rows][:, [names.index(n) for n in AUTODATA_HAND_ORDER]].astype(np.float32))  # fmt: skip
    g.create_dataset("obs/robot_joint_pos", data=d["joint_pos"][rows].astype(np.float32))
    g.create_dataset("obs/object_pos", data=d["bottle_pos"][rows].astype(np.float32))
    g.create_dataset("obs/object_rot", data=bq.astype(np.float32))
    g.create_dataset(
        "obs/sonic78", data=np.concatenate([d["ctl_token"][det], hands_sent], 1).astype(np.float32)
    )
    g.create_dataset("obs/attached", data=d["det_attached"][det])
    states = {"articulation/robot/joint_position": d["joint_pos"][rows], "articulation/robot/joint_velocity": d["joint_vel"][rows],
              "articulation/robot/root_pose": root_wxyz, "articulation/robot/root_velocity": d["root_vel"][rows],
              "rigid_object/bottle/root_pose": bottle, "rigid_object/bottle/root_velocity": d["bottle_vel"][rows]}  # fmt: skip
    for k, v in states.items():
        g.create_dataset(f"states/{k}", data=np.asarray(v, np.float32))
        g.create_dataset(f"initial_state/{k}", data=np.asarray(v[:1], np.float32))
    g.attrs.update(num_samples=t_n, success=True, source_episode=int(rec["episode"]), grasp_side=side,
                   bottle_xy_ref=tr["bottle_xy_ref"], stance=tr["root_at_placement"],
                   mp_end_step=int(tr["attach_row"] - PREFIX - PRE_GRASP), subtask_term_step=int(lift),
                   release_step=-1 if tr["release_row"] is None else int(tr["release_row"] - PREFIX))  # fmt: skip


def write_demos(records: list[Path], out_h5: Path, side: str) -> int:
    with h5py.File(out_h5, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps(ENV_ARGS)
        total = 0
        for i, ep_dir in enumerate(records):
            _demo(data.create_group(f"demo_{i}"), Path(ep_dir), side)
            total += int(data[f"demo_{i}"].attrs["num_samples"])
        data.attrs["total"] = total
    return len(records)


if __name__ == "__main__":
    out_h5, side, root = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    eps = []
    for f in sorted(root.glob("ep_*/record.json")):
        r = json.loads(f.read_text())
        if r["verdict"] == "ok" and next(t for t in r["tries"] if t["try"] == r["kept"])["side"] == side:
            eps.append(f.parent)
    print(out_h5, write_demos(eps, Path(out_h5), side), "demos")
