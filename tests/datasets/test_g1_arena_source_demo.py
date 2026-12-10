"""WS2 Task 4: AutoData source-demo writer (numpy + h5py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from source_demo import TAIL, write_demos  # noqa: E402
from stream_encoder import AUTODATA_HAND_ORDER, HANDS, autodata_to_dataset_hands  # noqa: E402
from ws2_sources import PREFIX  # noqa: E402

SETTLE, T_EP, LIFT, RELEASE = 250, 300, 180, 250  # episode ticks


def _quat_xyzw(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _record(root: Path, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    n_det = PREFIX + T_EP
    n_rec = SETTLE + n_det
    names = [f"body_{i}_joint" for i in range(29)] + list(HANDS)
    wq = _quat_xyzw(rng, n_rec * 2).reshape(n_rec, 2, 4)
    wrist = np.concatenate([rng.normal(size=(n_rec, 2, 3)), wq], -1)
    t = np.arange(n_rec) * 0.02
    d = {"t": t, "det_t": t[SETTLE:], "joint_names": np.array(names),
         "joint_pos": rng.normal(size=(n_rec, 43)), "joint_vel": rng.normal(size=(n_rec, 43)),
         "root_pose": np.concatenate([rng.normal(size=(n_rec, 3)), _quat_xyzw(rng, n_rec)], 1),
         "root_vel": rng.normal(size=(n_rec, 6)), "wrist_pose": wrist,
         "bottle_pos": rng.normal(size=(n_rec, 3)), "bottle_quat": _quat_xyzw(rng, n_rec)[:, [3, 0, 1, 2]],
         "bottle_vel": rng.normal(size=(n_rec, 6)),
         "ctl_token": rng.normal(size=(n_det, 64)), "ctl_hands": rng.normal(size=(n_det, 14)),
         "det_attached": np.zeros((n_det, 2), bool)}  # fmt: skip
    d["det_attached"][PREFIX + 150 : PREFIX + RELEASE, 1] = True
    ep = root / "ep_007"
    ep.mkdir(parents=True)
    np.savez(ep / "trial_002_sim.npz", **d)
    tries = [{"try": 2, "bottle_xy_ref": [0.33, -0.06], "root_at_placement": [0.04, -0.01, 1.3], "side": "right",
              "attach_row": PREFIX + 150, "lift_row": PREFIX + LIFT, "release_row": PREFIX + RELEASE, "verdict": "ok"}]  # fmt: skip
    (ep / "record.json").write_text(json.dumps({"episode": 7, "tries": tries, "kept": 2, "verdict": "ok"}))
    return ep


@pytest.fixture
def demo(tmp_path):
    ep = _record(tmp_path)
    assert write_demos([ep], tmp_path / "out.hdf5", "right") == 1
    with h5py.File(tmp_path / "out.hdf5") as f:
        yield f["data/demo_0"], np.load(ep / "trial_002_sim.npz", allow_pickle=True), f


def test_signal_rises_at_lift(demo):
    g, _, _ = demo
    s = g["obs/datagen_info/subtask_term_signals/grasp_right"][()]
    assert not s[LIFT - 1] and s[LIFT] and s[LIFT:].all() and not s[:LIFT].any()


def test_shapes_and_quat_convention(demo):
    g, d, _ = demo
    rows = SETTLE + PREFIX + np.arange(RELEASE + TAIL)
    w = d["wrist_pose"][rows, 1]
    assert np.allclose(g["actions"][:, 7:14], w)  # action poses: xyzw (= target_eef_pose)
    assert np.allclose(g["obs/right_eef_quat"][()], w[:, [6, 3, 4, 5]])  # obs quaternions: wxyz
    x, y, z, qw = w[10, 3:]
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - qw * z), 2 * (x * z + qw * y)],
                  [2 * (x * y + qw * z), 1 - 2 * (x * x + z * z), 2 * (y * z - qw * x)],
                  [2 * (x * z - qw * y), 2 * (y * z + qw * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip
    pose = g["obs/datagen_info/eef_pose/right"][10]
    assert np.allclose(pose[:3, :3], r, atol=1e-6) and np.allclose(pose[:3, 3], w[10, :3])
    assert np.allclose(
        g["obs/datagen_info/target_eef_pose/right"][()], g["obs/datagen_info/eef_pose/right"][()]
    )
    assert np.allclose(g["obs/datagen_info/object_pose/bottle"][10][:3, 3], d["bottle_pos"][rows[10]])
    assert g["actions"].shape == (RELEASE + TAIL, 32) and np.allclose(g["actions"][:, 28:], 0)


def test_hand_order_roundtrip(demo):
    g, d, _ = demo
    det = PREFIX + np.arange(RELEASE + TAIL)
    assert np.allclose(autodata_to_dataset_hands(g["actions"][:, 14:28]), d["ctl_hands"][det])
    assert np.allclose(g["obs/sonic78"][()], np.concatenate([d["ctl_token"][det], d["ctl_hands"][det]], 1))
    names = list(d["joint_names"])
    rows = SETTLE + PREFIX + np.arange(RELEASE + TAIL)
    hq = d["joint_pos"][rows][:, [names.index(n) for n in AUTODATA_HAND_ORDER]]
    assert np.allclose(g["obs/hand_joint_state"][()], hq)


def test_cut_after_release_and_attrs(demo):
    g, _, f = demo
    assert g.attrs["num_samples"] == RELEASE + TAIL and g["actions"].shape[0] == RELEASE + TAIL
    assert g.attrs["source_episode"] == 7 and g.attrs["grasp_side"] == "right"
    assert g.attrs["subtask_term_step"] == LIFT and g.attrs["release_step"] == RELEASE
    assert g.attrs["mp_end_step"] == 150 - 50
    assert json.loads(f["data"].attrs["env_args"])["env_name"] == "g1_sonic_handover"
    assert g["initial_state/rigid_object/bottle/root_pose"].shape == (1, 7)
