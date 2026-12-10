"""WS2 Task 2: a LeRobot teleop episode as a handover_trials replay reference (numpy + pyarrow)."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training/arena_sonic"))
from teleop_ref import episode_ref, write_ref  # noqa: E402

PREFIX = 250


def _dataset(root: Path, lengths=(5, 7), seed=0):
    rng = np.random.default_rng(seed)
    rows = [(e, f) for e, n in enumerate(lengths) for f in range(n)]
    order = rng.permutation(len(rows))  # shuffled on disk: the reader must sort by frame_index
    action = rng.normal(size=(len(rows), 78)).astype(np.float32)
    state = rng.normal(size=(len(rows), 28)).astype(np.float32)
    t = pa.table({
        "observation.state": pa.array(list(state[order]), type=pa.list_(pa.float32(), 28)),
        "action": pa.array(list(action[order]), type=pa.list_(pa.float32(), 78)),
        "frame_index": [rows[i][1] for i in order],
        "episode_index": [rows[i][0] for i in order],
    })  # fmt: skip
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    pq.write_table(t, root / "data/chunk-000/file-000.parquet")
    (root / "meta/info.json").write_text(json.dumps({"fps": 50}))
    return rows, action, state


def _planner(path: Path):
    tok = np.arange(64, dtype=np.float32)
    np.savez(path, token=np.stack([tok * 0, tok]), phase=np.array(["settle", "planner token"]))
    return tok


def test_episode_ref_shapes_prefix_and_order(tmp_path):
    rows, action, state = _dataset(tmp_path / "ds")
    tok = _planner(tmp_path / "planner.npz")
    r = episode_ref(tmp_path / "ds", 1, tmp_path / "planner.npz", settle_ticks=PREFIX)
    ep = [i for i, (e, _) in enumerate(rows) if e == 1]  # in frame order (rows were built that way)
    assert len(r["token"]) == len(r["hands"]) == len(r["phase"]) == PREFIX + 7
    assert (r["phase"][:PREFIX] == "planner token").all() and (r["phase"][PREFIX:] == "episode").all()
    assert np.array_equal(r["token"][:PREFIX], np.repeat(tok[None], PREFIX, 0))
    assert np.array_equal(r["hands"][:PREFIX], np.repeat(action[ep[0], 64:][None], PREFIX, 0))
    assert np.array_equal(r["token"][PREFIX:], action[ep, :64])
    assert np.array_equal(r["hands"][PREFIX:], action[ep, 64:])
    assert np.array_equal(r["obs_state"], state[ep])
    assert r["episode"] == 1 and r["fps"] == 50


def test_write_ref_is_a_replay_reference(tmp_path):
    _dataset(tmp_path / "ds")
    _planner(tmp_path / "planner.npz")
    write_ref(tmp_path / "ds", 0, tmp_path / "out", tmp_path / "planner.npz")
    s = np.load(tmp_path / "out/streamer.npz", allow_pickle=True)
    # dataset-order hands: handover_trials.Sim.step's `swap` is the identity mapping (its `dataset` treats the right
    # hand as comm slots and swaps index/middle); handover_trials main() reads this
    assert json.loads(str(s["args"]))["dex3_right_order"] == "swap"
    assert s["token"][s["phase"] == "planner token"].shape == (PREFIX, 64)  # planner_token() reads this
    assert s["token"].shape == (PREFIX + 5, 64) and s["hands"].shape == (PREFIX + 5, 14)


def test_swap_maps_dataset_hands_to_the_same_joints():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/g1_dex3_training"))
    from handover_trials import term_hands

    h = np.arange(14, dtype=np.float32)
    assert np.array_equal(term_hands(h, "swap"), h)  # right index command -> right index joint
    assert np.array_equal(term_hands(h, "dataset")[7:], h[7:][[0, 1, 2, 5, 6, 3, 4]])


def test_replay_hands_maps_a_deploy_streamer_and_keeps_sent_labels():
    import json

    from handover_trials import replay_hands

    h = np.arange(28, dtype=np.float32).reshape(2, 14)
    dataset = {"hands": h, "args": json.dumps({"dex3_right_order": "dataset"})}
    assert np.array_equal(replay_hands(dataset)[:, 7:], h[:, 7:][:, [0, 1, 2, 5, 6, 3, 4]])
    swap = {"hands": h, "args": json.dumps({"dex3_right_order": "swap"})}
    assert np.array_equal(replay_hands(swap), h)
    assert np.array_equal(
        replay_hands({"hands": h}), h
    )  # sent label78 (no args): already in the term's order
