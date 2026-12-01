"""Task 3 smoke checks in sim: per-env streams and a reset of one env alone (plan 2026-11-27, Task 3 Step 4).

run --check joint --out OUT [--ref REF] g1_sonic_replay --embodiment g1_sonic_joint --num_envs 2 (or 1)
    env 0 sweeps the right shoulder pitch (0.4 rad sine, 4 s period); env 1 holds pose A (right shoulder pitch
    DEFAULT - 0.4) until tick 150, is reset alone there, then holds pose B (DEFAULT). 300 ticks.
run --check queue --out OUT --ref REF g1_sonic_replay --num_envs 2
    token mode, 40 ticks: tokens change at ticks 10 and 25, hands at 15 and 30; env 1 is reset alone at tick 20
    with other tokens and hands before and after. Tokens come from REF/streamer.npz.
check joint ONE_ENV_OUT TWO_ENV_OUT | check queue OUT   (numpy only) -> prints PASS/FAIL, writes check.json
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sonic_roundtrip_audit import BODY_NAMES, DEFAULT  # noqa: E402
from sonic_targets import ISAAC_FROM_MOTOR  # noqa: E402
from stream_encoder import LOOKAHEAD, anchor_heading_6d  # noqa: E402

RSP = BODY_NAMES.index("right_shoulder_pitch_joint")  # motor order
RSP_ISAAC = int(np.flatnonzero(np.asarray(ISAAC_FROM_MOTOR) == RSP)[0])  # encoder rows are in Isaac order
ANCHOR = slice(584, 644)
ID4 = np.array([1.0, 0, 0, 0])
RESET_JOINT, RESET_QUEUE = 150, 20


def joint_actions(k, n_envs):
    sweep = np.asarray(DEFAULT, np.float64).copy()
    sweep[RSP] += 0.4 * np.sin(2 * np.pi * k * 0.02 / 4.0)
    pose_a = np.asarray(DEFAULT, np.float64).copy()
    pose_a[RSP] -= 0.4
    rows = [sweep, pose_a if k < RESET_JOINT else np.asarray(DEFAULT, np.float64)][:n_envs]
    return np.stack([np.r_[q, np.zeros(14)] for q in rows]).astype(np.float32)


def queue_actions(k, tokens):
    p_tok = (k >= 10) + (k >= 25)
    p_hand = (k >= 15) + (k >= 30)
    after = k >= RESET_QUEUE
    t0 = tokens[[0, 150, 300][p_tok]]
    t1 = tokens[[25 + 100 * after, 175 + 100 * after, 325][p_tok] % len(tokens)]
    h0 = np.full(14, 0.2 * p_hand)
    h1 = h0 + 0.1 + 0.05 * after
    return np.stack([np.r_[t0, h0], np.r_[t1, h1]]).astype(np.float32)


def run(args):
    import torch
    import warp as wp
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    with SimulationAppContext(args):
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.g1_sonic  # noqa: F401  registers g1_sonic, g1_sonic_joint, g1_sonic_replay

        parser = get_isaaclab_arena_environments_cli_parser(add_args(get_isaaclab_arena_cli_parser()))
        args, hydra = parser.parse_known_args()
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        env.reset()
        u = env.unwrapped
        n, dev = u.num_envs, u.device
        term = u.action_manager.get_term("sonic")
        robot = u.scene["robot"]
        tokens = np.load(Path(args.ref) / "streamer.npz", allow_pickle=True)["token"] if args.ref else None
        ticks, reset_at = (300, RESET_JOINT) if args.check == "joint" else (40, RESET_QUEUE)
        rec = {k: [] for k in ("sent", "decoded", "applied", "enc_input", "pelvis_z", "stream_reset", "root_quat",
                               "init_quat")}  # fmt: skip
        for k in range(ticks):
            if k == reset_at and n > 1:
                u._reset_idx(torch.tensor([1], device=dev))
            act = joint_actions(k, n) if args.check == "joint" else queue_actions(k, tokens)
            env.step(torch.as_tensor(act, device=dev))
            rec["sent"].append(term.label78.copy() if args.check == "joint" else act)
            rec["decoded"].append(term.decoded_token.astype(np.float32).copy())
            rec["applied"].append(term.processed_actions[:, 29:].cpu().numpy().copy())
            if args.check == "joint":
                rec["enc_input"].append(term.last_enc_input.copy())
                rec["stream_reset"].append(term.stream_reset.copy())
                rec["root_quat"].append(term.last_root_quat.copy())
                rec["init_quat"].append(np.stack([term.init_quat(i) for i in range(n)]))
            rec["pelvis_z"].append(wp.to_torch(robot.data.root_link_pos_w)[:, 2].cpu().numpy().copy())
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / "smoke.npz", reset_at=reset_at, num_envs=n, **{k: np.asarray(v) for k, v in rec.items()}
        )
        print(f"[joint_smoke] wrote {out / 'smoke.npz'}", flush=True)
        os._exit(0)  # Kit can hang in app.close(); the record is on disk


def queue_relations(sent, decoded, applied, resets):
    """Rows off the exact relations: decoded[k] == sent[k-1, :64] (sent[k] on tick 0 and on an env's first tick
    after its reset); applied[k] == sent[k, 64:]."""
    exp = np.concatenate([sent[:1, :, :64], sent[:-1, :, :64]])
    for k, e in resets:
        exp[k, e] = sent[k, e, :64]
    tok_off = np.any(decoded != exp, axis=2)
    hand_off = np.any(applied != sent[:, :, 64:], axis=2)
    return int(tok_off.sum()), int(hand_off.sum())


def check_queue(out):
    d = np.load(Path(out) / "smoke.npz")
    sent, r = d["sent"], int(d["reset_at"])
    tok_off, hand_off = queue_relations(sent, d["decoded"], d["applied"], [(r, 1)])
    # the relations must not hold trivially: the sent token changes on the checked ticks
    changes = {"env0_token": np.flatnonzero(np.any(sent[1:, 0, :64] != sent[:-1, 0, :64], 1)) + 1,
               "env0_hands": np.flatnonzero(np.any(sent[1:, 0, 64:] != sent[:-1, 0, 64:], 1)) + 1,
               "env1_token": np.flatnonzero(np.any(sent[1:, 1, :64] != sent[:-1, 1, :64], 1)) + 1}  # fmt: skip
    ok = tok_off == 0 and hand_off == 0 and list(changes["env0_token"]) == [10, 25]
    ok &= list(changes["env0_hands"]) == [15, 30] and r in changes["env1_token"]
    return {"pass": bool(ok), "token_rows_off": tok_off, "hand_rows_off": hand_off,
            "changes": {k: v.tolist() for k, v in changes.items()}}  # fmt: skip


def check_joint(one, two):
    a, b = np.load(Path(one) / "smoke.npz"), np.load(Path(two) / "smoke.npz")
    r = int(b["reset_at"])
    # env 0 must not see env 1: reference-driven blocks equal exactly; the anchor follows each run's own physics
    # (1-env vs 2-env CPU scenes differ by ~1e-4 from tick 1 on), so it gets a loose bound
    diff = np.abs(a["enc_input"][:, 0] - b["enc_input"][:, 0])
    anchor_err = float(diff[:, ANCHOR].max())
    diff[:, ANCHOR] = 0
    env0_err = float(diff.max())
    pos = b["enc_input"][:, 1, 4:294].reshape(len(b["enc_input"]), 10, 29)
    after = pos[r:]
    pose_a = DEFAULT[RSP] - 0.4
    a_rows_after = int(np.count_nonzero(np.any(np.abs(after[:, :, RSP_ISAAC] - pose_a) < 1e-6, axis=1)))
    b_err = float(np.abs(after - np.asarray(DEFAULT, np.float32)[ISAAC_FROM_MOTOR]).max())
    a_rows_before = int(
        np.count_nonzero(np.all(np.abs(pos[LOOKAHEAD:r, :, RSP_ISAAC] - pose_a) < 1e-6, axis=1))
    )
    tok_off, hand_off = queue_relations(b["sent"], b["decoded"], b["applied"], [(r, 1)])
    z = float(np.abs(a["pelvis_z"][100:, 0] - 0.787).max())
    extra = {}
    if "stream_reset" in b and len(b["stream_reset"]):  # records from 2026-12-01 on
        want = np.zeros(b["stream_reset"].shape, bool)
        want[0], want[r, 1] = True, True  # both envs start at row 0; env 1 is reset alone at row r
        extra["stream_reset_matches_schedule"] = bool(np.array_equal(b["stream_reset"], want))
        exp = np.stack([[anchor_heading_6d(q, iq, np.tile(ID4, (10, 1)), ID4) for q, iq in zip(qs, iqs, strict=True)]
                        for qs, iqs in zip(b["root_quat"], b["init_quat"], strict=True)])  # fmt: skip
        extra["anchor_vs_own_root_max_err"] = float(np.abs(b["enc_input"][:, :, ANCHOR] - exp).max())
        ok_extra = extra["stream_reset_matches_schedule"] and extra["anchor_vs_own_root_max_err"] <= 1e-6
    else:
        ok_extra = True
    ok = env0_err <= 1e-6 and anchor_err <= 0.01 and a_rows_after == 0 and b_err <= 1e-6 and a_rows_before > 0
    ok &= tok_off == 0 and hand_off == 0 and ok_extra
    return {"pass": bool(ok), **extra, "env0_enc_input_max_err_1env_vs_2env": env0_err, "env0_anchor_max_err": anchor_err,
            "env1_rows_with_pose_a_after_reset": a_rows_after, "env1_max_err_to_pose_b_after_reset": b_err,
            "env1_rows_all_pose_a_before_reset": a_rows_before, "token_rows_off": tok_off,
            "hand_rows_off": hand_off, "env0_sweep_pelvis_z_max_dev_m": z}  # fmt: skip


def add_args(p):
    p.add_argument("--check", choices=("joint", "queue"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default="")
    return p


if __name__ == "__main__":
    if sys.argv[1] == "run":
        sys.argv.pop(1)
        from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser

        run(add_args(get_isaaclab_arena_cli_parser()).parse_known_args()[0])
    else:
        _, kind, *paths = sys.argv[1:]
        res = check_joint(*paths) if kind == "joint" else check_queue(paths[0])
        Path(paths[-1], "check.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        print("SMOKE PASS" if res["pass"] else "SMOKE FAIL")
