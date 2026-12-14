"""Real-G1 hold probe (user 12-14): does a held POSE token turn the planted robot in place?

Deploy sim (NVIDIA deploy in MuJoCo, docs/research/2026-12-03-g1-mink-table-safe-arm-motion.md): the planner's own
token held in POSE mode turned the standing robot +0.22 to +0.28 deg/s, our init-pose token -0.65 deg/s, feet planted.

Run on PC2 in the streamer's venv (numpy, pyzmq, msgpack; this file alone, no other module), the deploy running with --input-type zmq_manager, robot
standing, no table, operator at the e-stop:
  1. Enter (after the deploy printed "Init Done"): start control in PLANNER mode (skip with --no-start if the deploy
     is already in control);
  2. Enter (robot standing still): POSE mode on the planner's current token (g1_debug token_state, no jump), the
     measured Dex3 hands held; with --target T.npy a --blend-s linear blend to that 64-value token;
  3. hold --hold-s, 50 Hz, logging pelvis yaw (base_quat), legs, waist and the token echo;
  4. blend back to the planner token (--blend-s) and PLANNER mode. Ctrl-C at any time takes the same way back; a second
     Ctrl-C stops sending (the deploy holds the last token).
Prints the hold's yaw rate (least squares), total yaw change and the largest leg/waist change; --log writes an .npz.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import json
import math
import struct

import msgpack
import numpy as np
import zmq

# Self-contained (PC2 may run an older streamer checkout): the wire format of stream_backends.command_message /
# pose_message (HEADER_SIZE 1280, gear_sonic zmq_packed_message_subscriber.hpp), real-robot Dex3 right-hand order.
HEADER_SIZE = 1280


def _message(topic: str, fields: list[dict], payload: bytes, version: int) -> bytes:
    header = json.dumps({"v": version, "endian": "le", "count": 1, "fields": fields}, separators=(",", ":"))
    return topic.encode() + header.encode().ljust(HEADER_SIZE, b"\x00") + payload


def command_message(start: bool, planner: bool) -> bytes:
    fields = [{"name": n, "dtype": "u8", "shape": [1]} for n in ("start", "stop", "planner")]
    return _message("command", fields, struct.pack("BBB", start, not start, planner), version=1)


def pose_message(token, hands, frame_index: int) -> bytes:
    arrays = {
        "token_state": np.asarray(token, "<f4").reshape(1, 64),
        "frame_index": np.array([frame_index], "<i8"),
        "left_hand_joints": np.asarray(hands[:7], "<f4").reshape(1, 7),
        "right_hand_joints": np.asarray(hands[7:], "<f4").reshape(1, 7),
    }
    fields = [{"name": k, "dtype": "i64" if v.dtype.kind == "i" else "f32", "shape": list(v.shape)} for k, v in arrays.items()]
    return _message("pose", fields, b"".join(np.ascontiguousarray(v).tobytes() for v in arrays.values()), version=4)


def yaw_deg(q) -> float:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def ticks(n):
    start = time.monotonic()
    for i in range(n):
        yield i
        time.sleep(max(0.0, start + (i + 1) * 0.02 - time.monotonic()))


class StateSubscriber:
    """Latest g1_debug message (msgpack) of the deploy."""

    def __init__(self, ctx, host: str, port: int):
        self.sock = ctx.socket(zmq.SUB)
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "g1_debug")
        self.sock.setsockopt(zmq.CONFLATE, 1)
        self.sock.connect(f"tcp://{host}:{port}")
        self.msg, self.t = None, None

    def latest(self):
        try:
            raw = self.sock.recv(zmq.NOBLOCK)
            self.msg, self.t = msgpack.unpackb(raw[len("g1_debug") :], raw=False), time.monotonic()
        except zmq.Again:
            pass
        return self.msg

    def age(self) -> float:
        return float("inf") if self.t is None else time.monotonic() - self.t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deploy-host", default="localhost")
    p.add_argument("--action-port", type=int, default=5556)
    p.add_argument("--state-port", type=int, default=5557)
    p.add_argument("--hold-s", type=float, default=30.0)
    p.add_argument("--target", type=Path, help=".npy, 64 values: blend to this token and hold it (default: the planner's)")
    p.add_argument("--blend-s", type=float, default=5.0, help="blend time to and from --target")
    p.add_argument("--no-start", action="store_true", help="the deploy is already in control (PLANNER mode)")
    p.add_argument("--log", type=Path, help="per-tick .npz")
    a = p.parse_args()

    target = None
    if a.target:
        target = np.load(a.target).astype(np.float32).reshape(-1)
        if target.shape != (64,) or not np.isfinite(target).all():
            raise SystemExit(f"{a.target}: need 64 finite values")
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind(f"tcp://*:{a.action_port}")
    state = StateSubscriber(ctx, a.deploy_host, a.state_port)
    if not a.no_start:
        input("[probe] when the deploy has printed 'Init Done', press Enter to start control in PLANNER mode: ")
        time.sleep(0.5)  # let the deploy's SUB connect
        pub.send(command_message(start=True, planner=True))
    input("[probe] robot standing still in PLANNER mode, space clear: press Enter to take over in POSE mode: ")
    deadline = time.monotonic() + 3
    while (msg := state.latest()) is None or state.age() > 0.1:
        if time.monotonic() > deadline:
            raise SystemExit("[probe] no fresh g1_debug state")
        time.sleep(0.01)
    planner = np.asarray(msg.get("token_state", []), np.float32)
    if planner.shape != (64,):
        raise SystemExit("[probe] no 64D token_state from the deploy")
    hands = np.r_[np.asarray(msg["left_hand_q"], np.float32), np.asarray(msg["right_hand_q"], np.float32)]
    rows, frame, sent = [], [0], [planner]

    def send(token, phase):
        token = np.asarray(token, np.float32)
        pub.send(pose_message(token, hands, frame[0]))
        frame[0] += 1
        sent[0] = token
        m = state.latest()
        rows.append((time.time(), phase, yaw_deg(m["base_quat"]), np.asarray(m["body_q"], float)[:15],
                     float(np.abs(np.asarray(m.get("token_state", np.full(64, np.nan)), np.float32) - token).max()),
                     state.age()))  # fmt: skip

    def blend(a0, a1, phase):
        n = max(1, round(a.blend_s * 50))
        for i in ticks(n):
            send(a0 + (i + 1) / n * (a1 - a0), phase)

    hold = planner if target is None else target
    try:
        pub.send(command_message(start=True, planner=False))
        print("[probe] POSE mode on the planner token", flush=True)
        if target is not None:
            blend(planner, target, "blend in")
        print(f"[probe] holding {a.hold_s:g} s", flush=True)
        for _ in ticks(round(a.hold_s * 50)):
            send(hold, "hold")
    except KeyboardInterrupt:
        print("[probe] Ctrl-C: back to the planner token", flush=True)
    try:
        blend(sent[0], planner, "blend out")
        pub.send(command_message(start=True, planner=True))
        print("[probe] PLANNER mode (deploy left running)", flush=True)
    except KeyboardInterrupt:
        print("[probe] second Ctrl-C: stopped sending; the deploy holds the last token", flush=True)

    t = np.array([r[0] for r in rows])
    ph = np.array([r[1] for r in rows])
    yaw = np.degrees(np.unwrap(np.radians([r[2] for r in rows])))
    body = np.array([r[3] for r in rows])
    k = ph == "hold"
    if k.sum() > 50:
        rate = np.polyfit(t[k] - t[k][0], yaw[k], 1)[0]
        print(f"[probe] hold {t[k][-1] - t[k][0]:.1f} s: yaw rate {rate:+.3f} deg/s, change {yaw[k][-1] - yaw[k][0]:+.2f} deg, "
              f"legs moved max {np.abs(body[k][:, :12] - body[k][0, :12]).max():.3f} rad, waist {np.abs(body[k][:, 12:] - body[k][0, 12:]).max():.3f} rad, "
              f"token echo max {max(r[4] for r, kk in zip(rows, k) if kk):.1e}, state age max {max(r[5] for r, kk in zip(rows, k) if kk):.3f} s")  # fmt: skip
    print(f"[probe] whole run: yaw change {yaw[-1] - yaw[0]:+.2f} deg over {t[-1] - t[0]:.1f} s", flush=True)
    if a.log:
        np.savez(a.log, wall=t, phase=ph, yaw_deg=yaw, body_q15=body, echo=[r[4] for r in rows], age=[r[5] for r in rows],
                 planner_token=planner, hold_token=hold, hands=hands)  # fmt: skip
        print(f"[probe] log {a.log}", flush=True)


if __name__ == "__main__":
    main()
