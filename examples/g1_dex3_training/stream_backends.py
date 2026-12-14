"""Whole-body backends of sonic_policy_streamer.py: startup, one send per 50 Hz tick, and shutdown.

SonicBackend: SONIC tokens + Dex3 hands to NVIDIA's g1_deploy_onnx_ref (command and pose v4 messages).
DecoupledBackend: 31D joint targets (wbc_common.pack_joint_message) to decoupled_wbc_sim_host.py.

The streamer drives either one the same way:
    start()                 gates and mode switches, until the robot holds the rest pose
                            (SonicBackend: connect() once + take_over() per episode, for --trials sessions)
    wait_tick()             one tick on the rest pose while the first chunk is computed
    begin(chunk, joints)    lead-in from the rest pose to the first chunk (time base 0)
    set_chunk(chunk, joints, t0, blend_s, now)   a newly arrived chunk
    episode_tick(t_ep, k, chunk_t0)               one episode tick from the latest chunk
    finish()                (SonicBackend, operator runs: hold the last pose until Enter) blend out, then return /
                            hand back / stop
chunk is the 30 Hz token + hands chunk (None for decoupled), joints the 31D joint_ref chunk (None for sonic78).
record(token, hands, phase, t_ep, k, chunk_t0, joint_ref) is the streamer's per-tick log.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import json
import os
import select
import signal
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

try:
    from .arm_motion_planner import FIST_HANDS, PATH_FPS, Limits, RobotState, TableBox, Takeover, state_problems
    from .make_init_pose import load_init_pose
    from .sonic_targets import NOMINAL_BODY
    from .sonic_token_stream import ChunkResampler
    from .wbc_common import WAIST, pack_joint_message
except ImportError:
    from arm_motion_planner import FIST_HANDS, PATH_FPS, Limits, RobotState, TableBox, Takeover, state_problems
    from make_init_pose import load_init_pose
    from sonic_targets import NOMINAL_BODY
    from sonic_token_stream import ChunkResampler
    from wbc_common import WAIST, pack_joint_message

HEADER_SIZE = 1280  # gear_sonic zmq_planner_sender / zmq_packed_message_subscriber.hpp in our deploy image
# gear_sonic/utils/inference/initial_poses.py
LATENT_INITIAL_MOTION_TOKEN = np.array(
    [-0.0625, 0.0, -0.0625, -0.125, -0.1875, -0.0625, 0.1875, 0.25, 0.1875, -0.125, 0.0625, -0.0625, -0.25, -0.25,
     -0.3125, -0.0625, 0.0, -0.0625, -0.125, -0.1875, 0.0, -0.25, 0.0, -0.25, -0.0625, 0.0625, 0.125, -0.125,
     0.25, 0.1875, 0.25, -0.125, 0.125, 0.1875, -0.0625, 0.0, -0.1875, -0.1875, 0.25, 0.0, 0.0, -0.125,
     0.0625, 0.0, -0.0625, -0.0625, 0.1875, -0.0625, 0.0, 0.0625, 0.125, 0.0625, 0.125, 0.0625, 0.125, 0.0,
     0.125, 0.1875, 0.0, 0.0, 0.0625, 0.0625, 0.1875, 0.0625],
    dtype=np.float32,
)  # fmt: skip
TICK = 0.02

# Dataset (Unitree teleop) right-hand order is thumb 0-2, index 0-1, middle 0-1. NVIDIA's MuJoCo bridge maps Dex3
# slots in the XML's order, thumb, middle, index, like the left hand. --dex3-right-order swap converts both ways.
RIGHT_SWAP = np.array(
    [0, 1, 2, 5, 6, 3, 4]
)  # an involution: the same permutation converts in both directions
RIGHT_ORDER = np.arange(7)

# --plan-server (plan mode): spec 2026-12-03-g1-mink-table-safe-arm-motion-design.md, "Execution contract"
PLAN_BLEND_TICKS = 25  # 0.5 s linear token blend into a path, hands held: closed_loop_gate.start (BLEND_S)
PLAN_CHANGE_RAD = 0.05  # on arrival: a body or hand joint moved this much since the request -> plan again
PLAN_CHANGE_TILT_DEG = 1.0
PLAN_TRIES = 3  # plans per operator gate while the robot keeps moving
PLAN_GATE_DIR_GATES = 3  # R2: --gate-dir runs (no operator) pass this many refusal gates, then RuntimeError
AT_STANCE_RAD = 0.1  # descend(): every measured arm joint this close to the stance arms = already at the stance
HANDS_SETTLE_TICKS = 100  # <= 2 s for the measured hands to reach the end of a hand path
# zmq_manager.hpp:687-700 turns the teleop encoder on only on a rising edge of "VR 3-point present": after a POSE ->
# PLANNER switch, this many planner messages go without VR (Tips bridge sim, 12-11: 5 ticks were too few)
VR_REARM_TICKS = 15
# plan-mode take-over (user 12-11): the measured hands are settled when no joint changes this much over the window
TAKEOVER_SETTLE_RAD, TAKEOVER_SETTLE_TICKS, TAKEOVER_MAX_TICKS = 0.01, 25, 150  # 0.5 s window, at most 3 s
DEBUG_CUT_TICKS = 25
FORCED_EXIT = (
    "[streamer] forced exit: streamer stopped sending; what the deploy does next needs a separate check"
)


# ---------------------------------------------------------------- deploy wire format
def _message(topic: str, fields: list[dict], payload: bytes, version: int) -> bytes:
    header = json.dumps({"v": version, "endian": "le", "count": 1, "fields": fields}, separators=(",", ":"))
    if len(header) > HEADER_SIZE:
        raise ValueError("header too large")
    return topic.encode() + header.encode().ljust(HEADER_SIZE, b"\x00") + payload


def command_message(start: bool, planner: bool) -> bytes:
    fields = [{"name": n, "dtype": "u8", "shape": [1]} for n in ("start", "stop", "planner")]
    return _message("command", fields, struct.pack("BBB", start, not start, planner), version=1)


def planner_message(hands: np.ndarray, vr_pos=None, vr_quat=None) -> bytes:
    """'planner' topic as gear_sonic build_planner_message (version 1): idle (mode 0), no movement, facing +x, default
    speed and height, the Dex3 hands, and the VR 3-point target when given (9 positions, 12 quaternions wxyz, pelvis
    frame)."""
    arrays = [
        ("mode", np.array([0], "<i4")),
        ("movement", np.zeros(3, "<f4")),
        ("facing", np.array([1, 0, 0], "<f4")),
        ("speed", np.array([-1], "<f4")),
        ("height", np.array([-1], "<f4")),
        ("left_hand_joints", np.asarray(hands[:7], "<f4")),
        ("right_hand_joints", np.asarray(hands[7:], "<f4")[RIGHT_ORDER]),
    ]
    if vr_pos is not None:
        arrays += [("vr_position", np.asarray(vr_pos, "<f4")), ("vr_orientation", np.asarray(vr_quat, "<f4"))]
    fields = [{"name": n, "dtype": "i32" if v.dtype.kind == "i" else "f32", "shape": [len(v)]} for n, v in arrays]
    return _message("planner", fields, b"".join(v.tobytes() for _, v in arrays), version=1)


def pose_message(token: np.ndarray, hands: np.ndarray, frame_index: int) -> bytes:
    arrays = {
        "token_state": np.asarray(token, "<f4").reshape(1, 64),
        "frame_index": np.array([frame_index], "<i8"),
        "left_hand_joints": np.asarray(hands[:7], "<f4").reshape(1, 7),
        "right_hand_joints": np.asarray(hands[7:], "<f4")[RIGHT_ORDER].reshape(1, 7),
    }
    fields = [
        {"name": k, "dtype": "i64" if v.dtype.kind == "i" else "f32", "shape": list(v.shape)}
        for k, v in arrays.items()
    ]
    return _message(
        "pose", fields, b"".join(np.ascontiguousarray(v).tobytes() for v in arrays.values()), version=4
    )


# ---------------------------------------------------------------- robot state, timing, operator gates
def observation_state(msg: dict) -> np.ndarray:
    """28D joint28 state: arms (motor indices 15..28) + left Dex3 7 + right Dex3 7, as in the datasets."""
    body = np.asarray(msg["body_q"], np.float32)
    if body.shape != (29,):
        raise ValueError(f"expected 29 body joints, got {body.shape}")
    left, right = (np.asarray(msg[k], np.float32) for k in ("left_hand_q", "right_hand_q"))
    if left.shape != (7,) or right.shape != (7,):
        raise ValueError(f"expected 7 joints per Dex3 hand, got {left.shape} and {right.shape}")
    return np.concatenate([body[15:29], left, right[RIGHT_ORDER]]).astype(np.float32)


# Dex3 hand_q -> the robot model's joint order (index 0/1, middle 0/1, thumb 0/1/2) for both hands: what NVIDIA's data
# exporter stores (robot_model.get_configuration_from_actuated_joints, checked on marker values 2026-10-21).
OFFICIAL_HAND_ORDER = np.array([3, 4, 5, 6, 0, 1, 2])


def sonic46_state(msg: dict) -> np.ndarray:
    """46D state of the official GR00T UNITREE_G1_SONIC config (gr00t_official_server.py), in its key order: left and
    right leg 6+6, waist 3, left and right arm 7+7, left and right hand 7+7, projected gravity 3 (world [0, 0, -1] in the
    pelvis frame from the IMU base_quat w, x, y, z, as gear_sonic compute_projected_gravity)."""
    body = np.asarray(msg["body_q"], np.float64)
    left, right = (
        np.asarray(msg[k], np.float64)[OFFICIAL_HAND_ORDER] for k in ("left_hand_q", "right_hand_q")
    )
    quat = np.asarray(msg["base_quat"], np.float64)
    w, x, y, z = quat / np.linalg.norm(quat)
    gravity = [2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1]
    return np.concatenate([body[0:29], left, right, gravity]).astype(np.float32)


def say(text: str) -> None:
    """print() that cannot raise: a closed log pipe (tee gone) must not stop a blend out or handback."""
    with contextlib.suppress(OSError, ValueError):
        print(text, flush=True)


def token_echo_err(msg: dict | None, recent) -> float:
    """Smallest max-abs difference between the deploy's g1_debug token_state and a recently sent token. In POSE mode
    the deploy copies each received token into token_state; a deploy fed by another command source (or still in
    planner mode) reports other tokens. inf without a 64D token_state or sent tokens."""
    echo = np.asarray((msg or {}).get("token_state", []), np.float32)
    if echo.shape != (64,) or not recent:
        return float("inf")
    return float(np.abs(np.asarray(recent) - echo).max(axis=1).min())


def measured_ref(msg: dict, action_space: str) -> np.ndarray:
    """31D joint_ref of the measured pose (arms, hands, waist); 28D runs get the nominal waist (backend C's
    lower_body waist location ignores it)."""
    ref = np.r_[observation_state(msg), np.asarray(msg["body_q"], np.float32)[12:15]].astype(np.float32)
    if action_space != "joint31":
        ref[WAIST] = NOMINAL_BODY[12:15]
    return ref


def max_arm_speed(
    wall0: float, state0: np.ndarray, wall1: float, state1: np.ndarray
) -> tuple[int, float] | None:
    """(arm joint, rad/s) of the fastest of the 14 arm joints between two measured states; None if no time passed.
    Timed by the wall clock of the ticks, not t_ep: the 1 s blend in is logged at t_ep 0 (G1 run48: 3 ticks of
    blend-in motion over 20 ms of t_ep read 9.5 rad/s for a true 2.4 rad/s)."""
    if wall1 <= wall0:
        return None
    speed = np.abs(np.asarray(state1[:14]) - np.asarray(state0[:14])) / (wall1 - wall0)
    j = int(np.argmax(speed))
    return j, float(speed[j])


def ticks(n):
    """Yield 0..n-1 on a 50 Hz grid that starts now (late ticks are caught up by not sleeping)."""
    start = time.monotonic()
    for i in range(n):
        yield i
        time.sleep(max(0.0, start + (i + 1) * TICK - time.monotonic()))


def wait_state(state) -> None:
    deadline = time.monotonic() + 10  # the deploy / C host publishes g1_debug once control runs
    while state.latest() is None:
        if time.monotonic() > deadline:
            raise RuntimeError("no g1_debug robot state within 10 s")
        time.sleep(0.05)


GATE_PROMPTS = {
    "deploy_ready": "when the deploy has printed 'Init Done', press Enter to start control in PLANNER mode",
    "settled": "move the robot into position at the table (planner mode), then press Enter to start the episode",
    "ready": "the robot holds the ready pose (hand over the table): place the bottle, then press Enter to start",
}


def gate(name: str, gate_dir: Path | None, prefix: str = "", consume: bool = False) -> None:
    """Wait for the operator (Enter) or, with gate_dir, for the flag file `name` (deleted once seen if consume:
    per-trial gates such as settled.3 are written again for every trial)."""
    if gate_dir is None:
        input(f"[streamer] {prefix}{GATE_PROMPTS.get(name.split('.')[0], name)}: ")
        return
    path = gate_dir / name
    print(f"[streamer] waiting for {path}", flush=True)
    while not path.exists():
        time.sleep(0.05)
    if consume:
        path.unlink()


def enter_pressed(pending: bytearray) -> bool | None:
    """Non-blocking poll, once per tick: True once a whole line (Enter) has arrived, None if stdin cannot deliver one
    (EOF, closed or not selectable). Reads only the bytes already there (os.read, not readline(), which waits for a
    newline and stalls the 50 Hz stream) and keeps a partial line in `pending`: a line cut off by EOF is no Enter."""
    try:
        fd = sys.stdin.fileno()
        if not select.select([fd], [], [], 0)[0]:
            return False
        data = os.read(fd, 4096)
    except (OSError, ValueError):
        return None
    if not data:
        return None
    pending += data
    return b"\n" in pending


def flush_stdin() -> None:
    """Drop Enters typed earlier (a double Enter at the operator stop must not pass the next prompt at once)."""
    with contextlib.suppress(OSError, ValueError, ImportError):
        if sys.stdin.isatty():
            import termios

            termios.tcflush(sys.stdin, termios.TCIFLUSH)


def parse_table(text: str) -> TableBox:
    """--table NEAR_X,TOP_Z[,Y,WIDTH,DEPTH]: the table box in metres in the take-over frame."""
    vals = [float(v) for v in text.split(",")]
    if not 2 <= len(vals) <= 5:
        raise ValueError("--table needs NEAR_X,TOP_Z[,Y,WIDTH,DEPTH] (metres)")
    return TableBox(*vals)


def _up(quat) -> np.ndarray:
    """World up in the pelvis frame, from base_quat w, x, y, z."""
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def plan_state_changed(s0: RobotState, s1: RobotState) -> bool:
    """Arrival re-check against the request's state (not the previous message: a slow sag adds up): any body joint
    (legs, waist, arms) or measured hand joint by more than 0.05 rad, or the gravity direction by more than 1 deg."""
    joints = max(np.abs(s1.body_q - s0.body_q).max(), np.abs(s1.hands_meas - s0.hands_meas).max())
    tilt = np.degrees(np.arccos(np.clip(_up(s0.base_quat) @ _up(s1.base_quat), -1.0, 1.0)))
    return bool(joints > PLAN_CHANGE_RAD or tilt > PLAN_CHANGE_TILT_DEG)


def load_ready(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """--ready-pose .npz from make_ready_pose.py: the recorded SONIC token (64) and Dex3 hand targets (14) of a ready
    pose, hand over the table (the 10-19 handover recordings return there between attempts)."""
    z = np.load(path)
    token, hands = z["token"].astype(np.float32), z["hands"].astype(np.float32)
    if token.shape != (64,) or hands.shape != (14,):
        raise ValueError(f"{path}: expected token (64,) and hands (14,), got {token.shape} and {hands.shape}")
    return token, hands


def load_ready_path(path: Path) -> dict | None:
    """The optional raise / lower paths of a --ready-pose .npz (make_ready_pose.py --raise-episode), 50 Hz rows:
    raise_tokens/raise_hands (recorded, played forward) and lower_tokens/lower_hands (the reversed joint path,
    re-encoded). None for a pose-only file."""
    z = np.load(path)
    keys = ("raise_tokens", "raise_hands", "lower_tokens", "lower_hands")
    if not all(k in z for k in keys):
        return None
    out = {k: z[k].astype(np.float32) for k in keys}
    for k in ("raise", "lower"):
        t, h = out[f"{k}_tokens"], out[f"{k}_hands"]
        if t.ndim != 2 or t.shape[1] != 64 or h.shape != (len(t), 14) or len(t) < 2:
            raise ValueError(f"{path}: bad {k} path, tokens {t.shape}, hands {h.shape}")
    return out


def load_startup(path: Path) -> dict:
    """--startup-tokens .npz from sonic_table_startup.py plan: tokens/hands (and rev_*) arrays and the path's fps."""
    z = np.load(path)
    startup = {k: z[k].astype(np.float32) for k in ("tokens", "hands", "rev_tokens", "rev_hands") if k in z}
    startup["fps"] = float(json.loads(str(z["meta"]))["fps"])
    return startup


# ---------------------------------------------------------------- backends
class SonicBackend:
    """Token source for NVIDIA's deploy. Start: PLANNER mode -> POSE mode with the planner's current token ->
    --handoff-blend-s blend to the rest token (NVIDIA's standing token, the table path's end, or the planner token
    itself with --start planner). Episode: ChunkResampler.token_at(t), the 30 Hz chunk interpolated to 50 Hz.
    End: hold the last token and hands until the operator presses Enter (not with --gate-dir), 1 s blend back to the
    rest token, hold (or the table path reversed), then hand back to the planner or stop.
    For joint action spaces it also logs the 50 Hz joint_ref from the joint chunk (not sent)."""

    def __init__(self, a, pub, state, record, fps: float, startup: dict | None):
        self.a, self.pub, self.state, self.record, self.startup = a, pub, state, record, startup
        self.rest_token = LATENT_INITIAL_MOTION_TOKEN if startup is None else startup["tokens"][-1]
        self.rest_hands = np.zeros(14, np.float32) if startup is None else startup["hands"][-1]
        self.zero_h = np.zeros(14, np.float32)
        self.resampler = ChunkResampler(fps)
        self.jres = ChunkResampler(fps) if a.action_space != "sonic78" else None  # 50 Hz joint_ref
        self.planner = None  # the planner's token at the POSE switch (gradual handoff only)
        self.frame, self.last_sent, self.last_hands, self.slewed = 0, None, None, 0
        self.pose = False  # POSE mode commanded and not yet handed back: an error must still call finish()
        self.recent = deque(maxlen=25)  # tokens sent in the last 0.5 s: the deploy's echo lags by a few ticks
        # --ready-pose: --trials sessions wait between trials at this pose (hand over the table) instead of handing back
        ready = getattr(a, "ready_pose", None)
        self.ready = load_ready(Path(ready)) if ready else None
        self.ready_path = load_ready_path(Path(ready)) if ready else None
        self.at_ready = False
        self.stance: tuple[np.ndarray, np.ndarray] | None = (
            None  # the take-over rest pose, for the session end
        )
        # --plan-server: every arm and hand move after the POSE switch is planned, verified and sim-gated by
        # arm_motion_service; init = (arms, hands) of --init-pose, the pose between trials
        init_pose = getattr(a, "init_pose", None)
        self.init = load_init_pose(init_pose) if init_pose else None
        self.takeover: Takeover | None = None  # legs and yaw measured at the POSE switch (the table frame)
        self.stance_arms: np.ndarray | None = None  # arms measured at the POSE switch: the descent goal
        # plan request ids over the whole process (a fresh client per request)
        self.request_ids = itertools.count(1)
        cut = getattr(a, "debug_cut", None)
        self.cut = cut.rsplit(":", 1) if cut else None  # --debug-cut PHASE:MODE (sims)
        self.cut_phase, self.cut_n, self.cut_done = None, 0, False

    def send(self, token, hands, phase, t_ep=-1.0, k=-1, chunk_t0=np.nan, joint_ref=None):
        if self.cut_done:  # --debug-cut drop: the process stays alive and sends nothing
            while True:
                time.sleep(3600)
        token = np.asarray(token, np.float32)
        step_max = self.a.max_token_step
        if step_max > 0 and self.last_sent is not None:  # slew limit on every phase
            step = token - self.last_sent
            if np.abs(step).max() > step_max:
                token = self.last_sent + np.clip(step, -step_max, step_max)
                self.slewed += 1
        self.last_sent, self.last_hands = token, hands
        self.recent.append(token)
        self.pub.send(pose_message(token, hands, self.frame))
        self.frame += 1
        self.record(token, hands, phase, t_ep, k, chunk_t0, joint_ref)
        self._count_cut(phase)

    def _count_cut(self, phase: str):
        """--debug-cut: count consecutive ticks of a phase (holding() thread ticks count as "holding")."""
        if self.cut is None:
            return
        self.cut_n = self.cut_n + 1 if phase == self.cut_phase else 1
        self.cut_phase = phase
        if phase == self.cut[0] and self.cut_n == DEBUG_CUT_TICKS:
            self._debug_cut(self.cut[1])

    def _debug_cut(self, mode: str):
        """--debug-cut (sims only): cut the stream like a crash (kill), a clean exit (exit) or a dead link (drop).
        From the holding() thread (R29): exit = os._exit(0) after closing the PUB (SystemExit would end only that
        thread); drop = that thread stops and the main thread sleeps at its next send."""
        say(f"[streamer] debug cut: {mode} after {DEBUG_CUT_TICKS} ticks of {self.cut[0]!r}")
        if mode == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
            return  # only reached with a patched os.kill (tests)
        self.pose = False  # nothing more is sent: no cleanup either
        self.pub.close()
        self.pub = _NoPub()  # direct command sends after the cut go nowhere
        self.cut_done = True
        in_main = threading.current_thread() is threading.main_thread()
        if mode == "exit":
            if not in_main:
                with contextlib.suppress(OSError, ValueError):
                    sys.stdout.flush()
                os._exit(0)
                return  # only reached with a patched os._exit (tests)
            with contextlib.suppress(AttributeError):
                self.state.sock.close()
            raise SystemExit(0)
        if in_main:  # drop
            while True:
                time.sleep(3600)

    def _play(self, toks, hands, phase):
        """A 30 Hz table path (startup or its reverse), look-ahead interpolated to 50 Hz."""
        fps = self.startup["fps"]
        for i in ticks(int((len(toks) - 1) / fps * 50)):
            x = i * TICK * fps
            j, f = int(x), x - int(x)
            self.send(toks[j] + f * (toks[j + 1] - toks[j]), hands[j] + f * (hands[j + 1] - hands[j]), phase)

    def start(self):
        self.connect()
        self.take_over()

    def connect(self):
        """Once per process: start control in PLANNER mode."""
        gate("deploy_ready", self.a.gate_dir)
        time.sleep(0.5)  # let the deploy's SUB connect to our PUB before the first command
        self.pub.send(command_message(start=True, planner=True))
        print("[streamer] command: start control, PLANNER mode", flush=True)

    def take_over(self, trial: int | None = None, n_trials: int | None = None):
        """Per episode: wait until the operator has the robot in position (planner mode), then hand over to POSE
        mode. --trials sessions repeat this after each finish() --end planner hand-back."""
        a, startup = self.a, self.startup
        self.last_sent = None  # no slew limit against the previous trial's last token
        if trial is None:
            gate("settled", a.gate_dir)
        else:
            gate(f"settled.{trial}", a.gate_dir, f"trial {trial + 1}/{n_trials}: ", consume=True)
        wait_state(self.state)
        if (
            a.handoff_blend_s > 0
        ):  # gradual: start POSE mode from the planner's current token (g1_debug token_state)
            planner = np.asarray(self.state.latest().get("token_state", []), np.float32)
            if planner.shape != (64,):
                raise RuntimeError("no 64D token_state from the deploy for the gradual handoff")
            self.planner = planner
            if self.init is not None:  # plan mode: hold the hands where they are; a hand path opens them
                self._hold_until_hands_settle(planner)
            else:
                for _ in ticks(50):
                    self.send(planner, self.zero_h, "planner token")
            if self.init is not None:  # the take-over frame, measured at the POSE switch (never nominal)
                msg = self.state.latest()
                if self.state.age() > Limits.max_age_s:
                    raise RuntimeError(f"robot state {self.state.age():.2f} s old at the take-over")
                self.takeover = Takeover.from_msg(msg)
                self.stance_arms = np.array(msg["body_q"], float)[15:29]
            self.pub.send(command_message(start=True, planner=False))
            self.pose = True
            n = int(a.handoff_blend_s * 50)
            # table startup: switch into the table-safe arm path instead of NVIDIA's standing token, whose hands rise
            # to ~0.8 m, 0.3 m forward (into an 80 cm table)
            target = LATENT_INITIAL_MOTION_TOKEN if startup is None else startup["tokens"][0]
            if a.start == "planner" or self.init is not None:  # rest on the planner stance itself (no jump)
                self.rest_token, n = planner.copy(), 0
            for i in ticks(n):
                w = (i + 1) / n
                self.send((1 - w) * planner + w * target, self.zero_h, "handoff blend")
            if startup is not None:
                self._play(startup["tokens"], startup["hands"], "table startup")
        else:
            for _ in ticks(50):  # latent initial token, then POSE mode
                self.send(LATENT_INITIAL_MOTION_TOKEN, self.zero_h, "initial")
            self.pub.send(command_message(start=True, planner=False))
            self.pose = True
        self.stance = (self.rest_token.copy(), self.rest_hands.copy())
        print("[streamer] command: POSE mode (streamed tokens)", flush=True)
        if self.init is not None:
            self.to_init("startup")

    def _hold_until_hands_settle(self, planner):
        """Plan-mode take-over (user 12-11): send the planner token with the hands measured at the start for at least
        1 s, until no measured hand joint changes TAKEOVER_SETTLE_RAD or more over the last 0.5 s, at most 3 s. Settled:
        the last tick sends the settled hands, which become the held command (rest_hands). Not settled after 3 s:
        RuntimeError before the POSE switch, so the deploy keeps the robot in PLANNER mode."""
        seen = deque(maxlen=TAKEOVER_SETTLE_TICKS + 1)
        for i in ticks(TAKEOVER_MAX_TICKS):
            seen.append(observation_state(self.state.latest())[14:].copy())
            if i == 0:
                self.rest_hands = seen[0]
            settled = i >= 49 and len(seen) == seen.maxlen and np.ptp(seen, axis=0).max() < TAKEOVER_SETTLE_RAD
            if settled:
                self.rest_hands = seen[-1]
            self.send(planner, self.rest_hands, "planner token")
            if settled:
                return
        raise RuntimeError(
            f"hands not settled at the take-over: a joint moved {np.ptp(seen, axis=0).max():.3f} rad over the last 0.5 s"
            f" after {TAKEOVER_MAX_TICKS / 50:.0f} s (max {TAKEOVER_SETTLE_RAD} rad); still in PLANNER mode"
        )

    def wait_tick(self):
        self.send(self.rest_token, self.rest_hands, "wait first chunk")

    def begin(self, chunk, joints):
        self.resampler.set_chunk(chunk, t0=0.0)
        if self.jres is not None:
            self.jres.set_chunk(joints, t0=0.0)
        for i in ticks(
            50
        ):  # 1 s ease-in from the rest pose (standing token or table startup end) to the first chunk
            w = (i + 1) / 50
            self.send(
                (1 - w) * self.rest_token + w * chunk[0, :64],
                (1 - w) * self.rest_hands + w * chunk[0, 64:],
                "blend in",
                0.0,
                0,
            )

    def set_chunk(self, chunk, joints, t0, blend_s, now):
        anchor_s = getattr(self.a, "chunk_anchor_s", 0.0) or 0.0
        # anchor only the 64 token dims (the hands are absolute joint targets with no slew limit) and from the token
        # actually sent, which the slew limit in send() can hold behind the resampler's output
        self.resampler.set_chunk(
            chunk, t0=t0, blend_s=blend_s, now=now, anchor_s=anchor_s, anchor_dims=64, current=self.last_sent
        )
        if joints is not None:
            self.jres.set_chunk(joints, t0=t0, blend_s=blend_s, now=now)

    def episode_tick(self, t_ep, k, chunk_t0):
        out = self.resampler.token_at(t_ep)
        joint_ref = None if self.jres is None else self.jres.token_at(t_ep)
        self.send(out[:64], out[64:], "episode", t_ep, k, chunk_t0, joint_ref=joint_ref)

    def _blend_to(self, token, hands, phase, n=50):
        last_token, last_hands = self.last_sent, self.last_hands
        for i in ticks(n):
            w = (i + 1) / n
            self.send((1 - w) * last_token + w * token, (1 - w) * last_hands + w * hands, phase)

    def _play50(self, tokens, hands, phase):
        """A 50 Hz path (one row per tick: the recordings' rate)."""
        for i in ticks(len(tokens)):
            self.send(tokens[i], hands[i], phase)

    def go_ready(self):
        """--ready-pose: 1 s blend from the current command to the ready pose, which then is the rest pose (the next
        trial's hold and blend in start there)."""
        token, hands = self.ready
        last_token, last_hands = self.last_sent, self.last_hands
        for i in ticks(50):
            w = (i + 1) / 50
            self.send((1 - w) * last_token + w * token, (1 - w) * last_hands + w * hands, "to ready")
        self.rest_token, self.rest_hands, self.at_ready = token, hands, True

    @contextlib.contextmanager
    def holding(self):
        """Keep streaming the last command at 50 Hz from a thread while the main thread blocks on the operator (the
        verdict prompt, the next trial's start): POSE mode needs a token every 20 ms. Not recorded (the trial log is
        being written meanwhile); the main thread sends nothing until it ends."""
        stop = threading.Event()
        token, hands = self.last_sent, self.last_hands

        def run():
            for _ in ticks(10**9):
                if stop.is_set() or self.cut_done:
                    return
                self.pub.send(pose_message(token, hands, self.frame))
                self.frame += 1
                self._count_cut("holding")

        thread = threading.Thread(target=run, daemon=True)
        try:
            thread.start()
            yield
        finally:
            stop.set()
            interrupted = False
            while (
                thread.is_alive()
            ):  # a Ctrl-C here must never leave this thread sending beside the main thread
                try:
                    thread.join()
                except KeyboardInterrupt:
                    interrupted = True
            if interrupted:
                raise KeyboardInterrupt

    def hold_for_operator(self, prompt: str | None = None) -> bool:
        """Keep streaming the last token and hands (hands stay closed on a held bottle) until the operator has cleared
        the space and pressed Enter: the blend back to the rest pose sweeps the raised arm down (G1: into the box on
        the table). Without usable stdin, hold until Ctrl-C. --gate-dir runs (sims) do not stop here.
        Returns True for Enter (or a gate-dir run) and False for Ctrl-C: a cancel is no clearance confirmation, so
        callers that would move into the box space (raise or go to the ready pose) must not move on it (PR #48)."""
        if self.a.gate_dir is not None:
            return True
        token, hands = self.last_sent, self.last_hands
        flush_stdin()
        say(
            prompt
            or "[streamer] holding the current pose: clear the space (move the box / take the bottle), then press "
            "Enter to return to the initial pose"
        )
        usable, pending = True, bytearray()
        try:
            for _ in ticks(10**9):
                self.send(token, hands, "hold for operator")
                if usable:
                    pressed = enter_pressed(pending)
                    if pressed:
                        return True
                    if pressed is None:
                        usable = False
                        say("[streamer] stdin unusable: holding the current pose until Ctrl-C")
        except KeyboardInterrupt:
            say("[streamer] Ctrl-C")
        return False

    def raise_to_ready(self, prompt: str):
        """--ready-pose session start: hold until Enter, then raise to the ready pose. Ctrl-C does not raise the arm: it
        raises KeyboardInterrupt into the session cleanup (hold, then stance and planner mode)."""
        if not self.hold_for_operator(prompt):
            raise KeyboardInterrupt
        if (
            self.ready_path is not None
        ):  # along the recorded raise (it cleared the box), not straight to the pose
            path = self.ready_path
            self._blend_to(path["raise_tokens"][0], path["raise_hands"][0], "to raise start")
            self._play50(path["raise_tokens"], path["raise_hands"], "raise")
        self.go_ready()

    def finish(self, to_ready: bool = False):
        """End of an episode. to_ready (--ready-pose, all but the last trial): hold, then go to the ready pose and stay
        in POSE mode. Otherwise (and at the session end): hold, back to the take-over rest pose, hand back."""
        startup = self.startup
        say(f"[streamer] token slew limit active on {self.slewed} ticks so far")
        if self.init is not None:  # plan mode: planned, verified motions only (never the moves below)
            if not to_ready:
                self.descend()
            elif self.hold_for_operator(
                "[streamer] holding the current pose: clear the space, then press Enter to open the hands and "
                "return to the initial pose (Ctrl-C = stop)"
            ):
                self.to_init("return")
            else:
                raise KeyboardInterrupt  # the session cleanup (descend) starts at its own operator gate
            return
        if to_ready and self.ready is not None:
            if not self.hold_for_operator(
                "[streamer] holding the current pose: press Enter to move to the ready pose (hand over the table)"
            ):
                raise KeyboardInterrupt  # cancelled: the session cleanup holds again, then stance + planner
            self.go_ready()
            return
        lower = None
        if self.at_ready and self.stance is not None:  # session end: from the ready pose down to the stance
            self.rest_token, self.rest_hands = self.stance
            self.at_ready = False
            lower = self.ready_path
        rest_token, rest_hands = self.rest_token, self.rest_hands
        if not self.hold_for_operator():
            say("[streamer] returning to the initial pose")
        if (
            lower is not None
        ):  # retrace the recorded raise downward (re-encoded reverse), then blend to the stance
            self._blend_to(lower["lower_tokens"][0], lower["lower_hands"][0], "to lower start")
            self._play50(lower["lower_tokens"], lower["lower_hands"], "lower")
        last_token, last_hands = self.last_sent, self.last_hands
        for i in ticks(
            50
        ):  # 1 s blend back to the rest pose, 2 s hold, stop (at the table: hands stay above it)
            w = (i + 1) / 50
            self.send(
                (1 - w) * last_token + w * rest_token, (1 - w) * last_hands + w * rest_hands, "blend out"
            )
        if (
            startup is not None and "rev_tokens" in startup
        ):  # at the table: back to the stance on the path, reversed
            for _ in ticks(25):
                self.send(rest_token, rest_hands, "hold rest")
            toks, hands = startup["rev_tokens"], startup["rev_hands"]
            self._play(toks, hands, "table shutdown")
            for _ in ticks(50):
                self.send(toks[-1], hands[-1], "hold stance")
        else:
            for _ in ticks(100):
                self.send(rest_token, rest_hands, "hold rest")
        self._hand_back()

    def _hand_back(self):
        a = self.a
        if a.end == "planner" and self.planner is not None:
            # hand back to the planner the way we took over: blend to the planner token recorded at the start, then
            # switch to planner mode and leave the deploy running (the operator stops it)
            held, held_h = self.last_sent, self.last_hands
            n = int(a.handoff_blend_s * 50)
            for i in ticks(n):
                w = (i + 1) / n
                self.send((1 - w) * held + w * self.planner, (1 - w) * held_h, "handback blend")
            self.pub.send(command_message(start=True, planner=True))
            say("[streamer] command: PLANNER mode (deploy left running)")
        else:
            self.pub.send(command_message(start=False, planner=False))
            say("[streamer] command: stop")
        self.pose = False

    # ---------------------------------------------------------------- --plan-server: verified motions only
    # Sender rule: the main thread sends tick by tick, except inside holding() (entered only around a plan RPC), where
    # only its thread sends the command last sent at entry.
    def make_client(self):
        """A fresh PlanClient (40 s timeout) per request, used only by that request's worker thread (not thread-safe); the
        request_id comes from the backend's counter (request_ids), so ids stay unique across clients.
        Imported here: zmq + msgpack, plan mode only."""
        try:
            from .arm_motion_service import PlanClient
        except ImportError:
            from arm_motion_service import PlanClient
        return PlanClient(self.a.plan_server)

    def _measured(self) -> tuple[RobotState | None, list[str]]:
        """The newest g1_debug state (age on our monotonic clock, measured hands in command order, the held hand
        command) and its problems (state_problems: age, tilt, waist, legs, moved since take-over, hands settled)."""
        msg = self.state.latest()
        if msg is None:
            return None, ["no robot state"]
        try:
            st = RobotState(
                np.array(msg["body_q"], float),
                observation_state(msg)[14:],
                np.array(self.last_hands, float),
                np.array(msg["base_quat"], float),
                self.state.age(),
            )
        except (KeyError, TypeError, ValueError) as e:
            return None, [f"bad state: {e!r}"]
        return st, state_problems(st, Limits(), self.takeover)

    def _rpc(self, req: dict):
        """The plan RPC on a worker thread with its own client, while holding() streams the held command. Returns the
        reply, None (timeout) or the worker's exception. Ctrl-C while waiting propagates after holding() has ended;
        the abandoned worker times out on its own socket."""
        box = {}

        def work():
            client = None
            try:
                client = self.make_client()
                box["rep"] = client.plan(**req)
            except Exception as e:  # noqa: BLE001 - reported at the operator gate
                box["rep"] = e
            finally:
                if client is not None:
                    client._close()

        worker = threading.Thread(target=work, daemon=True)
        with self.holding():
            worker.start()
            while worker.is_alive():
                worker.join(0.05)
        return box.get("rep")

    def _try_plan(self, kind: str, goal: np.ndarray) -> str | None:
        """Steps 1-5 of plan_motion. None once a verified motion has played, else the reason for the operator gate."""
        for _ in range(PLAN_TRIES):
            snap, problems = self._measured()
            if problems:
                return "; ".join(problems)
            rep = self._rpc(
                {
                    "request_id": next(self.request_ids),
                    "kind": kind,
                    "state": {
                        k: getattr(snap, k)
                        for k in ("body_q", "hands_meas", "hands_cmd", "base_quat", "age_s")
                    },
                    "goal": goal,
                    "table": dataclasses.asdict(self.a.table),
                    "takeover": {"legs": self.takeover.legs, "yaw": self.takeover.yaw},
                    "limits": dataclasses.asdict(Limits()),
                    "held_token": self.last_sent,
                }
            )
            if rep is None:
                return "no reply from the plan service within the timeout"
            if not isinstance(rep, dict):
                return f"plan RPC failed: {rep!r}"
            if not rep.get("ok"):
                return f"plan refused: {rep.get('reason')}"
            stats = rep.get("stats")
            if not (
                isinstance(stats, dict) and stats.get("gated") is True
            ):  # R25: only closed-loop gated replies
                return "reply not gated by the closed-loop simulation"
            now, problems = self._measured()
            if problems:
                return "on arrival: " + "; ".join(problems)
            if plan_state_changed(snap, now):
                say(f"[streamer] {kind}: the robot moved while the plan was made: planning again")
                continue
            return self._play_reply(kind, rep)
        return f"the robot kept moving while planning ({PLAN_TRIES} plans)"

    def _play_reply(self, kind: str, rep: dict) -> str | None:
        """Play a gated reply as closed_loop_gate simulated it: a 0.5 s linear blend from the held token to the first
        row with the hands held, then the 30 Hz rows at 50 Hz (its look-ahead loop) ending on the last row. A hand path
        plays the held token with the hand rows, then waits <= 2 s for the measured hands."""
        try:
            hands, fps = np.asarray(rep["hands"], np.float32), float(rep["fps"])
            tokens = (
                np.repeat(self.last_sent[None], len(hands), 0)
                if kind == "hands"
                else np.asarray(rep["tokens"], np.float32)
            )
            if not (
                hands.ndim == 2
                and hands.shape[1] == 14
                and len(hands) >= 2
                and tokens.shape == (len(hands), 64)
            ) or not (np.isfinite(hands).all() and np.isfinite(tokens).all() and fps == PATH_FPS):
                raise ValueError(f"tokens {tokens.shape}, hands {hands.shape}, fps {fps} (need {PATH_FPS})")
        except (KeyError, TypeError, ValueError) as e:
            return f"bad reply: {e}"
        self._blend_to(tokens[0], self.last_hands, f"{kind} blend", n=PLAN_BLEND_TICKS)
        n = len(tokens)
        xs = np.r_[np.arange(0, n - 1, fps / 50), n - 1]
        for i in ticks(len(xs)):
            j = min(int(xs[i]), n - 2)
            f = xs[i] - j
            self.send(
                tokens[j] + f * (tokens[j + 1] - tokens[j]), hands[j] + f * (hands[j + 1] - hands[j]), kind
            )
        self.rest_token, self.rest_hands = tokens[-1].copy(), hands[-1].copy()
        if kind != "hands":
            vr = (rep.get("stats") or {}).get("hold_vr")
            if vr is not None and getattr(self.a, "hold_capture_s", 0) > 0:
                self.rest_token = self._capture_hold(vr, hands[-1], kind)
            return None
        for _ in ticks(HANDS_SETTLE_TICKS):
            self.send(tokens[-1], hands[-1], "hands settle")
            msg = self.state.latest()
            if (
                msg is not None
                and np.abs(observation_state(msg)[14:] - hands[-1]).max() <= Limits().hands_settled
            ):
                return None
        return "hands did not settle"

    def plan_motion(self, kind: str, goal) -> None:
        """One planned step (spec "Execution contract"): check the newest state, plan on a worker while holding,
        re-check on arrival (stale, invalid, moved -> plan again, <= 3), play. Any failure holds at the operator gate
        (Enter = try again). Returns only after a verified motion has played; raises KeyboardInterrupt on Ctrl-C and,
        with --gate-dir (no operator), RuntimeError after PLAN_GATE_DIR_GATES gates (R2)."""
        goal = np.broadcast_to(np.asarray(goal, np.float32), (14,)).copy()
        gates = 0
        while (reason := self._try_plan(kind, goal)) is not None:
            say(f"[streamer] {kind}: {reason}")
            if self.a.gate_dir is not None:
                if gates == PLAN_GATE_DIR_GATES:
                    raise RuntimeError(f"plan refused: {reason}")
                gates += 1
            if not self.hold_for_operator(
                f"[streamer] {kind} not played ({reason}): holding. Enter = retry, Ctrl-C = stop"
            ):
                raise KeyboardInterrupt

    def to_init(self, kind: str) -> None:
        """Hands open, the arm path ("startup" or "return") to the init pose, then the init hands. A startup ends with the
        fist (user 12-10), so the init hands always follow it, also when they are zeros. A startup starts with the hands
        as measured at the take-over (user 12-11, option C): at the deploy stance opening them puts the thumbs into the
        hips; its lift path changes them only once the palms are up."""
        arms, hands = self.init
        if kind != "startup":
            self.plan_motion("hands", self.zero_h)
        self.plan_motion(kind, arms)
        if kind == "startup" or np.any(hands != 0):
            self.plan_motion("hands", hands)
        self.at_ready = True

    def _capture_hold(self, vr, hands, kind: str) -> np.ndarray:
        """User 12-14 (the Tips tokcap method): a held POSE token turned the planted robot in place (deploy sim -0.2 to
        -0.7 deg/s with every offline token tried). At the init pose: PLANNER mode with the VR 3-point target of the
        pose (the reply's hold_vr; the first VR_REARM_TICKS messages without VR), --hold-capture-s, then the deploy's own
        token (g1_debug token_state) is read, POSE mode again and that token is held (Tips: 0.00 deg/s for 37 s).
        A missing or stale token_state raises in PLANNER mode."""
        pos, quat = (np.asarray(x, np.float32) for x in vr)
        if pos.shape != (9,) or quat.shape != (12,) or not (np.isfinite(pos).all() and np.isfinite(quat).all()):
            raise RuntimeError(f"{kind}: hold_vr must be 9 + 12 finite values")
        self.pub.send(command_message(start=True, planner=True))
        self.pose = False
        say(f"[streamer] {kind}: PLANNER mode, capturing the deploy's token at the init pose")
        for i in ticks(VR_REARM_TICKS + round(self.a.hold_capture_s * 50)):
            self.pub.send(planner_message(hands, *((pos, quat) if i >= VR_REARM_TICKS else (None, None))))
        token = np.asarray(self.state.latest().get("token_state", []), np.float32)
        if token.shape != (64,) or not np.isfinite(token).all() or self.state.age() > Limits.max_age_s:
            raise RuntimeError(f"{kind}: no fresh 64D token_state after the capture; still in PLANNER mode")
        self.pub.send(command_message(start=True, planner=False))
        self.pose = True
        self.send(token, hands, f"{kind} captured hold")
        say(f"[streamer] {kind}: POSE mode on the captured token")
        return token.copy()

    def descend(self) -> None:
        """Plan-mode session end and error cleanup: Enter, hands closed (fist), the planned descent (ends with the
        hands open) to the stance measured at the take-over, then the planner blend and PLANNER mode. Arms already within
        AT_STANCE_RAD of the stance (the session ended there): no fist and no descent, only the hands back to the take-over
        hands if they are not. Any exception inside (a second Ctrl-C, R2's RuntimeError) is a forced exit: stop sending, no stop and no
        PLANNER command (the real-robot exit policy is open until the send-cut results)."""
        self.at_ready = False
        try:
            if not self.hold_for_operator(
                "[streamer] holding: press Enter to plan the descent (hands closed, arms down to the stance, hands open); "
                "Ctrl-C = forced exit"
            ):
                raise KeyboardInterrupt
            snap, _ = self._measured()
            at_stance = (  # a fresh, finite state only; NaN compares False, so it means "not at the stance"
                snap is not None
                and 0 <= snap.age_s <= Limits.max_age_s
                and np.abs(snap.body_q[15:29] - self.stance_arms).max() <= AT_STANCE_RAD
            )
            if not at_stance:
                self.plan_motion("hands", FIST_HANDS)
                self.plan_motion("descent", self.stance_arms)
            else:  # the arms are at the stance already: no fist, no descent; the hands back to the take-over hands
                # (user 12-11: opening them at NVIDIA's stance puts the thumbs into the hips; refused at -1.9 cm)
                home = self.zero_h if self.stance is None else self.stance[1]
                if np.abs(self.last_hands - home).max() > 1e-3:
                    self.plan_motion("hands", home)
            self._hand_back()
        except BaseException:
            say(FORCED_EXIT)
            self.pose = False
            raise


class _NoPub:
    """The PUB after a --debug-cut: sends go nowhere."""

    def send(self, msg):
        pass

    def close(self):
        pass


class DecoupledBackend:
    """50 Hz joint targets for decoupled_wbc_sim_host.py. Start: hold the measured pose. Episode: the 30 Hz joint
    chunk interpolated to 50 Hz. Lead-in: 2 s from the measured pose to the first chunk row, 1 s hold. End: 2 s back
    to the measured start pose."""

    no_token = np.full(64, np.nan, np.float32)

    def __init__(self, a, pub, state, record, fps: float):
        self.gate_dir, self.action_space = a.gate_dir, a.action_space
        self.pub, self.state, self.record = pub, state, record
        self.jres = ChunkResampler(fps)
        self.frame, self.rest_ref, self.last = 0, None, None

    def send(self, ref, phase, t_ep=-1.0, k=-1, chunk_t0=np.nan):
        """One joint message (wbc_common.pack_joint_message) per tick."""
        ref = np.asarray(ref, np.float32)
        self.pub.send(pack_joint_message(self.frame, phase, k, ref))
        self.frame += 1
        self.last = ref
        self.record(self.no_token, ref[14:28], phase, t_ep, k, chunk_t0, ref)

    def start(self):
        gate("deploy_ready", self.gate_dir)
        gate("settled", self.gate_dir)
        wait_state(self.state)
        self.rest_ref = measured_ref(self.state.latest(), self.action_space)

    def wait_tick(self):
        self.send(self.rest_ref, "wait first chunk")

    def begin(self, chunk, joints):
        self.jres.set_chunk(joints, t0=0.0)
        for i in ticks(100):  # 2 s lead-in in joint space from the measured pose
            w = (i + 1) / 100
            self.send((1 - w) * self.rest_ref + w * joints[0], "leadin")
        for _ in ticks(50):  # 1 s hold
            self.send(joints[0], "hold")

    def set_chunk(self, chunk, joints, t0, blend_s, now):
        self.jres.set_chunk(joints, t0=t0, blend_s=blend_s, now=now)

    def episode_tick(self, t_ep, k, chunk_t0):
        self.send(self.jres.token_at(t_ep), "episode", t_ep, k, chunk_t0)

    def finish(self, to_ready: bool = False):  # to_ready: --ready-pose is sonic backend only
        last = self.last
        for i in ticks(100):  # 2 s back to the measured start pose
            w = (i + 1) / 100
            self.send((1 - w) * last + w * self.rest_ref, "return")
