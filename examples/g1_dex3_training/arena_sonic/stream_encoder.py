"""Streaming SONIC g1-mode encoder input with the C++ deploy's moving-heading anchor (numpy only, no Isaac).

The offline converter (`sonic_targets.build_encoder_inputs`) sees a whole episode; in the simulator the joint
targets arrive one per 50 Hz tick. `StreamEncoderInputs` buffers them and emits, per tick, the same 1751-float input
for the target LOOKAHEAD ticks back: frames t + 5k (k = 0..9) need t + 45, and its central-difference velocity
t + 46. A target enters the last future slot as soon as it is pushed, so the encoder sees it before it becomes the
centre frame; LOOKAHEAD ticks is when the centre frame reaches it.

Anchor (`g1_deploy_onnx_ref.cpp`, heading mode 1, delta_heading = 0):
apply = H(init_robot) * H(init_ref_root)^-1, new_ref = apply * ref_root[t + 5k],
m = R(H(robot_now)^-1 * new_ref), 6-D = [m00, m01, m10, m11, m20, m21]. Walking needs the extra Rz(delta_heading).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_targets import ACTION_NAMES, ISAAC_FROM_MOTOR  # noqa: E402

LOOKAHEAD = 46
DT = 0.02
_ID4 = np.array([1.0, 0, 0, 0])
HANDS = tuple(ACTION_NAMES[14:])  # dataset Dex3 order (= sim_scene.HANDS)
# AutoData g1_ik_abs.yaml action[14:28] = Isaac Lab locomanip_pick_place pink_controller_cfg hand_joint_names
AUTODATA_HAND_ORDER = tuple(
    f"{n}_joint"
    for n in ("left_hand_index_0", "left_hand_middle_0", "left_hand_thumb_0",
              "right_hand_index_0", "right_hand_middle_0", "right_hand_thumb_0",
              "left_hand_index_1", "left_hand_middle_1", "left_hand_thumb_1",
              "right_hand_index_1", "right_hand_middle_1", "right_hand_thumb_1",
              "left_hand_thumb_2", "right_hand_thumb_2")
)  # fmt: skip
_DATASET_FROM_AUTODATA = np.array([AUTODATA_HAND_ORDER.index(n) for n in HANDS])


def autodata_to_dataset_hands(h: np.ndarray) -> np.ndarray:
    return np.asarray(h)[..., _DATASET_FROM_AUTODATA]


def dataset_to_autodata_hands(h: np.ndarray) -> np.ndarray:
    return np.asarray(h)[..., np.argsort(_DATASET_FROM_AUTODATA)]


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])  # fmt: skip


def _qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def heading_quat(q_wxyz: np.ndarray) -> np.ndarray:
    """Yaw-only quaternion (wxyz) of q."""
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def anchor_heading_6d(robot_quat, init_robot_quat, ref_roots, init_ref_root) -> np.ndarray:
    apply = _qmul(heading_quat(init_robot_quat), _qconj(heading_quat(init_ref_root)))
    inv_now = _qconj(heading_quat(robot_quat))
    out = [
        _rot(_qmul(inv_now, _qmul(apply, r)))[:, :2].ravel() for r in np.asarray(ref_roots, dtype=np.float64)
    ]
    return np.concatenate(out)


class StreamEncoderInputs:
    """One env's look-ahead buffer. reset -> (push, pop) per tick -> finish -> pop until pending() == 0."""

    def __init__(self):
        self.reset(None, _ID4)

    def reset(self, first_q29_motor, robot_quat_wxyz) -> None:
        self._init_quat = np.asarray(robot_quat_wxyz, dtype=np.float64)
        self._rows: list[np.ndarray] = []  # Isaac order; _rows[i] is absolute row _base + i
        self._hands: list[np.ndarray] = []
        self._base = -1  # keep one row before the centre for the central difference
        self._centre = 0  # absolute row of the next pop's centre frame
        self._n_prefill = 0
        self._pushed = 0
        self._last = None  # absolute row of the last target after finish()
        if first_q29_motor is not None:
            q = np.asarray(first_q29_motor, dtype=np.float64)[ISAAC_FROM_MOTOR]
            self._rows = [q] * (LOOKAHEAD + 1)  # row -1 (held pose before the stream) + LOOKAHEAD pre-fill
            self._hands = [np.zeros(14)] * (LOOKAHEAD + 1)
            self._n_prefill = LOOKAHEAD

    def push(self, q29_motor, hands14) -> None:
        h = np.asarray(hands14, dtype=np.float64)
        if self._pushed == 0:  # pre-fill rows hold the first target's hands
            self._hands = [h] * len(self._hands)
        self._rows.append(np.asarray(q29_motor, dtype=np.float64)[ISAAC_FROM_MOTOR])
        self._hands.append(h)
        self._pushed += 1
        self._last = None

    def finish(self) -> None:
        self._last = self._base + len(self._rows) - 1

    def pending(self) -> int:
        last_target = self._n_prefill + self._pushed - 1
        return max(0, last_target - self._centre + 1)

    def _row(self, r):
        i = min(r - self._base, len(self._rows) - 1)  # past the buffer: hold the last row
        return self._rows[i]

    def _vel(self, r):
        if self._last is not None and r >= self._last:
            return np.zeros(29)
        return (self._row(r + 1) - self._row(r - 1)) / (2 * DT)

    def pop(self, robot_quat_wxyz) -> tuple[np.ndarray, np.ndarray]:
        c = self._centre
        frames = [c + 5 * k for k in range(10)]
        x = np.zeros(1751, dtype=np.float32)
        x[4:294] = np.concatenate([self._row(r) for r in frames])
        x[294:584] = np.concatenate([self._vel(r) for r in frames])
        x[584:644] = anchor_heading_6d(robot_quat_wxyz, self._init_quat, np.tile(_ID4, (10, 1)), _ID4)
        hands = self._hands[min(c - self._base, len(self._hands) - 1)].astype(np.float32)
        self._centre += 1
        while self._base < self._centre - 1 and len(self._rows) > 1:  # keep rows from centre - 1 on
            self._rows.pop(0)
            self._hands.pop(0)
            self._base += 1
        return x, hands
