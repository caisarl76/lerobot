"""WS3 (plan 2026-12-10) Task 1: source demos, bottle placements and plan assembly.

AutoData's transform, interpolation and source selection are injected (`Fns`): `autodata_fns()` wraps the real ones
(Arena image, AutoData on PYTHONPATH); the host tests pass numpy doubles. Poses are 4x4 in the env frame.

check_plans H5 TASK_YAML EMBODIMENT_YAML   (container with AUTODATA_SRC) plans vs AutoData's boundaries, all demos
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from assisted_grasp import closure
from handover_trials import GAP_M, REF_ROOT

N_START = (
    100  # start interpolation: 2 s, WS1's pre-grasp ramp (the task yaml's 3 steps would jump up to 15 cm)
)
N_CARRY = 50  # carry interpolation: 1 s
D0_XY_M = 0.15
YAW_DEG = 15.0
_X0 = REF_ROOT[0] + 0.08 + GAP_M
CASE_TOP_REF = (_X0, _X0 + 0.475, REF_ROOT[1] - 0.175, REF_ROOT[1] + 0.175)  # isaac_scene.CASE 0.475 x 0.35 m


@dataclass
class Source:
    name: str
    right: np.ndarray  # [T,4,4] target wrist poses
    left: np.ndarray
    bottle: np.ndarray  # [T,4,4]
    hands: np.ndarray  # [T,14] dataset order
    term: int  # first grasp_right row: last row of the grasp subtask
    pre: int  # MoMaGen pre-grasp step, before close
    close: int  # first row with right closure >= 50 % of its max up to term
    xy_ref: np.ndarray  # [2] bottle centre, reference world
    root: np.ndarray  # [4,4] robot root at row 0 (position + yaw only), env frame


@dataclass
class Fns:
    transform: Callable[
        [np.ndarray, np.ndarray, np.ndarray], np.ndarray
    ]  # (src [T,4,4], src_obj0, obj) -> [T,4,4]
    interp: Callable[[np.ndarray, np.ndarray, int], np.ndarray]  # (a, b, n) -> [n+1,4,4], ends at b
    select: Callable[[list, np.ndarray, np.random.Generator], int]  # (sources, bottle, rng) -> index


@dataclass
class Plan:
    right: np.ndarray  # [N,4,4]
    left: np.ndarray
    hands: np.ndarray  # [N,14]
    pre: int
    close: int
    lift_end: int


def load_sources(h5: Path, side: str = "right") -> list[Source]:
    import h5py

    out = []
    with h5py.File(h5) as f:
        for name in f["data"]:  # the file's (and AutoData's loader's) order
            g = f["data"][name]
            if str(g.attrs["grasp_side"]) != side:
                raise ValueError(f"{name}: grasp_side {g.attrs['grasp_side']!r}, expected {side!r}")
            dg = g["obs/datagen_info"]
            hands = np.asarray(g["obs/sonic78"][:, 64:], np.float64)
            term = int(g.attrs["subtask_term_step"])
            c = closure(hands[: term + 1], 1 if side == "right" else 0)
            if c.max() <= 0:
                raise ValueError(f"{name}: the hand never closes before the term step")
            close = int(np.flatnonzero(c >= 0.5 * c.max())[0])
            out.append(Source(
                name=name, right=np.asarray(dg["target_eef_pose/right"], np.float64),
                left=np.asarray(dg["target_eef_pose/left"], np.float64),
                bottle=np.asarray(dg["object_pose/bottle"], np.float64), hands=hands, term=term,
                pre=int(np.clip(int(g.attrs["mp_end_step"]), 0, close - 1)), close=close,
                xy_ref=np.asarray(g.attrs["bottle_xy_ref"], np.float64),
                root=planar(g["states/articulation/robot/root_pose"][0], wxyz=True)))  # fmt: skip
    return out


def case_top_ref(margin: float = 0.01) -> tuple[float, float, float, float]:
    x0, x1, y0, y1 = CASE_TOP_REF
    return (x0 + margin, x1 - margin, y0 + margin, y1 - margin)


def sample_placement(rng: np.random.Generator, sources, mode: str) -> tuple[float, float, float]:
    """(x_ref, y_ref, yaw_rad): D0 = a source's spot +- D0_XY_M, D1 = anywhere on the case top; >= 1 cm inside."""
    x0, x1, y0, y1 = case_top_ref(0.01)
    yaw = float(np.radians(rng.uniform(-YAW_DEG, YAW_DEG)))
    while True:
        if mode == "D0":
            x, y = sources[rng.integers(len(sources))].xy_ref + rng.uniform(-D0_XY_M, D0_XY_M, 2)
        elif mode == "D1":
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        else:
            raise ValueError(mode)
        if x0 <= x <= x1 and y0 <= y <= y1:
            return float(x), float(y), yaw


def planar(pose7, wxyz: bool = False) -> np.ndarray:
    """4x4 of a root pose (position + quaternion) keeping only the position and the yaw."""
    p = np.asarray(pose7, np.float64)
    w, x, y, z = p[3:] if wxyz else p[[6, 3, 4, 5]]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    m = np.eye(4)
    m[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    m[:3, 3] = p[:3]
    return m


def build_plan(src: Source, bottle, cur_right, cur_left, fns: Fns, root=None) -> Plan:
    """Start interp -> bottle-relative grasp subtask (rows 0..term) -> carry interp -> source rows term+2... The
    robot-relative rows (left arm, carry) move with the robot: root (planar 4x4, now) @ inv(src.root); None: as is."""
    t = src.term
    rel = fns.transform(src.right[: t + 1], src.bottle[0], bottle)
    if root is not None:
        d = root @ np.linalg.inv(src.root)
        src = replace(
            src, right=np.concatenate([src.right[: t + 1], d @ src.right[t + 1 :]]), left=d @ src.left
        )

    def arm(cur, grasp, src_rows):
        return np.concatenate([fns.interp(cur, grasp[0], N_START), grasp[1:],
                               fns.interp(grasp[-1], src_rows[t + 1], N_CARRY), src_rows[t + 2 :]])  # fmt: skip

    hands = np.concatenate([np.repeat(src.hands[:1], N_START + 1, 0), src.hands[1 : t + 1],
                            np.repeat(src.hands[t + 1 : t + 2], N_CARRY + 1, 0), src.hands[t + 2 :]])  # fmt: skip
    return Plan(right=arm(cur_right, rel, src.right), left=arm(cur_left, src.left[: t + 1], src.left), hands=hands,
                pre=N_START + src.pre, close=N_START + src.close, lift_end=N_START + t)  # fmt: skip


N_LIFT, N_REACH = 50, 100  # build_plan_tucked: straight-up lift, then the reach to the pre-grasp


def build_plan_tucked(src: Source, bottle, cur_right, cur_left, fns: Fns, root, via_z: float) -> Plan:
    """WS4: approach over the near edge from tucked arms. Right arm: straight up to via_z (W1, behind the near face)
    -> transformed pre-grasp -> source rows pre+1..term (bottle-relative) -> carry as build_plan (robot-relative).
    The source's rows before pre are dropped (free space is planned; the contact segment is replayed). The left arm
    holds cur_left. Hands: the source's pre-grasp shape over the approach."""
    t, p = src.term, src.pre
    rel = fns.transform(src.right[: t + 1], src.bottle[0], bottle)
    carry = root @ np.linalg.inv(src.root) @ src.right[t + 1 :]
    w1 = np.array(cur_right, np.float64).copy()
    w1[2, 3] = via_z
    right = np.concatenate([fns.interp(cur_right, w1, N_LIFT), fns.interp(w1, rel[p], N_REACH), rel[p + 1 :],
                            fns.interp(rel[-1], carry[0], N_CARRY), carry[1:]])  # fmt: skip
    hands = np.concatenate([np.repeat(src.hands[p : p + 1], N_LIFT + N_REACH + 2, 0), src.hands[p + 1 : t + 1],
                            np.repeat(src.hands[t + 1 : t + 2], N_CARRY + 1, 0), src.hands[t + 2 :]])  # fmt: skip
    pre = N_LIFT + N_REACH + 1
    return Plan(right=right, left=np.repeat(np.asarray(cur_left)[None], len(right), 0), hands=hands, pre=pre,
                close=pre + src.close - p, lift_end=pre + t - p)  # fmt: skip


def autodata_fns(nn_k: int = 3) -> Fns:
    """AutoData 415b9fd's own functions (needs isaaclab + autodata_core)."""
    import isaaclab.utils.math as PoseUtils  # noqa: N812 (AutoData's name)
    import torch
    from autodata_core.datagen_info import DatagenInfo
    from autodata_core.selection_strategy import make_selection_strategy
    from autodata_core.transforms import transform_source_data_segment_using_object_pose

    def tt(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32)

    def transform(src, obj0, obj):
        return transform_source_data_segment_using_object_pose(tt(obj), tt(src), tt(obj0)).double().numpy()

    def interp(a, b, n):
        poses, steps = PoseUtils.interpolate_poses(pose_1=tt(a), pose_2=tt(b), num_steps=n)
        assert steps == n
        return (
            poses[1:].double().numpy()
        )  # AutoData drops the first sample (add_waypoint_sequence_for_target_pose)

    strategy = make_selection_strategy("nearest_neighbor_object")

    def select(sources, bottle, rng):
        torch.manual_seed(int(rng.integers(2**31)))  # AutoData draws among the nn_k with torch's RNG
        infos = [DatagenInfo(object_poses={"bottle": tt(s.bottle[: s.term + 1])}) for s in sources]
        return int(strategy.select_source_demo(None, tt(bottle), infos, nn_k=nn_k))

    return Fns(transform=transform, interp=interp, select=select)


def _rot_err(a, b):
    """Angle between rotations [rad] from ||Ra - Rb||_F = 2 sqrt(2) sin(angle / 2): arccos of the trace turns
    float32 storage error into ~1e-3 rad for identical poses."""
    d = np.linalg.norm(a[..., :3, :3] - b[..., :3, :3], axis=(-2, -1))
    return 2 * np.arcsin(np.clip(d / (2 * np.sqrt(2)), 0, 1))


def _same(a, b, pos=1e-5, rot=1e-4):
    return bool(np.abs(a[..., :3, 3] - b[..., :3, 3]).max() < pos and _rot_err(a, b).max() < rot)


def check_plans(h5, task_yaml, embodiment_yaml, n_d0: int = 5, nn_k: int = 3) -> bool:
    """Plan Task 1 Step 5: every demo's plan against AutoData's boundaries, the source rows and its selection."""
    from autodata_core.pool import DataGenInfoPool
    from autodata_interfaces.embodiments import embodiment_adapter_from_yaml
    from autodata_interfaces.tasks.task_descriptor import TaskDescriptor

    pool = DataGenInfoPool.from_hdf5(h5, TaskDescriptor.from_yaml(task_yaml),
                                     embodiment_adapter_from_yaml(embodiment_yaml), "cpu", uses_start_signals=False)  # fmt: skip
    srcs, fns, rng = load_sources(Path(h5)), autodata_fns(nn_k), np.random.default_rng(0)
    bounds = pool.subtask_boundaries["right"]
    n_ok = 0
    for i, s in enumerate(srcs):
        t, bad = s.term, []
        if int(bounds[i][0][1]) != t + 1:
            bad.append(f"boundary {[int(v) for v in bounds[i][0]]} != [0, {t + 1})")
        p = build_plan(s, s.bottle[0], s.right[0], s.left[0], fns)
        g = slice(N_START, N_START + t + 1)
        c = N_START + t + N_CARRY + 2  # first plan row after the carry interpolation (= source row t + 2)
        if not (_same(p.right[g], s.right[: t + 1]) and np.allclose(p.hands[g], s.hands[: t + 1])):
            bad.append("grasp rows differ from the source at its own bottle pose")
        if not (_same(p.right[c:], s.right[t + 2 :]) and _same(p.left[c:], s.left[t + 2 :])
                and np.allclose(p.hands[c:], s.hands[t + 2 :]) and len(p.right) == c + len(s.right) - t - 2):  # fmt: skip
            bad.append("carry rows differ from the source")
        for _ in range(n_d0):
            x, y, yaw = sample_placement(rng, [s], "D0")
            b = s.bottle[0].copy()
            b[:2, 3] += np.array([x, y]) - s.xy_ref
            cz, sz = np.cos(yaw), np.sin(yaw)
            b[:3, :3] = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ b[:3, :3]
            q = build_plan(s, b, s.right[0], s.left[0], fns)
            if not _same(np.linalg.inv(b) @ q.right[g], np.linalg.inv(s.bottle[0]) @ s.right[: t + 1]):
                bad.append(f"D0 ({x:.3f}, {y:.3f}, {np.degrees(yaw):.1f} deg) not bottle-relative")
                break
        b = s.bottle[0].copy()
        b[:2, 3] += rng.uniform(-0.1, 0.1, 2)
        d = [np.linalg.norm(o.bottle[0][:3, 3] - b[:3, 3]) + _rot_err(o.bottle[0], b) for o in srcs]
        if fns.select(srcs, b, rng) not in np.argsort(d)[:nn_k]:
            bad.append("select outside the nn_k nearest")
        n_ok += not bad
        print(s.name, bad or "ok")
    print(f"PLANS {'OK' if n_ok == len(srcs) else 'FAIL'} {n_ok}/{len(srcs)}")
    return n_ok == len(srcs)


if __name__ == "__main__":
    if sys.argv[1] == "check_plans":
        sys.exit(0 if check_plans(*sys.argv[2:5]) else 1)
    raise SystemExit(__doc__)
