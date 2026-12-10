"""A scenario's initial pose for the table-safe arm planner: arms (14, motor order) and hands (14, command order).

Two sources:
  IK:    palm targets (mean of the index_0 / middle_0 finger base links, as in arm_motion_planner.solve_path) in the
         take-over frame (origin on the floor under the pelvis, x forward, z up), solved with mink IK from the planner
         stance under the planner's collision limits (table margin + SOLVER_PAD, per-pair self floors, non-arm dofs
         frozen). Refused when a target is not reached within 1 cm or the pose fails arm_motion_planner.validate.
  ready: the measured arms and hands (state[:28]) of a make_ready_pose.py file (--from-ready).
--hands-from takes only the hands (measured) of a ready file; the default hands are 0 (open). Measured hands may sit up
to 0.02 rad outside the joint range (R9): they are clipped, and meta says by how much.

Writes OUT.npz (arms, hands, meta json: source, table, IK error, clearances) and OUT.png (MuJoCo render: EGL, then
OSMesa; a warning if neither works). sonic_table_startup.py plan --init-pose and the streamer read it with
load_init_pose (numpy only).

Planning margin 8 cm (user 2026-12-04): the supported table gap is 0.20 m or more, and the palms need to be at 0.92 m
or higher for an 0.80 m top (lower targets are refused: the hand hulls cannot keep the margin). The pose must clear the
margin with the fist (FIST_HANDS) as well as with its own hands (lift path, user 12-10); 0.95 m is safer for open hands.

Usage: make_init_pose.py OUT.npz --gap G [--top-z Z] --left X Y Z --right X Y Z [--hands-from READY.npz]
       make_init_pose.py OUT.npz --gap G [--top-z Z] --from-ready READY.npz
  e.g. make_init_pose.py init_gap20.npz --gap 0.20 --left 0.30 0.20 0.95 --right 0.30 -0.20 0.95
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET_TOL = 0.01  # m, palm to target: reached
IK_TIMEOUT_S = 20.0  # offline tool: all attempts together
IK_DAMPING = 1e-3  # Levenberg-Marquardt damping: two palm tasks per hand leave the arm null space unregularised (daqp fails)


def save_init_pose(path, arms, hands, meta: dict) -> None:
    np.savez(path, arms=np.asarray(arms, float), hands=np.asarray(hands, float), meta=json.dumps(meta))


def load_init_pose(path) -> tuple[np.ndarray, np.ndarray]:
    """(arms [14], hands [14]) of an init pose file. numpy only."""
    z = np.load(path)
    arms, hands = z["arms"].astype(float), z["hands"].astype(float)
    if arms.shape != (14,) or hands.shape != (14,) or not np.isfinite(np.r_[arms, hands]).all():
        raise ValueError(f"{path}: need 14 finite arms and 14 finite hands, got {arms.shape}, {hands.shape}")
    return arms, hands


def _nominal(scene, arms, hands):
    """R1 nominal state: legs and waist DEFAULT, the given arms and hands (measured = command), upright, yaw 0."""
    from arm_motion_planner import RobotState, Takeover
    from sonic_roundtrip_audit import DEFAULT

    body = DEFAULT.copy()
    body[15:29] = arms
    state = RobotState(body, hands, hands, np.array([1.0, 0, 0, 0]), 0.0)
    takeover = Takeover(DEFAULT[:12].copy(), 0.0)
    return state, takeover, scene.set_state(state, takeover)


def check_pose(scene, arms, hands, limits) -> dict:
    """validate the pose as a goal (start = goal = the pose): table >= margin, self floors, joint limits, with the init
    hands and also with FIST_HANDS (the startup ends with the fist and the descent starts with it, user 12-10). Raises
    Refused. Returns its clearances (metres) with the init hands, and table_min_fist_m with the fist."""
    from arm_motion_planner import FIST_HANDS, PlanRequest, Refused, validate

    state, takeover, q = _nominal(scene, arms, hands)
    validate(PlanRequest(0, "return", state, np.asarray(arms, float), scene.table, takeover, limits), scene)
    table, body, arm_arm = scene.clearances(q)
    fist_state, _, q_fist = _nominal(scene, arms, FIST_HANDS)
    try:
        validate(PlanRequest(0, "startup", fist_state, np.asarray(arms, float), scene.table, takeover, limits), scene)
    except Refused as e:
        raise Refused(f"with the fist hands: {e.reason}") from e
    return {
        "table_min_m": float(table),
        "body_min_m": float(body),
        "arm_arm_min_m": float(arm_arm),
        "table_min_fist_m": float(scene.clearances(q_fist)[0]),
    }


def solve_init_pose(
    table, left_xyz, right_xyz, hands, limits, check: bool = True
) -> tuple[np.ndarray, float]:
    """mink IK from the planner stance (hands fixed at `hands`) to palm targets in the take-over frame, under the same
    collision limits as solve_path (arm_motion_planner._ik_problem). Tries the targets directly, then through each
    solve_path via-point set (hands spread behind the near edge, then over the top). Returns (arms [14], palm error m).
    Raises Refused when no attempt reaches both targets within TARGET_TOL, or the pose fails validate as a goal.
    check=False skips validate: only for test inputs made with a relaxed margin (the session check's trial end poses,
    R31), never for an init pose."""
    import mink
    from arm_motion_planner import IK_DT, STALL_PROGRESS, STALL_STEPS, Refused, Scene, _ik_problem, _via_sets
    from sonic_table_startup import STANCE_ARMS

    scene = Scene(table)
    hands = np.asarray(hands, float)
    _, _, q0 = _nominal(scene, STANCE_ARMS, hands)
    m, mink_limits, freeze = _ik_problem(scene, q0, limits)
    arm_dof, arm_qadr, palm = scene.robot.vadr[15:29], scene.arm_qadr, scene.robot.palm
    targets = {"left": np.asarray(left_xyz, float), "right": np.asarray(right_xyz, float)}
    tasks = {
        s: [mink.FrameTask(m.body(b).name, "body", position_cost=1.0, orientation_cost=0.0) for b in palm[s]]
        for s in ("left", "right")
    }
    deadline = time.monotonic() + IK_TIMEOUT_S

    def palm_err(cfg, goal):
        return max(np.linalg.norm(cfg.data.xpos[palm[s]].mean(0) - goal[s]) for s in goal)

    def run(cfg, goal, tol):
        """Step toward the palm goals until within tol or stalled; return the final error."""
        for s, ts in tasks.items():
            for t in ts:
                t.set_target(mink.SE3.from_translation(goal[s]))
        best, since = np.inf, 0
        while not (err := palm_err(cfg, goal)) < tol:
            if err < best - STALL_PROGRESS:
                best, since = err, 0
            elif (since := since + 1) >= STALL_STEPS:
                break
            if not time.monotonic() <= deadline:
                raise Refused("timeout")
            try:
                v = mink.solve_ik(cfg, [*tasks["left"], *tasks["right"]], IK_DT, "daqp", damping=IK_DAMPING, limits=mink_limits,
                                  constraints=freeze)  # fmt: skip
            except mink.NoSolutionFound as e:
                raise Refused("solver") from e
            q = cfg.q.copy()
            q[arm_qadr] += v[arm_dof] * IK_DT  # every non-arm entry stays exactly q0
            cfg.update(q)
        return err

    best = np.inf
    for via_seq in [[]] + list(_via_sets(table, limits.margin)):
        cfg = mink.Configuration(m, q0.copy())
        for x, z in via_seq:  # guides only: reached or stalled, go on
            run(cfg, {"left": np.array([x, 0.35, z]), "right": np.array([x, -0.35, z])}, 0.02)
        err = run(cfg, targets, 0.002)
        best = min(best, err)
        if err <= TARGET_TOL:
            arms = cfg.q[arm_qadr].copy()
            if check:
                check_pose(scene, arms, hands, limits)
            return arms, float(err)
    raise Refused(f"target not reached: palm {best * 100:.1f} cm from its target under the limits (max 1 cm)")


def _hand_range() -> np.ndarray:
    import mujoco
    from sonic_roundtrip_audit import SCENE
    from sonic_targets import ACTION_NAMES

    m = mujoco.MjModel.from_xml_path(SCENE)
    return np.array(
        [m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ACTION_NAMES[14:]]
    )


def pose_from_ready(path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Measured arms state[:14] and hands state[14:28] of a make_ready_pose.py file; hands clipped into the joint
    range (R9: up to 0.02 rad outside)."""
    state = np.load(path)["state"].astype(float)
    hands = np.clip(state[14:28], *_hand_range().T)
    info = {"ready_file": str(path), "hands_clipped_rad": float(np.abs(hands - state[14:28]).max())}
    return state[:14].copy(), hands, info


def write_png(path, rgb: np.ndarray) -> None:
    """8-bit RGB PNG with the standard library."""
    h, w, _ = rgb.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    )  # fmt: skip


def render(npz, png) -> None:
    """Side-front view of the init pose with its table (runs under the MUJOCO_GL of this process)."""
    import mujoco
    from arm_motion_planner import Scene, TableBox

    arms, hands = load_init_pose(npz)
    table = TableBox(**json.loads(str(np.load(npz)["meta"]))["table"])
    scene = Scene(table)
    _, _, q = _nominal(scene, arms, hands)
    d = scene.robot.d
    d.qpos[:] = q
    mujoco.mj_forward(scene.m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [table.near_x, 0.0, table.top_z]
    # in front of the robot, to its right, slightly above the top
    cam.distance, cam.azimuth, cam.elevation = 1.8, 235.0, -10.0
    scene.m.vis.global_.offwidth, scene.m.vis.global_.offheight = 800, 600
    with mujoco.Renderer(scene.m, 600, 800) as r:
        r.update_scene(d, cam)
        write_png(png, r.render())


def render_png(npz, png) -> str | None:
    """Render in a child process with MUJOCO_GL=egl, then osmesa (chosen at mujoco import). Returns the backend used,
    or None after a warning (the PNG is a convenience)."""
    code = f"import sys; sys.path.insert(0, {str(HERE)!r}); import make_init_pose as m; m.render({str(npz)!r}, {str(png)!r})"
    errors = []
    for gl in ("egl", "osmesa"):
        r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MUJOCO_GL": gl}, capture_output=True, text=True)  # fmt: skip
        if r.returncode == 0:
            return gl
        lines = r.stderr.strip().splitlines() or ["?"]
        errors.append(f"{gl}: {next((x for x in reversed(lines) if 'Error' in x), lines[-1])}")
    print(f"[init] WARNING: no PNG written ({'; '.join(errors)})", flush=True)
    return None


def main() -> None:
    from arm_motion_planner import Limits, Refused, Scene, TableBox, table_problems

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--gap",
        type=float,
        required=True,
        help="table near edge in front of the torso, m (supported: >= 0.20)",
    )
    p.add_argument("--top-z", type=float, default=0.80)
    p.add_argument(
        "--left",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="left palm target, take-over frame (z >= top + 0.12 m, e.g. 0.30 0.20 0.95)",
    )
    p.add_argument("--right", type=float, nargs=3, metavar=("X", "Y", "Z"), help="right palm target")
    p.add_argument(
        "--hands-from", type=Path, help="make_ready_pose.py file: use its measured hands (default 0)"
    )
    p.add_argument("--from-ready", type=Path, help="make_ready_pose.py file: use its measured arms and hands")
    a = p.parse_args()
    table = TableBox.from_gap(a.gap, a.top_z)
    if problems := table_problems(table):
        raise SystemExit("; ".join(problems))
    limits = Limits()
    try:
        if a.from_ready:
            arms, hands, info = pose_from_ready(a.from_ready)
            meta = {"source": "ready", **info}
        else:
            if a.left is None or a.right is None:
                raise SystemExit("--left and --right are required without --from-ready")
            hands, info = np.zeros(14), {}
            if a.hands_from:
                _, hands, info = pose_from_ready(a.hands_from)
            arms, err = solve_init_pose(table, a.left, a.right, hands, limits)
            meta = {"source": "ik", "targets": {"left": a.left, "right": a.right}, "ik_error_m": err,
                    "hands": "measured hands of the ready file" if a.hands_from else "zero (open)", **info}  # fmt: skip
        clear = check_pose(Scene(table), arms, hands, limits)
    except Refused as e:
        raise SystemExit(f"[init] refused: {e.reason}") from e
    meta |= {
        "table": dataclasses.asdict(table),
        "gap_m": a.gap,
        "clearances": clear,
        "margin_m": limits.margin,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_init_pose(a.out, arms, hands, meta)
    png = a.out.with_suffix(".png")
    gl = render_png(a.out, png)
    print(json.dumps({**meta, "png": str(png) if gl else None, "render_backend": gl}, indent=1))


if __name__ == "__main__":
    main()
