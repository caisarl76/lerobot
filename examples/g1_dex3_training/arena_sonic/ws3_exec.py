"""WS3 (plan 2026-12-10) Task 2: stream a Plan through IK every tick, with three checkpoints.

Pre-grasp and the step before the hand closes: hold the plan step (sim and SONIC keep running, wrist and Dex3 commands
stay) and correct the palm until it is within tolerance, else end as "tracking" with the hand still open. After the
lift: hold until the welded bottle is LIFT_OK_M above the case top, with up to N_CORR_LIFT height corrections.
Every tick, hold ticks included, goes through Robot.send (one sim tick, recorded).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from g1_ik import DEFAULT_Q29
from ik_gate import corr_step, rot_scale
from stream_encoder import LOOKAHEAD

WAIT = LOOKAHEAD + 50  # ticks before a measurement means anything (WS1 acceptance)
TOL_PALM_M = 0.015
TOL_WRIST_DEG = 10.0
GAIN = 0.7
N_CORR_PRE = 3
N_CORR_CLOSE = 2
LIFT_OK_M = 0.05
LIFT_AIM_M = 0.01
N_CORR_LIFT = 2
MAX_IK_MISS = 10  # consecutive
CORR_RAMP = 25  # ticks over which a new correction is blended in
MAX_DQ = 0.25  # rad per tick, counted as an IK miss above it: the plans need <= 0.145 (fast source starts), old branch jumps 0.3-0.71


class Robot(Protocol):
    def wrist(self, side: str) -> np.ndarray: ...  # measured 4x4, env frame
    def palm(self, side: str) -> np.ndarray: ...
    def solve(self, wrists: dict, q_init) -> np.ndarray | None: ...  # q29 or None
    def send(self, q29, hands14, phase: str, step: int) -> None: ...
    def lift_m(self) -> float: ...  # bottle lowest point above the case top
    def attached(self) -> bool: ...  # right weld
    def fallen(self) -> bool: ...
    def finish(self, q29, hands14) -> None: ...


class _TrialEndError(Exception):
    def __init__(self, outcome, step):
        self.outcome, self.step = outcome, step


def _angle_deg(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def execute(plan, robot: Robot, palm_off, q0=DEFAULT_Q29) -> dict:
    off = np.asarray(palm_off, np.float64)
    corr = {"p": np.zeros(3), "r": np.eye(3)}
    st = {
        "q": np.asarray(q0, np.float64).copy(),
        "hands": plan.hands[0],
        "ik_miss": 0,
        "run": 0,
        "hold": 0,
        "ramp": 0,
        "c0": None,
    }
    corr_cm = {"pre": [], "close": [], "lift": []}

    def cmd(k, c):
        rk = plan.right[k]
        r = c["r"] @ rk[:3, :3]
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = r, (rk[:3, :3] @ off + rk[:3, 3]) + c["p"] - r @ off
        return {"left": plan.left[k], "right": m}

    def effective():
        """The correction in effect this tick: a new one ramps in over CORR_RAMP ticks (no step in the labels)."""
        if st["ramp"] <= 0:
            return corr
        f = 1 - (st["ramp"] - 1) / CORR_RAMP
        st["ramp"] -= 1
        c0 = st["c0"]
        return {"p": c0["p"] + f * (corr["p"] - c0["p"]), "r": rot_scale(corr["r"] @ c0["r"].T, f) @ c0["r"]}

    def set_corr(p, r, k):
        if (
            robot.solve(cmd(k, {"p": p, "r": r}), st["q"]) is None
        ):  # keep a correction only if its target solves
            raise _TrialEndError("ik", k)
        st["c0"], st["ramp"] = {"p": corr["p"].copy(), "r": corr["r"].copy()}, CORR_RAMP
        corr["p"], corr["r"] = np.asarray(p, np.float64), np.asarray(r, np.float64)

    def tick(k, phase):
        """One control tick at plan step k: solve at the current pelvis (hold ticks too, so a pelvis move between
        solves is not read as palm error), then send. A miss or a joint jump > MAX_DQ keeps the last q."""
        q = robot.solve(cmd(k, effective()), st["q"])
        if q is None or np.abs(np.asarray(q) - st["q"]).max() > MAX_DQ:
            st["ik_miss"] += 1
            st["run"] += 1
            if st["run"] > MAX_IK_MISS:
                raise _TrialEndError("ik", k)
        else:
            st["q"], st["run"] = np.asarray(q, np.float64), 0
        st["hands"] = plan.hands[k]
        robot.send(st["q"], st["hands"], phase, k)
        st["hold"] += phase != "track"
        if robot.fallen():
            raise _TrialEndError("sim", k)

    def stop(k, n, phase, log):
        want_r = plan.right[k][:3, :3]
        want_p = want_r @ off + plan.right[k][:3, 3]
        for i in range(n + 1):
            for _ in range(WAIT):
                tick(k, phase)
            pal, wr = robot.palm("right"), robot.wrist("right")[:3, :3]
            log.append(round(100 * float(np.linalg.norm(want_p - pal)), 2))
            if log[-1] <= 100 * TOL_PALM_M and _angle_deg(want_r.T @ wr) <= TOL_WRIST_DEG:
                return
            if i == n:
                raise _TrialEndError("tracking", k)
            set_corr(*corr_step(corr["p"], corr["r"], want_p, want_r, pal, wr, GAIN), k)

    def lift_gate(k):
        for i in range(N_CORR_LIFT + 1):
            for _ in range(WAIT):
                tick(k, "hold_lift")
                if robot.attached() and robot.lift_m() >= LIFT_OK_M:
                    return
            if not robot.attached():
                raise _TrialEndError("grasp", k)
            corr_cm["lift"].append(round(100 * (LIFT_OK_M - robot.lift_m()), 2))
            if i == N_CORR_LIFT:
                raise _TrialEndError("lift_shortfall", k)
            set_corr(corr["p"] + [0, 0, GAIN * (LIFT_OK_M + LIFT_AIM_M - robot.lift_m())], corr["r"], k)

    outcome, step = "done", len(plan.right) - 1
    try:
        for k in range(len(plan.right)):
            tick(k, "track")
            if k == plan.pre:
                stop(k, N_CORR_PRE, "hold_pre", corr_cm["pre"])
            if k == plan.close - 1:  # plan.hands[close - 1] is still open
                stop(k, N_CORR_CLOSE, "hold_close", corr_cm["close"])
            if k == plan.lift_end:
                lift_gate(k)
    except _TrialEndError as e:
        outcome, step = e.outcome, e.step
    robot.finish(st["q"], st["hands"])
    return {
        "outcome": outcome,
        "stop": step,
        "corr_cm": corr_cm,
        "ik_miss": st["ik_miss"],
        "hold_ticks": st["hold"],
    }
