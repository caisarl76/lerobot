"""Workstation plan service (ZMQ REP) and the PC2 client (REQ) for arm_motion_planner.plan().

Client side imports numpy, zmq, msgpack only. The planner (mink, mujoco) is imported inside serve().
Protocol (msgpack): arrays are {"b": float32 bytes, "shape": [...]}.
  {"op": "plan", "request_id", "kind", "state": {body_q, hands_meas, hands_cmd, base_quat, age_s}, "goal",
   "table": {TableBox fields}, "takeover": {legs, yaw (deg)}, "limits": {Limits fields}, "held_token" (64)}
     -> {"request_id", "ok", "reason", "arms", "hands", "tokens", "fps", "stats", "stats_note"}
  {"op": "ping"} -> {"ok": True}
held_token: the token the streamer holds now; the closed-loop gate (closed_loop_gate.close_loop, on by default) starts
its simulation there. stats then carry the reached numbers (reached_min_table, reached_max_speed, passes, half_speed)
and gated (True only when the gate ran and passed; False with --no-gate). A reply can take up to plan (~3 s) + the
gate (fixed passes, a 37 s wall-time backstop from the plan start): the client timeout is 40 s.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import time

import msgpack
import numpy as np
import zmq

PORT = 5591
STATS_NOTE = "min_* are lower bounds (capped above thresholds)"


def pack_arrays(x):
    """Recursively turn ndarrays into {"b", "shape"} (float32) and numpy scalars into Python numbers."""
    if isinstance(x, np.ndarray):
        return {"b": np.ascontiguousarray(x, np.float32).tobytes(), "shape": list(x.shape)}
    if isinstance(x, dict):
        return {k: pack_arrays(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [pack_arrays(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def unpack_arrays(x):
    if isinstance(x, dict):
        if set(x) == {"b", "shape"}:
            return np.frombuffer(x["b"], np.float32).reshape(x["shape"]).copy()
        return {k: unpack_arrays(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unpack_arrays(v) for v in x]
    return x


class PlanClient:
    """Lazy-pirate REQ client. Not thread-safe: use it from one thread (ZMQ sockets are not)."""

    def __init__(self, addr: str, timeout_s: float = 40.0):  # plan + gate: 37 s backstop (closed_loop_gate)
        self.addr, self.timeout_s, self.sock = addr, timeout_s, None
        self._ids = itertools.count(1)

    def _close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def _ask(self, req: dict, timeout_s: float | None = None) -> dict | None:
        """Send req, wait for the reply with the same request_id (others are dropped). None on timeout; then the socket
        is closed and recreated on the next call."""
        if self.sock is None:
            self.sock = zmq.Context.instance().socket(zmq.REQ)
            self.sock.setsockopt(zmq.LINGER, 0)
            self.sock.connect(self.addr)
        deadline = time.monotonic() + (self.timeout_s if timeout_s is None else timeout_s)
        self.sock.send(msgpack.packb(pack_arrays(req), use_bin_type=True))
        while (left := deadline - time.monotonic()) > 0:
            if self.sock.poll(int(left * 1000) + 1):
                try:
                    rep = unpack_arrays(msgpack.unpackb(self.sock.recv(), raw=False))
                except Exception:  # noqa: BLE001 - garbage reply: treat as dropped, wait out the deadline
                    continue
                if isinstance(rep, dict) and rep.get("request_id") == req.get("request_id"):
                    return rep
        self._close()
        return None

    def plan(self, request_id: int | None = None, **request_fields) -> dict | None:
        """request_fields: kind, state, goal, table, takeover, limits, held_token (see the module docstring).
        request_id: the caller's id (unique across clients); None = this client's own counter."""
        rid = next(self._ids) if request_id is None else request_id
        return self._ask({"op": "plan", "request_id": rid, **request_fields})

    def ping(self) -> bool:
        return bool(self._ask({"op": "ping"}, timeout_s=1.0) is not None)


def _arr(x, shape, name):
    if not (isinstance(x, dict) and set(x) == {"b", "shape"} and isinstance(x["b"], bytes)):
        raise ValueError(f"{name}: expected an array {{b, shape}}")
    a = np.frombuffer(x["b"], np.float32)
    if list(x["shape"]) != list(shape) or a.size != int(np.prod(shape)):
        raise ValueError(f"{name}: expected shape {list(shape)}")
    return a.reshape(shape).astype(float)


def _num(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{name}: not a number")
    return float(x)


def _fail(request_id, reason):
    empty = np.zeros((0, 14))
    return {
        "request_id": request_id if isinstance(request_id, int) else -1,
        "ok": False,
        "reason": reason,
        "arms": empty,
        "hands": empty,
        "tokens": np.zeros((0, 64)),
        "fps": 0.0,
        "stats": {},
    }


def handle(req, planner, encoder, allow_v_max: float, gate=None) -> dict:
    """One request -> one reply. Never raises. planner: the imported arm_motion_planner module; gate: passed to
    planner.plan (closed_loop_gate.close_loop, or None for --no-gate)."""
    rid = req.get("request_id", -1) if isinstance(req, dict) else -1
    try:
        if not isinstance(req, dict):
            raise ValueError("request is not a mapping")
        if req.get("op") == "ping":
            return {"ok": True}
        if req.get("op") != "plan":
            raise ValueError(f"unknown op {req.get('op')!r}")
        if not isinstance(rid, int) or isinstance(rid, bool):
            raise ValueError("request_id is not an int")
        # R16: limits first, before anything else is built from the request
        if problems := planner.limits_problems(req.get("limits"), allow_v_max):
            return _fail(rid, "; ".join(problems))
        if req.get("kind") not in planner.KINDS:
            raise ValueError(f"unknown kind {req.get('kind')!r}")
        s, t, tk = req["state"], req["table"], req["takeover"]
        state = planner.RobotState(
            _arr(s["body_q"], (29,), "body_q"),
            _arr(s["hands_meas"], (14,), "hands_meas"),
            _arr(s["hands_cmd"], (14,), "hands_cmd"),
            _arr(s["base_quat"], (4,), "base_quat"),
            _num(s["age_s"], "age_s"),
        )
        if set(t) != {f.name for f in dataclasses.fields(planner.TableBox)}:
            raise ValueError(
                f"table: need exactly the fields {[f.name for f in dataclasses.fields(planner.TableBox)]}"
            )
        table = planner.TableBox(**{k: _num(v, f"table.{k}") for k, v in t.items()})
        takeover = planner.Takeover(
            _arr(tk["legs"], (12,), "legs"), _num(tk["yaw"], "yaw"), _arr(tk["hands"], (14,), "hands") if "hands" in tk else None
        )
        preq = planner.PlanRequest(
            rid,
            req["kind"],
            state,
            _arr(req["goal"], (14,), "goal"),
            table,
            takeover,
            planner.Limits(**{**req["limits"], **planner.SIM_CAPS}),  # --sim-feet-tol: deploy sim only
            held_token=_arr(req["held_token"], (64,), "held_token") if "held_token" in req else None,
            hold_token=_arr(req["hold_token"], (64,), "hold_token") if "hold_token" in req else None,
        )
        if preq.held_token is None:
            raise ValueError("held_token: missing (the 64 values of the token held now)")
        res = planner.plan(preq, encoder, allow_v_max, gate=gate)
        return {
            "request_id": res.request_id,
            "ok": res.ok,
            "reason": res.reason,
            "arms": res.arms,
            "hands": res.hands,
            "tokens": res.tokens,
            "fps": res.fps,
            "stats": res.stats,
            "stats_note": STATS_NOTE,
        }
    except Exception as e:  # noqa: BLE001 - a malformed request gets an answer, the server keeps serving
        return _fail(rid, f"bad request: {type(e).__name__}: {e}")


def serve(port: int = PORT, allow_v_max: float = 1.0, bind: str = "tcp://*", gate: bool = True):
    """gate=False (--no-gate) skips the closed-loop gate: offline comparison only, never for the robot."""
    import arm_motion_planner as planner  # fail at startup, not on the first request
    from sonic_roundtrip_audit import MODEL
    from sonic_targets import SonicEncoder

    encoder = SonicEncoder(MODEL / "model_encoder.onnx", MODEL / "observation_config.yaml")
    close_loop = None
    if gate:
        import closed_loop_gate

        closed_loop_gate._decoder()  # load the 150 MB decoder now, not inside the first request
        close_loop = closed_loop_gate.close_loop
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"{bind}:{port}")
    print(f"arm motion plan service on {port} (allow_v_max {allow_v_max}, gate {gate})", flush=True)
    while True:
        try:
            req = msgpack.unpackb(sock.recv(), raw=False)
        except Exception as e:  # noqa: BLE001 - undecodable bytes still get a reply
            rep = _fail(-1, f"bad request: msgpack {type(e).__name__}: {e}")
        else:
            t0 = time.monotonic()
            rep = handle(req, planner, encoder, allow_v_max, close_loop)
            if isinstance(req, dict) and req.get("op") == "plan":
                print(
                    f"plan {req.get('kind')} id={rep['request_id']} ok={rep['ok']} {rep.get('reason')} "
                    f"{time.monotonic() - t0:.2f}s",
                    flush=True,
                )
        sock.send(msgpack.packb(pack_arrays(rep), use_bin_type=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument(
        "--allow-v-max", type=float, default=1.0, help="offline candidate only; never for the robot"
    )
    ap.add_argument(
        "--no-gate", action="store_true", help="skip the closed-loop gate: offline comparison only"
    )
    ap.add_argument(
        "--sim-feet-tol",
        metavar="M,DEG,YAW",
        help="NVIDIA deploy in MuJoCo only, never for the robot: feet_tol_m, feet_tol_deg and takeover_yaw_deg for every "
        "request (the deploy sim turns the planted robot in place; the real G1 does not, user 12-14), e.g. 0.10,30,45; "
        "also the gate's start check: 8 cm mismatch and 6 foot contacts at the warm-up end (closed_loop_gate.SIM_START)",
    )
    a = ap.parse_args()
    if not 1.0 <= a.allow_v_max <= 2.0:
        ap.error("--allow-v-max must be in [1.0, 2.0]")
    if a.sim_feet_tol:
        import arm_motion_planner as planner

        m, deg, yaw = (float(x) for x in a.sim_feet_tol.split(","))
        planner.SIM_CAPS.update(feet_tol_m=m, feet_tol_deg=deg, takeover_yaw_deg=yaw)
        import closed_loop_gate

        closed_loop_gate.SIM_START.update(mismatch_m=0.08, contacts=6)  # user 12-14: the gate's start check
        print(f"DEPLOY SIM ONLY: feet and yaw limits {planner.SIM_CAPS}, gate start {closed_loop_gate.SIM_START}", flush=True)
    serve(a.port, a.allow_v_max, gate=not a.no_gate)
