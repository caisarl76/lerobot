"""SonicBackend plan mode (--plan-server): one sender, verified motions only, plan-mode cleanup. No mink: fake publisher,
robot state, plan client and Enter. Ticks are real (20 ms), so paths are kept short."""

import _thread
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).parents[2] / "examples" / "g1_dex3_training"
sys.path.insert(0, str(HERE))
import sonic_policy_streamer as sps  # noqa: E402
import stream_backends as sb  # noqa: E402
from arm_motion_planner import FIST_HANDS, TableBox, Takeover  # noqa: E402
from sonic_targets import NOMINAL_BODY  # noqa: E402

HDR = len(b"pose") + sb.HEADER_SIZE
TOKEN0 = np.zeros(64, np.float32)  # the held token at the start of every test
PLANNER = np.full(64, -0.5, np.float32)
CLOSED = np.full(14, 0.8, np.float32)
INIT_ARMS = np.linspace(-0.3, 0.3, 14)
INIT_HANDS = np.full(14, 0.3)
FORBIDDEN = {"blend out", "to ready", "lower", "table shutdown", "hold rest"}


def decode(msg: bytes):
    if not msg.startswith(b"pose"):
        return None, None
    p = msg[HDR:]
    token = np.frombuffer(p[:256], "<f4").copy()
    hands = np.r_[np.frombuffer(p[264:292], "<f4"), np.frombuffer(p[292:320], "<f4")]
    return token, hands


class FakePub:
    """Records every message; flags two senders inside send() at once."""

    def __init__(self):
        self.log, self.busy, self.overlap, self.closed = [], False, False, False

    def send(self, msg):
        if self.closed:
            raise RuntimeError("send on a closed socket")
        if self.busy:
            self.overlap = True
        self.busy = True
        time.sleep(0.001)  # widens the window an overlapping sender would hit
        token, hands = decode(msg)
        self.log.append(
            {
                "t": time.monotonic(),
                "thread": threading.get_ident(),
                "phase": "holding" if token is not None else "command",  # main-thread sends: set by record()
                "token": token,
                "hands": hands,
                "msg": msg,
            }
        )
        self.busy = False

    def close(self):
        self.closed = True

    def poses(self):
        return [e for e in self.log if e["token"] is not None]


def base_msg():
    body = np.asarray(NOMINAL_BODY, float).copy()
    body[15:29] = 0.1
    return {
        "body_q": body,
        "left_hand_q": CLOSED[:7].tolist(),
        "right_hand_q": CLOSED[7:].tolist(),
        "base_quat": np.array([1.0, 0, 0, 0]),
    }


class FakeState:
    """latest(): a fresh message unless frozen; the measured hands follow the backend's last hand command (R3), or
    hands_fn() when it returns hands (a finger the deploy still moves)."""

    def __init__(self):
        self.msg, self.t, self.frozen, self.backend, self.stuck = base_msg(), None, False, None, False
        self.hands_fn = lambda: None

    def latest(self):
        if not self.frozen:
            self.t = time.monotonic()
            if self.backend is not None and self.backend.last_hands is not None and not self.stuck:
                h = np.asarray(self.backend.last_hands, float)
                self.msg = {**self.msg, "left_hand_q": h[:7].tolist(), "right_hand_q": h[7:].tolist()}
            if (h := self.hands_fn()) is not None:
                self.msg = {**self.msg, "left_hand_q": h[:7].tolist(), "right_hand_q": h[7:].tolist()}
        return self.msg

    def age(self):
        return float("inf") if self.t is None else time.monotonic() - self.t

    def change(self, idx, delta):
        body = self.msg["body_q"].copy()
        body[idx] += delta
        self.msg = {**self.msg, "body_q": body}


def reply(req, n=6, gated=True):
    """A gated reply for req: hands kind = straight hand rows, tokens (0, 64); arm kind = marker tokens 1.0..1.1."""
    cmd = np.asarray(req["state"]["hands_cmd"], np.float32)
    if req["kind"] == "hands":
        hands = np.linspace(cmd, np.asarray(req["goal"], np.float32), n)
        tokens = np.zeros((0, 64), np.float32)
    else:
        hands = np.tile(cmd, (n, 1))
        tokens = np.linspace(1.0, 1.1, n)[:, None] * np.ones(64, np.float32)
    stats = {"gated": True} if gated else {}
    return {"request_id": 1, "ok": True, "reason": "ok", "arms": np.zeros((n, 14)), "hands": hands,
            "tokens": tokens, "fps": 30.0, "stats": stats}  # fmt: skip


REFUSED = {"request_id": 1, "ok": False, "reason": "gate: too close", "stats": {}}


class FakeClient:
    """script items (delay_s, reply | callable(req) | None, hook | None); an empty script answers with reply()."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def plan(self, **req):
        self.calls.append({**req, "t": time.monotonic()})
        delay, rep, hook = self.script.pop(0) if self.script else (0.05, reply, None)
        if hook:
            hook()
        time.sleep(delay)
        return rep(req) if callable(rep) else rep

    def _close(self):
        pass


def operator(*actions):
    """enter_pressed stand-in: ("enter" | "ctrl-c", after_s) per operator gate, in order."""
    queue, t0 = list(actions), [None]

    def pressed(pending):
        what, after = queue[0]
        t0[0] = t0[0] or time.monotonic()
        if time.monotonic() - t0[0] < after:
            return False
        queue.pop(0)
        t0[0] = None
        if what == "ctrl-c":
            raise KeyboardInterrupt
        return True

    return pressed


@pytest.fixture
def rig(tmp_path, monkeypatch):
    def make(client, *actions, init_hands=INIT_HANDS, gate_dir=None, cut=None):
        np.savez(tmp_path / "init.npz", arms=INIT_ARMS, hands=init_hands)
        a = SimpleNamespace(
            action_space="sonic78", max_token_step=0.0, ready_pose=None, gate_dir=gate_dir, handoff_blend_s=0.1,
            end="planner", start="standing", plan_server="tcp://ws:5591", init_pose=tmp_path / "init.npz",
            table=TableBox(0.30, 0.80), debug_cut=cut,
        )  # fmt: skip
        pub, state = FakePub(), FakeState()

        def record(token, hands, phase, *_):
            pub.log[-1]["phase"] = phase

        be = sb.SonicBackend(a, pub, state, record, 30.0, None)
        state.backend = be
        be.make_client = lambda: client
        be.takeover = Takeover.from_msg(state.msg)
        be.stance_arms = state.msg["body_q"][15:29] - 0.5  # the arms are away from the stance (descend plans)
        be.last_sent, be.last_hands, be.pose, be.planner = TOKEN0.copy(), CLOSED.copy(), True, PLANNER
        be.rest_token, be.rest_hands = TOKEN0.copy(), CLOSED.copy()
        monkeypatch.setattr(sb, "enter_pressed", operator(*actions))
        return be, pub, state

    return make


def max_gap(entries):
    t = [e["t"] for e in entries]
    return max(np.diff(t)) if len(t) > 1 else 0.0


def only_held(pub):
    return all(np.array_equal(e["token"], TOKEN0) for e in pub.poses())


def test_single_sender_and_no_gaps(rig):
    client = FakeClient(*[(0.3, reply, None)] * 3)
    be, pub, _ = rig(client, ("enter", 0.1))
    be.finish(to_ready=True)
    assert not pub.overlap
    poses = pub.poses()
    first_gate = next(i for i, e in enumerate(poses) if e["phase"] == "hold for operator")
    assert max_gap(poses[first_gate:]) <= 0.030
    assert {e["thread"] for e in poses if e["phase"] == "holding"} - {
        threading.get_ident()
    }  # RPC holds: own thread
    assert [c["kind"] for c in client.calls] == ["hands", "return", "hands"]
    assert [c["request_id"] for c in client.calls] == [1, 2, 3]  # one counter across the per-request clients
    assert be.at_ready and np.allclose(be.rest_hands, INIT_HANDS)


def test_refusal_goes_back_to_gate_and_keeps_sending(rig):
    client = FakeClient((0.1, REFUSED, None), (0.1, reply, None))
    be, pub, _ = rig(client, ("enter", 0.5))
    be.plan_motion("startup", INIT_ARMS)
    assert len(client.calls) == 2
    poses = pub.poses()
    gate = [e for e in poses if e["phase"] == "hold for operator"]
    assert gate[-1]["t"] - gate[0]["t"] >= 0.4 and all(np.array_equal(e["token"], TOKEN0) for e in gate)
    assert gate[0]["t"] > client.calls[0]["t"] and gate[-1]["t"] < client.calls[1]["t"]
    assert [e for e in poses if e["phase"] == "startup"]
    assert max_gap(poses) <= 0.030 and not pub.overlap
    assert np.allclose(be.rest_token, 1.1)


@pytest.mark.parametrize("rep", [None, reply({"kind": "hands", "state": {"hands_cmd": CLOSED}, "goal": np.zeros(14)},
                                             gated=False)])  # fmt: skip
def test_timeout_not_played(rig, rep, capsys):
    """A timeout (None) or a reply without stats["gated"] is not played: operator gate on the held token."""
    be, pub, _ = rig(FakeClient((0.05, rep, None)), ("ctrl-c", 0.2))
    with pytest.raises(KeyboardInterrupt):
        be.plan_motion("hands", np.zeros(14))
    assert only_held(pub) and [e for e in pub.poses() if e["phase"] == "hold for operator"]
    assert ("no reply" if rep is None else "not gated") in capsys.readouterr().out


def test_stale_on_arrival_refused(rig, capsys):
    be, pub, state = rig(None, ("ctrl-c", 0.1))
    client = FakeClient((0.3, reply, lambda: setattr(state, "frozen", True)))
    be.make_client = lambda: client
    with pytest.raises(KeyboardInterrupt):
        be.plan_motion("hands", np.zeros(14))
    assert len(client.calls) == 1 and only_held(pub)
    assert "stale" in capsys.readouterr().out


@pytest.mark.parametrize("n_drift, n_calls", [(4, 2), (2, 1)])
def test_replans_when_arm_moved_vs_request_state(rig, n_drift, n_calls):
    """Slow sag: 0.02 rad per message; judged against the request's state (0.08 > 0.05), not the previous message."""
    be, pub, state = rig(None)

    def drift():
        for _ in range(n_drift):
            state.change(16, 0.02)
            time.sleep(0.02)

    client = FakeClient((0.1, reply, drift))
    be.make_client = lambda: client
    be.plan_motion("startup", INIT_ARMS)
    assert len(client.calls) == n_calls
    assert [e for e in pub.poses() if e["phase"] == "startup"]


@pytest.mark.parametrize("what", ["leg", "tilt"])
def test_replans_when_body_changed(rig, what):
    be, _, state = rig(None)

    def change():
        if what == "leg":
            state.change(0, 0.08)
        else:
            h = np.radians(2.0) / 2
            state.msg = {**state.msg, "base_quat": np.array([np.cos(h), 0, np.sin(h), 0])}

    client = FakeClient((0.1, reply, change))
    be.make_client = lambda: client
    be.plan_motion("startup", INIT_ARMS)
    assert len(client.calls) == 2


def test_moved_since_takeover_refused_locally(rig, capsys):
    client = FakeClient()
    be, pub, state = rig(client, ("ctrl-c", 0.1))
    yaw = np.radians(16.0)  # past the 15 deg yaw-since-take-over limit (user 12-04)
    state.msg = {**state.msg, "base_quat": np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])}
    with pytest.raises(KeyboardInterrupt):
        be.plan_motion("return", INIT_ARMS)
    assert client.calls == [] and only_held(pub)
    assert "re-measure" in capsys.readouterr().out


def test_trial_end_order(rig):
    client = FakeClient()
    be, pub, _ = rig(client, ("enter", 0.2))
    be.finish(to_ready=True)
    hands1, ret, hands2 = client.calls
    gate = [e for e in pub.poses() if e["phase"] == "hold for operator"]
    assert gate and gate[-1]["t"] - gate[0]["t"] >= 0.15 and gate[-1]["t"] < hands1["t"]
    # hand path: goal open, from the held (closed) hands, arm token held
    assert (
        hands1["kind"] == "hands"
        and np.allclose(hands1["goal"], 0)
        and np.allclose(hands1["state"]["hands_cmd"], CLOSED)
    )
    hand_rows = [e for e in pub.poses() if e["phase"] == "hands" and e["t"] < ret["t"]]
    assert hand_rows and all(np.array_equal(e["token"], TOKEN0) for e in hand_rows)
    # measured hands open, then the arm path with the hands held open
    assert ret["kind"] == "return" and np.allclose(ret["goal"], INIT_ARMS)
    assert np.allclose(ret["state"]["hands_cmd"], 0) and np.allclose(ret["state"]["hands_meas"], 0, atol=0.1)
    assert np.array_equal(ret["held_token"], TOKEN0)
    blend = [e for e in pub.poses() if e["phase"] == "return blend"]
    assert len(blend) == 25 and all(np.allclose(e["hands"], 0) for e in blend)
    assert np.allclose(blend[0]["token"], 1.0 / 25) and np.allclose(blend[-1]["token"], 1.0)
    path = [e for e in pub.poses() if e["phase"] == "return"]
    assert path and np.allclose(path[-1]["token"], 1.1)
    # then the hands to the init hands, arm token = the last path row
    assert hands2["kind"] == "hands" and np.allclose(hands2["goal"], INIT_HANDS)
    assert np.allclose(hands2["held_token"], 1.1) and hands2["t"] > path[-1]["t"]


def test_init_hands_open_skips_the_last_hand_path(rig):
    client = FakeClient()
    be, _, _ = rig(client, ("enter", 0.0), init_hands=np.zeros(14))
    be.finish(to_ready=True)
    assert [c["kind"] for c in client.calls] == ["hands", "return"]


def test_ctrl_c_during_rpc(rig):
    client = FakeClient((0.5, reply, _thread.interrupt_main))
    be, pub, _ = rig(client)
    with pytest.raises(KeyboardInterrupt):
        be.plan_motion("hands", np.zeros(14))
    n = len(pub.log)
    time.sleep(0.1)
    assert len(pub.log) == n  # the holding thread was joined
    assert only_held(pub) and not [e for e in pub.poses() if e["phase"] == "hands"]


def test_cleanup_never_uses_unverified_moves(rig):
    client = FakeClient((0.05, REFUSED, None))
    be, pub, _ = rig(client, ("enter", 0.0), ("ctrl-c", 0.1), ("enter", 0.1))
    with pytest.raises(KeyboardInterrupt):
        be.finish(to_ready=True)
    n_before, calls_before = len(pub.log), len(client.calls)
    be.finish()
    assert not FORBIDDEN & {e["phase"] for e in pub.log}
    cleanup = pub.log[n_before:]
    assert cleanup[0]["phase"] == "hold for operator"
    assert [c["kind"] for c in client.calls[calls_before:]] == ["hands", "descent"]
    assert np.allclose(client.calls[calls_before]["goal"], FIST_HANDS)  # the descent starts with the fist (user 12-10)
    assert np.allclose(client.calls[-1]["goal"], be.stance_arms)
    poses = [e for e in cleanup if e["token"] is not None]
    assert poses[-1]["phase"] == "handback blend" and np.allclose(poses[-1]["token"], PLANNER)
    assert cleanup[-1]["msg"] == sb.command_message(start=True, planner=True) and not be.pose


def test_descend_from_the_stance_sends_no_fist_and_no_descent(rig):
    client = FakeClient()
    be, pub, state = rig(client, ("enter", 0.0))
    be.stance_arms = state.msg["body_q"][15:29].copy()  # measured arms = the stance
    be.stance = (PLANNER, np.zeros(14, np.float32))  # taken over with open hands; they are closed now
    be.descend()
    assert [c["kind"] for c in client.calls] == ["hands"] and np.allclose(client.calls[0]["goal"], 0)
    assert "handback blend" in {e["phase"] for e in pub.log} and not be.pose
    client = FakeClient()
    be, pub, state = rig(client, ("enter", 0.0))
    be.stance_arms = state.msg["body_q"][15:29].copy()
    be.stance = (PLANNER, be.last_hands.copy())  # user 12-11: hands as taken over (closed): not opened, nothing planned
    be.descend()
    assert client.calls == [] and "handback blend" in {e["phase"] for e in pub.log}


@pytest.mark.parametrize("bad", ["stale", "nan"])
def test_descend_stance_check_needs_a_fresh_finite_state(rig, bad):
    """Arms at the stance, but the state is stale or has NaN arms: not "at the stance", fist + descent are planned."""
    be, _, state = rig(FakeClient(), ("enter", 0.0))
    be.stance_arms = state.msg["body_q"][15:29].copy()
    if bad == "nan":
        body = state.msg["body_q"].copy()
        body[15] = np.nan
        state.msg = {**state.msg, "body_q": body}
    else:
        state.frozen, state.t = True, time.monotonic() - 5.0
    planned = []
    be.plan_motion = lambda kind, goal: planned.append(kind)
    be.descend()
    assert planned == ["hands", "descent"]


def test_startup_sends_init_hands_even_when_zero(rig, tmp_path):
    client = FakeClient()
    be, _, state = rig(client, gate_dir=tmp_path, init_hands=np.zeros(14))
    fresh_takeover(be, state, tmp_path)
    be.take_over(0, 1)
    assert [c["kind"] for c in client.calls] == ["startup", "hands"]  # the startup ends with the fist
    assert np.allclose(client.calls[1]["goal"], 0)


def test_second_ctrl_c_in_cleanup_stops_sending(rig, capsys):
    client = FakeClient()
    be, pub, _ = rig(client, ("ctrl-c", 0.1))
    with pytest.raises(KeyboardInterrupt):
        be.finish()
    n = len(pub.log)
    time.sleep(0.1)
    assert len(pub.log) == n and not be.pose and client.calls == []
    assert not [e for e in pub.log if e["token"] is None]  # no stop and no PLANNER command
    out = capsys.readouterr().out
    assert "stopped sending" in out and "PLANNER" not in out


def test_gate_dir_refusals_raise_after_three_gates(rig):
    """R2: sims have no operator: three gate retries, then RuntimeError; inside descend() it is a forced exit."""
    client = FakeClient(*[(0.0, REFUSED, None)] * 8)
    be, pub, _ = rig(client, gate_dir=Path("/nonexistent"))
    with pytest.raises(RuntimeError, match="plan refused: .*too close"):
        be.descend()
    assert len(client.calls) == 4 and not be.pose
    assert not [e for e in pub.log if e["token"] is None]


@pytest.mark.parametrize("mode", ["drop", "exit", "kill"])
def test_debug_cut_modes(rig, monkeypatch, mode):
    killed = []
    monkeypatch.setattr(sb.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    be, pub, _ = rig(None, gate_dir=Path("/nonexistent"), cut=f"hands:{mode}")
    for _ in range(3):
        be.send(TOKEN0, CLOSED, "hold for operator")
    if mode == "kill":
        for _ in range(25):
            be.send(TOKEN0, CLOSED, "hands")
        assert killed == [(sb.os.getpid(), signal.SIGKILL)]
    elif mode == "exit":
        with pytest.raises(SystemExit) as e:
            for _ in range(30):
                be.send(TOKEN0, CLOSED, "hands")
        assert pub.closed and e.value.code in (0, None) and len(pub.log) == 28 and not be.pose
    else:
        t = threading.Thread(
            target=lambda: [be.send(TOKEN0, CLOSED, "hands") for _ in range(30)], daemon=True
        )
        t.start()
        time.sleep(0.3)
        assert pub.closed and t.is_alive() and len(pub.log) == 28


def cli_error(monkeypatch, capsys, *args) -> str:
    """The parser's error message (exit 2) for these arguments; never an unknown-flag error."""
    monkeypatch.setattr(sys, "argv", ["sonic_policy_streamer.py", *args])
    with pytest.raises(SystemExit) as e:
        sps.main()
    err = capsys.readouterr().err
    assert e.value.code == 2 and "unrecognized" not in err
    return err


def test_debug_cut_needs_gate_dir(monkeypatch, capsys):
    assert "--gate-dir" in cli_error(monkeypatch, capsys, "--debug-cut", "hands:exit")


def test_cli_exclusions(monkeypatch, capsys, tmp_path):
    plan = ["--plan-server", "tcp://ws:5591", "--init-pose", str(tmp_path / "i.npz")]
    assert "excludes" in cli_error(monkeypatch, capsys, *plan, "--table", "0.3,0.8", "--ready-pose", "r.npz")
    assert "go together" in cli_error(monkeypatch, capsys, *plan)
    assert "not metres" in cli_error(monkeypatch, capsys, *plan, "--table", "30,80")  # cm by mistake
    assert "excludes" in cli_error(monkeypatch, capsys, *plan, "--table", "0.3,0.8", "--start", "planner")


def test_cli_plan_server_needs_sonic_and_a_handoff_blend(monkeypatch, capsys, tmp_path):
    plan = ["--plan-server", "tcp://ws:5591", "--init-pose", str(tmp_path / "i.npz"), "--table", "0.3,0.8"]
    for extra in (["--backend", "decoupled"], ["--startup-tokens", "s.npz"], ["--handoff-blend-s", "0"]):
        assert "excludes" in cli_error(monkeypatch, capsys, *plan, *extra)


def test_cli_plan_server_is_sim_only_and_ends_on_the_planner(monkeypatch, capsys, tmp_path):
    """Robot guard: plan mode refuses without --gate-dir (no real-robot exit policy yet) and needs --end planner."""
    plan = ["--plan-server", "tcp://ws:5591", "--init-pose", str(tmp_path / "i.npz"), "--table", "0.3,0.8"]
    assert "sim-only (needs --gate-dir)" in cli_error(monkeypatch, capsys, *plan)
    err = cli_error(monkeypatch, capsys, *plan, "--gate-dir", str(tmp_path), "--end", "stop")
    assert "needs --end planner" in err


def yaw_quat(deg):
    h = np.radians(deg) / 2
    return np.array([np.cos(h), 0, 0, np.sin(h)])


def fresh_takeover(be, state, tmp_path):
    """The backend before take_over(0, 1): planner mode, nothing sent; the deploy reports the planner token."""
    (tmp_path / "settled.0").write_text("")
    state.msg = {**state.msg, "token_state": PLANNER.tolist()}
    be.takeover = be.stance_arms = be.planner = None
    be.last_sent = be.last_hands = None
    be.pose = False


def test_plan_mode_take_over(rig, tmp_path):
    client = FakeClient()
    be, pub, state = rig(client, gate_dir=tmp_path)
    fresh_takeover(be, state, tmp_path)
    state.change(0, 0.03)  # measured legs and yaw differ from nominal: the take-over keeps the measured ones
    state.msg = {**state.msg, "base_quat": yaw_quat(2.0)}
    be.take_over(0, 1)
    cmds = [i for i, e in enumerate(pub.log) if e["token"] is None]
    assert len(cmds) == 1 and pub.log[cmds[0]]["msg"] == sb.command_message(start=True, planner=False)
    pre = pub.log[: cmds[0]]  # R28: planner token with the measured (closed) hands before the switch
    assert len(pre) == 50 and all(
        e["phase"] == "planner token"
        and np.array_equal(e["token"], PLANNER)
        and np.allclose(e["hands"], CLOSED)
        for e in pre
    )
    assert "handoff blend" not in {e["phase"] for e in pub.log}
    assert [c["kind"] for c in client.calls] == ["startup", "hands"]
    first = client.calls[0]
    assert np.array_equal(first["held_token"], PLANNER) and np.allclose(first["state"]["hands_cmd"], CLOSED)
    assert np.allclose(be.takeover.legs, state.msg["body_q"][:12]) and abs(be.takeover.yaw - 2.0) < 1e-6
    assert (
        np.allclose(first["takeover"]["legs"], state.msg["body_q"][:12])
        and abs(first["takeover"]["yaw"] - 2.0) < 1e-6
    )
    assert np.allclose(be.stance_arms, 0.1) and np.allclose(client.calls[0]["goal"], INIT_ARMS)
    assert be.pose and be.at_ready and max_gap(pub.log) <= 0.030 and not pub.overlap


def moving_finger(rate, stop_s=np.inf, until=lambda: False):
    """hands_fn: right finger slot 10 closes at rate rad/s from the first call for stop_s, then stays; None once until()."""
    t0 = []

    def fn():
        if until():
            return None
        t0[:] = t0 or [time.monotonic()]
        h = CLOSED.copy()
        h[10] += rate * min(time.monotonic() - t0[0], stop_s)
        return h

    return fn


def test_take_over_waits_for_the_hands_to_settle(rig, tmp_path):
    """User 12-11: a finger still closing at the take-over (3 of 14 deploy-sim runs): the planner token is held until the
    measured hands change < 0.01 rad over 0.5 s (<= 3 s), then hands_cmd = the settled hands; no refusal."""
    client = FakeClient()
    be, pub, state = rig(client, gate_dir=tmp_path)
    fresh_takeover(be, state, tmp_path)
    state.hands_fn = moving_finger(0.2, 1.0, until=lambda: be.pose)  # after the switch the hands follow the command
    settled = CLOSED.copy()
    settled[10] += 0.2
    be.take_over(0, 1)
    cmd = next(i for i, e in enumerate(pub.log) if e["token"] is None)
    pre = pub.log[:cmd]
    assert all(e["phase"] == "planner token" and np.array_equal(e["token"], PLANNER) for e in pre)
    assert 1.4 <= len(pre) / 50 <= 2.0 and np.allclose(pre[-1]["hands"], settled, atol=1e-6)
    assert np.allclose(be.stance[1], settled, atol=1e-6)
    assert [c["kind"] for c in client.calls] == ["startup", "hands"]
    assert np.allclose(client.calls[0]["state"]["hands_cmd"], settled, atol=1e-6)


def test_take_over_hands_never_settle_refused_after_3s(rig, tmp_path):
    """A finger that never stops: after 3 s of planner ticks with the hands measured at the start, the take-over refuses
    before the POSE switch (review 12-11: a finger swinging back near its start must not pass the later check)."""
    client = FakeClient()
    be, pub, state = rig(client, gate_dir=tmp_path)
    fresh_takeover(be, state, tmp_path)
    state.hands_fn = moving_finger(0.2)
    with pytest.raises(RuntimeError, match="hands not settled at the take-over"):
        be.take_over(0, 1)
    assert not [e for e in pub.log if e["token"] is None] and not be.pose
    assert len(pub.log) == 150 and pub.log[-1]["t"] - pub.log[0]["t"] <= 3.0
    assert all(np.allclose(e["hands"], CLOSED, atol=0.01) for e in pub.log) and client.calls == []


def test_take_over_refuses_a_stale_state(rig, tmp_path):
    client = FakeClient()
    be, pub, state = rig(client, gate_dir=tmp_path)
    fresh_takeover(be, state, tmp_path)
    state.latest()
    state.frozen, state.t = True, time.monotonic() - 1.0
    with pytest.raises(RuntimeError, match="old at the take-over"):
        be.take_over(0, 1)
    assert not [e for e in pub.log if e["token"] is None] and not be.pose and client.calls == []


def test_hands_not_settled_goes_to_gate(rig, capsys):
    be, pub, state = rig(FakeClient(), ("ctrl-c", 0.1))
    state.stuck = True  # the measured hands stay closed
    with pytest.raises(KeyboardInterrupt):
        be.plan_motion("hands", np.zeros(14))
    phases = [e["phase"] for e in pub.poses()]
    assert phases.count("hands settle") == sb.HANDS_SETTLE_TICKS and phases[-1] == "hold for operator"
    assert "hands did not settle" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["fps", "client", "state"])
def test_unusable_reply_client_or_state_goes_to_gate(rig, capsys, case):
    """A reply at another rate than the gate simulated, a client that cannot be made, a malformed state message: each
    is a reason at the operator gate, never a played motion or an exception out of plan_motion."""
    client = FakeClient((0.05, lambda req: {**reply(req), "fps": 20.0}, None))
    be, pub, state = rig(client, ("ctrl-c", 0.1))
    if case == "client":
        be.make_client = lambda: (_ for _ in ()).throw(RuntimeError("no zmq here"))
    if case == "state":
        state.msg = {k: v for k, v in state.msg.items() if k != "base_quat"}
    with pytest.raises(KeyboardInterrupt):
        be.plan_motion("startup", INIT_ARMS)
    out = capsys.readouterr().out
    assert only_held(pub)
    assert {"fps": "need 30", "client": "no zmq here", "state": "bad state"}[case] in out
    assert "no reply" not in out


@pytest.mark.parametrize("mode", ["drop", "exit", "kill"])
def test_debug_cut_on_holding(rig, monkeypatch, mode):
    """R29: holding() thread ticks count as phase "holding", so a gate-dir run can cut a still hold (during an RPC)."""
    killed, exited = [], []
    monkeypatch.setattr(sb.os, "kill", lambda pid, sig: killed.append(sig))
    monkeypatch.setattr(sb.os, "_exit", lambda code: exited.append(code))
    be, pub, _ = rig(FakeClient((1.0, reply, None)), gate_dir=Path("/nonexistent"), cut=f"holding:{mode}")
    t = threading.Thread(target=be.plan_motion, args=("hands", np.zeros(14)), daemon=True)
    t.start()
    time.sleep(1.6)
    holding = [e for e in pub.log if e["phase"] == "holding"]
    if mode == "kill":
        assert killed == [signal.SIGKILL] and len(holding) > 25
    else:
        assert len(holding) == 25 and len(pub.log) == 25 and pub.closed and not be.pose and t.is_alive()
        assert exited == ([0] if mode == "exit" else [])


def test_planner_message_matches_gear_sonic():
    """The 'planner' topic bytes are gear_sonic build_planner_message's (idle, VR 3-point, Dex3 hands)."""
    gs = pytest.importorskip("gear_sonic.utils.teleop.zmq.zmq_planner_sender")
    hands, pos, quat = np.arange(14) / 10, np.arange(9) / 7, np.arange(12) / 11
    ours = sb.planner_message(hands, pos, quat)
    ref = gs.build_planner_message(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0, -1.0, left_hand_position=list(hands[:7]),
                                   right_hand_position=list(np.asarray(hands[7:])[sb.RIGHT_ORDER]),
                                   vr_3pt_position=list(pos), vr_3pt_orientation=list(quat))  # fmt: skip
    assert ours == ref


def test_return_captures_the_deploy_token_at_the_init_pose(rig):
    """User 12-14 (Tips tokcap method): after a path to the init pose with hold_vr, the streamer switches to PLANNER,
    sends VR_REARM_TICKS planner messages without VR then with the VR 3-point for --hold-capture-s, reads token_state,
    switches back to POSE and holds that token; a hands path does not capture."""
    vr = [list(np.linspace(0, 0.8, 9)), [1.0, 0, 0, 0] * 3]

    def rep(req):
        r = reply(req)
        r["stats"]["hold_vr"] = vr
        return r

    client = FakeClient((0.0, rep, None), (0.0, rep, None))
    be, pub, state = rig(client)
    be.a.hold_capture_s = 0.2
    captured = np.full(64, 0.25)
    state.msg = {**state.msg, "token_state": captured.tolist()}
    be.plan_motion("return", INIT_ARMS)
    msgs = [e["msg"] for e in pub.log]
    on = msgs.index(sb.command_message(start=True, planner=True))
    off = msgs.index(sb.command_message(start=True, planner=False), on)
    planner = msgs[on + 1 : off]
    assert len(planner) == sb.VR_REARM_TICKS + 10 and all(m.startswith(b"planner") for m in planner)
    assert all(b"vr_position" not in m for m in planner[: sb.VR_REARM_TICKS])
    assert all(b"vr_position" in m for m in planner[sb.VR_REARM_TICKS :])
    assert planner[-1] == sb.planner_message(be.last_hands, *vr)
    assert np.allclose(pub.log[off + 1]["token"], captured) and np.allclose(be.rest_token, captured) and be.pose
    be.a.hold_capture_s = 0.0  # off: no capture
    n = len(pub.log)
    be.plan_motion("return", INIT_ARMS)
    assert sb.command_message(start=True, planner=True) not in [e["msg"] for e in pub.log[n:]]


def test_capture_without_token_state_raises_in_planner_mode(rig):
    client = FakeClient((0.0, lambda req: {**reply(req), "stats": {"gated": True, "hold_vr": [[0.1] * 9, [1.0, 0, 0, 0] * 3]}}, None))
    be, pub, state = rig(client)
    be.a.hold_capture_s = 0.1
    with pytest.raises(RuntimeError, match="no fresh 64D token_state"):
        be.plan_motion("return", INIT_ARMS)
    assert not be.pose and pub.log[-1]["msg"].startswith(b"planner")
