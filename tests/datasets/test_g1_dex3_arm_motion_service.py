import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

import msgpack
import numpy as np
import pytest
import zmq

EXAMPLES = Path(__file__).parents[2] / "examples" / "g1_dex3_training"
sys.path.insert(0, str(EXAMPLES))
from arm_motion_service import PlanClient, pack_arrays, unpack_arrays  # noqa: E402

HAS_SCENE = Path(
    f"{os.environ.get('GEAR_ROOT', '/nonexistent')}/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
).exists()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# the init pose of the saved 20 cm session request (see test_g1_dex3_arm_motion_planner.INIT_LIFT_ARMS)
INIT_LIFT_ARMS = np.array(
    [0.028589, 0.940533, -0.246129, -0.279386, -1.543838, -0.053397, -0.002031]
    + [0.000848, -1.023279, 0.302403, -0.236199, 1.616203, -0.064572, 0.111614]
)


class FakeServer:
    """REP thread: reply(req) -> dict to send back, after delay_s."""

    def __init__(self, port, reply=lambda r: {"request_id": r["request_id"], "ok": True}, delay_s=0.0):
        self.port, self.reply, self.delay_s = port, reply, delay_s
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        time.sleep(0.1)

    def run(self):
        sock = zmq.Context.instance().socket(zmq.REP)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(f"tcp://127.0.0.1:{self.port}")
        while not self.stop.is_set():
            if sock.poll(50):
                req = unpack_arrays(msgpack.unpackb(sock.recv(), raw=False))
                time.sleep(self.delay_s)
                sock.send(msgpack.packb(pack_arrays(self.reply(req)), use_bin_type=True))
        sock.close()

    def close(self):
        self.stop.set()
        self.thread.join()


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.port = free_port()
        self.addr = f"tcp://127.0.0.1:{self.port}"
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.close()

    def serve(self, **kw):
        self.servers.append(FakeServer(self.port, **kw))
        return self.servers[-1]

    def test_roundtrip_arrays(self):
        self.serve(reply=lambda r: {"request_id": r["request_id"], "ok": True, "arms": r["goal"] * 2})
        goal = np.arange(14, dtype=np.float32).reshape(1, 14)
        rep = PlanClient(self.addr).plan(kind="startup", goal=goal)
        self.assertEqual(rep["arms"].shape, (1, 14))
        self.assertEqual(rep["arms"].dtype, np.float32)
        np.testing.assert_array_equal(rep["arms"], goal * 2)

    def test_timeout_returns_none_and_recreates_socket(self):
        server = self.serve(delay_s=0.5)
        client = PlanClient(self.addr, timeout_s=0.1)
        self.assertIsNone(client.plan(kind="startup"))
        self.assertIsNone(client.sock)
        server.close()
        self.serve(reply=lambda r: {"request_id": r["request_id"], "ok": True, "tag": "second"})
        client.timeout_s = 2.0
        self.assertEqual(client.plan(kind="startup")["tag"], "second")

    def test_caller_request_id(self):
        self.serve()
        self.assertEqual(PlanClient(self.addr).plan(request_id=7, kind="startup")["request_id"], 7)

    def test_mismatched_request_id_dropped(self):
        self.serve(reply=lambda r: {"request_id": r["request_id"] + 1, "ok": True})
        t0 = time.monotonic()
        self.assertIsNone(PlanClient(self.addr, timeout_s=0.3).plan(kind="startup"))
        self.assertGreaterEqual(time.monotonic() - t0, 0.29)

    def test_reconnect_after_server_restart(self):
        client = PlanClient(self.addr, timeout_s=1.0)
        server = self.serve()
        self.assertTrue(client.plan(kind="startup")["ok"])
        server.close()
        self.assertIsNone(PlanClient(self.addr, timeout_s=0.2).plan(kind="startup"))  # nobody home
        self.assertIsNone(
            client.plan(
                kind="startup",
            )
        )  # the old socket times out too
        self.serve()
        self.assertTrue(client.plan(kind="startup")["ok"])

    def test_garbage_reply_is_dropped_not_raised(self):
        for bad in (
            b"\xc1junk",
            msgpack.packb([1, 2]),
            msgpack.packb({"request_id": 1, "a": {"b": b"abc", "shape": [5]}}),
        ):
            port = free_port()

            def run(port=port, bad=bad):
                sock = zmq.Context.instance().socket(zmq.REP)
                sock.setsockopt(zmq.LINGER, 0)
                sock.bind(f"tcp://127.0.0.1:{port}")
                sock.poll(2000) and (sock.recv(), sock.send(bad))
                sock.close()

            threading.Thread(target=run, daemon=True).start()
            time.sleep(0.1)
            client = PlanClient(f"tcp://127.0.0.1:{port}", timeout_s=0.3)
            self.assertIsNone(client.plan(kind="startup"))
            self.assertIsNone(client.sock)

    def test_unpacked_arrays_writable(self):
        a = unpack_arrays(pack_arrays(np.zeros(3)))
        a[0] = 1.0

    def test_default_timeout(self):
        self.assertEqual(PlanClient(self.addr).timeout_s, 40.0)

    def test_client_import_needs_no_planner(self):
        code = (
            f"import sys; sys.path.insert(0, {str(EXAMPLES)!r})\n"
            "sys.modules['mujoco'] = None; sys.modules['mink'] = None\n"
            "import arm_motion_service\n"
            "assert 'arm_motion_planner' not in sys.modules\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)


@unittest.skipUnless(HAS_SCENE, "GEAR_ROOT has no scene_43dof.xml")
class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pytest.importorskip("mink")
        import arm_motion_service as svc
        from sonic_roundtrip_audit import DEFAULT
        from sonic_table_startup import STANCE_ARMS

        cls.DEFAULT, cls.STANCE = DEFAULT, STANCE_ARMS
        port = free_port()
        # protocol tests: no closed-loop gate (tested in test_g1_dex3_closed_loop_gate)
        threading.Thread(target=svc.serve, args=(port,), kwargs={"gate": False}, daemon=True).start()
        cls.client = PlanClient(f"tcp://127.0.0.1:{port}", timeout_s=40.0)
        for _ in range(100):  # the encoder loads first
            if cls.client.ping():
                break
            time.sleep(0.2)

    def request(self, kind="hands", **over):
        import dataclasses

        from arm_motion_planner import Limits, TableBox

        body = self.DEFAULT.copy()
        body[15:29] = self.STANCE
        req = {
            "kind": kind,
            "state": {
                "body_q": body,
                "hands_meas": np.zeros(14),
                "hands_cmd": np.zeros(14),
                "base_quat": np.array([1.0, 0, 0, 0]),
                "age_s": 0.05,
            },
            "goal": np.load(EXAMPLES / "ready_pose_261020_ep76.npz")["state"][14:],  # a valid hand pose
            "table": dataclasses.asdict(TableBox.from_gap(0.20)),
            "takeover": {"legs": body[:12], "yaw": 0.0},
            "limits": dataclasses.asdict(Limits()),
            "held_token": np.zeros(64),
        }
        return {**req, **over}

    def test_limits_refused_then_good_request_answered(self):
        loose = self.request(limits={**self.request()["limits"], "margin": 0.0001, "v_max": 5.0})
        rep = self.client.plan(**loose)
        self.assertFalse(rep["ok"])
        self.assertIn("limits", rep["reason"])
        bad_limits = self.request(limits={"margin": float("nan")})
        self.assertIn("limits", self.client.plan(**bad_limits)["reason"])

    def test_malformed_then_good(self):
        for bad in (
            self.request(kind="fly"),
            self.request(goal=np.zeros(3)),
            self.request(state={"body_q": 1}),
            self.request(table={"near_x": "far"}),
            self.request(table={"near_x": 0.23, "top_z": 0.8}),
            self.request(takeover={}),
            self.request(held_token=np.zeros(3)),
        ):
            rep = self.client.plan(**bad)
            self.assertFalse(rep["ok"])
            self.assertTrue(rep["reason"])
        self.assertFalse(self.client._ask({"op": "nonsense", "request_id": 1})["ok"])
        sock = self.client.sock  # raw garbage: still answered
        sock.send(b"\xc1not msgpack")
        self.assertTrue(sock.poll(5000), "server did not answer garbage bytes")
        self.assertFalse(msgpack.unpackb(sock.recv(), raw=False)["ok"])
        rep = self.client.plan(**self.request())
        self.assertTrue(rep["ok"], rep["reason"])
        self.assertEqual(rep["stats_note"], "min_* are lower bounds (capped above thresholds)")
        self.assertIs(rep["stats"]["gated"], False)  # R25: --no-gate replies are never marked gated
        self.assertEqual(rep["arms"].shape[1], 14)

    def test_startup_and_hands_within_timeout(self):
        t0 = time.monotonic()
        body = self.DEFAULT.copy()
        st = self.request("startup", goal=INIT_LIFT_ARMS)  # a pose that clears the margin with the fist
        st["state"]["body_q"] = body
        st["takeover"]["legs"] = body[:12]
        rep = self.client.plan(**st)
        self.assertTrue(rep["ok"], rep["reason"])
        self.assertEqual(rep["tokens"].shape[1], 64)
        self.assertLess(time.monotonic() - t0, 15.0)

    def test_allow_v_max_passed_to_planner(self):
        import arm_motion_service as svc

        fast = self.request(limits={**self.request()["limits"], "v_max": 2.0})
        self.assertIn("looser", self.client.plan(**fast)["reason"])  # default server: 1.0 cap
        port = free_port()
        threading.Thread(target=svc.serve, args=(port, 2.0), kwargs={"gate": False}, daemon=True).start()
        client = PlanClient(f"tcp://127.0.0.1:{port}", timeout_s=40.0)
        for _ in range(100):
            if client.ping():
                break
            time.sleep(0.2)
        self.assertNotIn("limits", client.plan(**fast)["reason"])


def test_sim_feet_tol_caps_only_when_set(monkeypatch):
    """User 12-14: --sim-feet-tol (deploy sim) raises the caps of the feet and yaw limits; without it they stay strict."""
    import dataclasses

    import arm_motion_planner as amp

    loose = {**dataclasses.asdict(amp.Limits()), "feet_tol_m": 0.10, "feet_tol_deg": 30.0, "takeover_yaw_deg": 45.0}
    assert len([p for p in amp.limits_problems(loose) if "looser" in p]) == 3
    monkeypatch.setattr(amp, "SIM_CAPS", {"feet_tol_m": 0.10, "feet_tol_deg": 30.0, "takeover_yaw_deg": 45.0})
    assert amp.limits_problems(loose) == []
    assert amp.limits_problems({**loose, "feet_tol_m": 0.2})  # still capped
