"""Lockstep handover trials in Arena (`g1_sonic_handover`), judged like sim_trials.py.

Each trial: env reset (robot standing at the deploy's default pose), 5 s settle on the planner token, the case placed
20 cm in front of the torso and the bottle at its seeded spot (isaac_scene.sample_bottle_xy), then a controller supplies
one sonic78 action per 50 Hz control step while handover_success.Judge watches (early verdict -> the episode ends as an
"operator stop"); after the episode the streamer's finish sequence (1 s blend out, 2 s hold, 2 s handback) is played
and judged too, then Judge.final gives the verdict.

Controllers
  replay  plays a reference run's logged ticks (its streamer.npz: tokens and hands as sent) with the bottle pinned
          (--bottle x,y); the contact-physics check against the 5.1 harness's bottle-grid replays. --freeze_lift_cm C:
          at lift_tick (the bottle's lowest point >= C - 1 cm above the case top, before the finish blend-out starts)
          keep sending that tick's token and hands for --freeze_ticks, then stop; no lift by then: lift_shortfall,
          no freeze. ctl_* in the trial npz: per watched tick (= det_* row) the sent token, hands and whether frozen;
          lift_tick, window_end (exclusive), support_z, outcome.
  policy  sonic_policy_streamer.py's episode logic in sim time against sonic_policy_server.py (RemotePolicy):
          --start planner (rest on the planner token), --hold-rest-s, first chunk after --latency-s of rest ticks,
          1 s blend in, replan every --replan-s with chunks applied --latency-s after their observation (cross-fade
          --chunk-blend-s or --chunk-anchor-s via the streamer's ChunkResampler), token slew limit, arm watchdog,
          --duration-s. The policy sees the head camera (15 fps, optional COMPOSITE_BG), JPEG'd as the camera server
          does, and the 28-D state of the deploy's g1_debug message. Inference costs no sim time: --latency-s models it.

Run in the Arena container (arena_run.sh), e.g.
  python /code/arena_sonic/handover_trials.py --mode policy --policy_server tcp://HOST:PORT --trials 20 \
      --out /eval/handover/groot_he --enable_cameras --device cpu g1_sonic_handover
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

TICK = 0.02
SETTLE_TICKS = 250  # 5 s on the planner token (the deploy's planner stance before settled.i)
# the 5.1 harness robot's mean settled pose (12 grid replays: x 0.002-0.014, y -0.015..-0.006, yaw 0.1-2.1 deg); case and
# bottle positions are given in that run's world and placed in the same pose relative to this robot
REF_ROOT = (0.010, -0.009, np.radians(1.5))
GAP_M = 0.20
TASK_FILE = Path(__file__).resolve().parent.parent / "tasks" / "handover_bottle.json"


def add_args(p):
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=["replay", "policy"], required=True)
    p.add_argument("--ref_run", help="replay: reference run dir (streamer.npz)")
    p.add_argument("--bottle", help="x,y: pinned bottle (world, m); default: seeded draw per trial")
    p.add_argument(
        "--bottle_center", default="0.3675,-0.005", help="random placements: centre x,y (run_random.sh)"
    )
    p.add_argument(
        "--bottle_jitter", default="0.0525,0.115", help="random placements: +-x,+-y (run_random.sh)"
    )
    p.add_argument(
        "--ref_root",
        help="x,y,yaw_deg: the reference robot's settled pelvis pose (default: REF_ROOT, the mean)",
    )
    p.add_argument(
        "--freeze_lift_cm", type=float, default=0.0, help="replay: hold test at this lift (0 = off)"
    )
    p.add_argument("--freeze_ticks", type=int, default=100)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--first_trial", type=int, default=0)
    p.add_argument(
        "--trial_seed", type=int, default=0, help="trial i draws its bottle with seed trial_seed + i"
    )
    p.add_argument("--planner_ref", default="/g1_isaac_eval/parity_imufix/WBC_I28_ep27_r0/streamer.npz",
                   help="streamer.npz whose 'planner token' phase gives the standing token")  # fmt: skip
    # sonic_policy_streamer.py options, defaults = robot session s07 (the 5.1 harness's randomized runs)
    p.add_argument("--policy_server")
    p.add_argument("--policy_timeout_s", type=float, default=30.0)
    p.add_argument("--task", default="pick drink bottle from the table and handover")
    p.add_argument("--policy_fps", type=float, default=50.0)
    p.add_argument("--latency_s", type=float, default=0.19, help="sim time from observation to chunk use (5.1 runs: median 0.17-0.20 s)")  # fmt: skip
    p.add_argument("--replan_s", type=float, default=0.4)
    p.add_argument("--chunk_blend_s", type=float, default=0.3)
    p.add_argument("--chunk_anchor_s", type=float, default=0.0)
    p.add_argument("--hold_rest_s", type=float, default=1.5)
    p.add_argument("--duration_s", type=float, default=30.0)
    p.add_argument("--max_token_step", type=float, default=0.05)
    p.add_argument("--max_arm_speed", type=float, default=6.0)
    p.add_argument("--arm_range_margin", type=float, default=0.15)
    p.add_argument("--dex3_right_order", choices=["dataset", "swap"], default="dataset")
    p.add_argument("--grasp_mode", choices=["physical", "assisted"], default="physical",
                   help="assisted: weld the bottle to the holding hand (assisted_grasp.py, WS2; physical grasp: #66)")  # fmt: skip
    p.add_argument("--jpeg_quality", type=int, default=90)
    p.add_argument(
        "--save_frames", type=int, default=0, help="keep the head frame (as the policy gets it) every N ticks"
    )


class Sim:
    """The Arena env seen as the deploy + scene: state readers, object placement, one control step per action."""

    def __init__(self, env, args):
        import warp as wp
        from sim_scene import HANDS
        from sonic_roundtrip_audit import BODY_NAMES
        from stream_backends import RIGHT_SWAP

        self.wp, self.env, self.u, self.a = wp, env, env.unwrapped, args
        sc = self.u.scene
        self.robot, self.bottle, self.case, self.feet = sc["robot"], sc["bottle"], sc["case"], sc["feet"]
        self.cam = sc["head_cam"] if "head_cam" in sc.keys() else None  # noqa: SIM118 (InteractiveScene has no __contains__)
        jn, bn = list(self.robot.joint_names), list(self.robot.body_names)
        self.body_ids = [jn.index(n) for n in BODY_NAMES]
        slots = (
            "thumb_0",
            "thumb_1",
            "thumb_2",
            "middle_0",
            "middle_1",
            "index_0",
            "index_1",
        )  # Dex3 slot order
        self.slot_ids = [[jn.index(f"{s}_hand_{j}_joint") for j in slots] for s in ("left", "right")]
        self.hand_ids = [jn.index(n) for n in HANDS]
        self.palm_ids = [
            [bn.index(f"{s}_hand_{f}_0_link") for f in ("index", "middle")] for s in ("left", "right")
        ]
        self.wrist_ids = [bn.index(f"{s}_wrist_yaw_link") for s in ("left", "right")]
        self.torso_id, self.pelvis_id = bn.index("torso_link"), bn.index("pelvis")
        self.foot_ids = [bn.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
        self.origin = self.u.scene.env_origins[0].cpu().double().numpy()
        # policy hands (dataset order) -> deploy slots -> the action term's HANDS order
        self.right_order = np.arange(7) if args.dex3_right_order == "dataset" else RIGHT_SWAP
        self.right_swap = RIGHT_SWAP
        self.ref_root = REF_ROOT
        if args.ref_root:
            x, y, yaw = (float(v) for v in args.ref_root.split(","))
            self.ref_root = (x, y, np.radians(yaw))
        self.stance = self.ref_root  # WS4: the pose the case and bottle are placed for (reference world)
        self.t, self.dev = 0.0, self.u.device
        self.bg = None
        self.assist, self.last_hands = None, np.zeros(14)
        if getattr(args, "grasp_mode", "physical") == "assisted":
            from assisted_grasp import AssistedGrasp

            self.assist = AssistedGrasp(env, "bottle")

    # ---- state
    def _t(self, x):
        return self.wp.to_torch(x)[0].cpu().double().numpy()

    def joints(self):
        return self._t(self.robot.data.joint_pos)

    def g1_debug_state(self) -> np.ndarray:
        """stream_backends.observation_state of the deploy's g1_debug: arms + left Dex3 slots + right slots (ordered)."""
        q = self.joints()
        arms = q[self.body_ids][15:29]
        left, right = q[self.slot_ids[0]], q[self.slot_ids[1]]
        return np.concatenate([arms, left, right[self.right_order]]).astype(np.float32)

    def pelvis(self):
        p, q = self._t(self.robot.data.body_link_pos_w), self._t(self.robot.data.body_link_quat_w)
        return p[self.pelvis_id] - self.origin, q[self.pelvis_id][[3, 0, 1, 2]]

    def palms(self):
        p = self._t(self.robot.data.body_link_pos_w)
        return np.stack([p[ids].mean(0) for ids in self.palm_ids]) - self.origin

    def bottle_state(self):
        return self._t(self.bottle.data.root_link_pos_w) - self.origin, self._t(
            self.bottle.data.root_link_quat_w
        )[[3, 0, 1, 2]]

    def bottle_low_z(self) -> float:
        """The bottle's lowest point (env frame), as HoldDetector computes it."""
        import isaac_scene as isc

        b, (w, x, y, z) = self.bottle_state()
        cos_t = abs(1 - 2 * (x * x + y * y))
        return float(b[2] - (isc.BOTTLE_H / 2 * cos_t + isc.BOTTLE_R * np.sqrt(max(0.0, 1 - cos_t * cos_t))))

    def floor_contacts(self) -> int:
        f = self.wp.to_torch(self.feet.data.net_forces_w)[0].cpu().numpy()
        return int((np.linalg.norm(f, axis=-1) > 1.0).sum())

    def record(self, rec: dict, phase: str):
        q = self._t(self.robot.data.body_link_quat_w)
        pel, pq = self.pelvis()
        b, bq = self.bottle_state()
        jq = self.joints()

        def rot(i):
            from isaac_scene import quat_wxyz_to_matrix

            return quat_wxyz_to_matrix(q[i][[3, 0, 1, 2]])

        rec.setdefault("t", []).append(self.t)
        rec.setdefault("phase", []).append(phase)
        rec.setdefault("body_q", []).append(jq[self.body_ids])
        rec.setdefault("hand_q", []).append(jq[self.hand_ids])
        rec.setdefault("pelvis", []).append(np.r_[pel, pq])
        rec.setdefault("palm", []).append(self.palms())
        rec.setdefault("wrist_R", []).append([rot(i) for i in self.wrist_ids])
        rec.setdefault("torso_R", []).append(rot(self.torso_id))
        rec.setdefault("bottle_pos", []).append(b)
        rec.setdefault("bottle_quat", []).append(bq)
        rec.setdefault("floor_contacts", []).append(self.floor_contacts())
        rec.setdefault("feet", []).append(
            self._t(self.robot.data.body_link_pos_w)[self.foot_ids] - self.origin
        )
        # full state for the WS2 source demos (articulation joint order: joint_names in the trial npz)
        d = self.robot.data
        rec.setdefault("joint_pos", []).append(jq)
        rec.setdefault("joint_vel", []).append(self._t(d.joint_vel))
        rec.setdefault("root_pose", []).append(
            np.r_[self._t(d.root_link_pos_w) - self.origin, self._t(d.root_link_quat_w)]
        )
        rec.setdefault("root_vel", []).append(self._t(d.root_link_vel_w))
        bp = self._t(d.body_link_pos_w)
        rec.setdefault("wrist_pose", []).append(
            [np.r_[bp[i] - self.origin, q[i]] for i in self.wrist_ids]
        )  # xyzw
        rec.setdefault("bottle_vel", []).append(self._t(self.bottle.data.root_link_vel_w))

    def hold_detectors(self) -> dict | None:
        """Per-hand HoldDetector on the bottle, started now (after placement: the support is where it stands)."""
        from arena_sonic.g1_robot import SIDES, HoldDetector

        if "bottle_touch" not in self.u.scene.keys():  # noqa: SIM118
            return None
        holds = {s: HoldDetector(self.env, s, "bottle") for s in SIDES}
        for h in holds.values():
            h.reset()
        return holds

    def record_hold(self, rec: dict, holds: dict | None):
        """det_* per watched tick: finger + case force columns (N), touching/grasped per hand (left, right), deepest
        finger penetration and the case separation (m, last substep), bottle lowest point (z, env frame)."""
        from arena_sonic.g1_robot import max_penetration_m, min_separation_m, touch_forces
        from arena_sonic.handover import CASE_COL

        if holds is None:
            return
        states = [h.update() for h in holds.values()]
        if self.assist is not None:
            self.assist.decide([bool(t[0]) for t, _ in states], self.last_hands)
            rec.setdefault("det_attached", []).append([self.assist.attached(s) for s in (0, 1)])
        rec.setdefault("det_t", []).append(self.t)
        rec.setdefault("det_force", []).append(touch_forces(self.env, "bottle")[0].cpu().numpy())
        rec.setdefault("det_touching", []).append([bool(t[0]) for t, _ in states])
        rec.setdefault("det_grasped", []).append([bool(g[0]) for _, g in states])
        rec.setdefault("det_penetration_m", []).append(float(max_penetration_m(self.env, "bottle")[0]))
        rec.setdefault("det_case_sep_m", []).append(
            float(min_separation_m(self.env, "bottle", [CASE_COL])[0])
        )
        rec.setdefault("det_bottle_low_z", []).append(float(next(iter(holds.values())).low_z()[0]))

    # ---- camera
    def image(self, jpeg: bool = False):
        """The head frame as the policy receives it: RGB render (composited over COMPOSITE_BG), JPEG'd by the camera
        server and decoded by the streamer (both without colour conversion)."""
        import os

        import cv2
        from isaac_scene import composite

        out = self.cam.data.output
        rgb = out["rgb"][0, ..., :3].cpu().numpy()
        if os.environ.get("COMPOSITE_BG"):
            if self.bg is None:
                self.bg = np.load(os.environ["COMPOSITE_BG"])
            seg = out["instance_id_segmentation_fast"][0, ..., 0].cpu().numpy()
            info = self.cam.data.info
            labels = (info[0] if isinstance(info, list) else info)["instance_id_segmentation_fast"][
                "idToLabels"
            ]
            rgb = composite(rgb, seg, labels, self.bg)
        _, jpg = cv2.imencode(
            ".jpg", np.ascontiguousarray(rgb), [int(cv2.IMWRITE_JPEG_QUALITY), self.a.jpeg_quality]
        )
        return jpg.tobytes() if jpeg else cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    # ---- placement
    def _pose(self, obj, xyz, quat_xyzw=(0.0, 0.0, 0.0, 1.0)):
        import torch

        pose = torch.tensor(
            [[*(np.asarray(xyz) + self.origin), *quat_xyzw]], dtype=torch.float32, device=self.dev
        )
        obj.write_root_pose_to_sim(pose)
        if obj is self.bottle:
            obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))

    def park(self):
        from arena_sonic.handover import PARK_BOTTLE, PARK_CASE

        if self.assist is not None:  # a weld left from the previous trial would carry the parked bottle
            self.assist.reset()
        self._pose(self.case, PARK_CASE)
        self._pose(self.bottle, PARK_BOTTLE)

    def place_case(self) -> float:
        """isaac_scene.place_table for the reference robot (near edge GAP_M + 8 cm in front of its root, squared to its
        world), placed relative to this robot. Returns the near edge's x in the reference world."""
        import isaac_scene as isc

        edge = self.ref_root[0] + 0.08 + GAP_M
        xy, dyaw = self.from_ref([edge + isc.CASE[0] / 2, self.ref_root[1]])
        self._pose(self.case, (xy[0], xy[1], isc.CASE[2] / 2), (0.0, 0.0, np.sin(dyaw / 2), np.cos(dyaw / 2)))
        return float(edge)

    def place_bottle(self, xy_ref, yaw=None):
        """Upright at xy_ref (reference world). yaw None: identity orientation (WS1/WS2); a yaw [rad] turns the bottle
        by it in the reference world, so by yaw plus the reference-to-robot yaw here."""
        import isaac_scene as isc

        xy, dyaw = self.from_ref(xy_ref)
        q = (
            (0.0, 0.0, 0.0, 1.0)
            if yaw is None
            else (0.0, 0.0, np.sin((yaw + dyaw) / 2), np.cos((yaw + dyaw) / 2))
        )
        self._pose(self.bottle, (xy[0], xy[1], isc.TABLE_TOP_Z + isc.BOTTLE_H / 2), q)
        return xy

    def root_pose2d(self):
        """(x, y, yaw) of the pelvis."""
        pel, (w, x, y, z) = self.pelvis()
        return pel[0], pel[1], float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def from_ref(self, xy):
        """A point of the reference run's world, in the same pose relative to this robot as to a robot standing at
        self.stance (default: the reference robot's root; WS4 teleports by moving the scene, not the robot)."""
        rx, ry, ryaw = self.stance
        ax, ay, ayaw = self.root_pose2d()
        c, s = np.cos(-ryaw), np.sin(-ryaw)
        rel = np.array([c * (xy[0] - rx) - s * (xy[1] - ry), s * (xy[0] - rx) + c * (xy[1] - ry)])
        c, s = np.cos(ayaw), np.sin(ayaw)
        return np.array([ax + c * rel[0] - s * rel[1], ay + s * rel[0] + c * rel[1]]), ayaw - ryaw

    # ---- step
    def step(self, token, hands_dataset):
        """One control step; hands in the policy's (dataset) order go out as the deploy would map them."""
        import torch

        h = np.asarray(hands_dataset, np.float32)
        hands = term_hands(h, self.a.dex3_right_order)
        act = torch.as_tensor(np.r_[np.asarray(token, np.float32), hands], device=self.dev)[None]
        self.env.step(act)
        self.last_hands = h
        if self.assist is not None:
            self.assist.apply()
        self.t += TICK


def term_hands(hands_dataset, right_order: str) -> np.ndarray:
    """14 hands in the policy's (dataset) order -> the action term's HANDS order, as the deploy maps them: the right
    hand goes out in --dex3-right-order, then comm slots (thumb, middle, index) -> HANDS (thumb, index, middle).
    For dataset-order hands `swap` is the identity; `dataset` swaps the right index and middle."""
    from stream_backends import RIGHT_SWAP

    h = np.asarray(hands_dataset, np.float32)
    right_slots = h[7:][RIGHT_SWAP if right_order == "swap" else np.arange(7)]
    return np.r_[h[:7], right_slots[RIGHT_SWAP]]


def replay_hands(ref: dict) -> np.ndarray:
    """Hands of a reference streamer.npz in the action term's order. A deploy streamer (it has `args`) stores the
    policy's dataset-order hands: they go out in that run's own --dex3-right-order. A streamer without `args` holds
    sent label78 hands, already in the term's order."""
    h = np.asarray(ref["hands"], np.float32)
    if "args" not in ref:
        return h
    order = json.loads(str(ref["args"]))["dex3_right_order"]
    return np.stack([term_hands(row, order) for row in h])


def planner_token(path: str) -> np.ndarray:
    s = np.load(path, allow_pickle=True)
    return np.asarray(s["token"][s["phase"] == "planner token"][0], np.float32)


def run_trial(sim: Sim, args, trial: int, controller) -> dict:
    import isaac_scene as isc
    from handover_success import Judge
    from wbc_common import FallDetector

    task = json.loads(TASK_FILE.read_text())
    sim.env.reset()
    sim.park()
    rec: dict = {}
    # cold start standing on the floor at the default pose: the robot settles at x +4.2 cm, y -0.7 cm, yaw 1.5 deg,
    # deterministically (the 5.1 harness's band start + planner: x +1.0, y -0.9, yaw 1.5); placement is robot-relative
    stand = controller.stand_token
    for _ in range(SETTLE_TICKS):
        sim.step(stand, np.zeros(14))
        sim.record(rec, "settle")
    edge = sim.place_case()
    if args.bottle:
        xy = [float(v) for v in args.bottle.split(",")]
    else:
        centre = [float(v) for v in args.bottle_center.split(",")]
        jitter = [float(v) for v in args.bottle_jitter.split(",")]
        xy = isc.sample_bottle_xy(args.trial_seed + trial, centre, jitter).tolist()
    xy_world = sim.place_bottle(xy)
    root0 = sim.root_pose2d()
    holds = sim.hold_detectors()
    if sim.assist is not None:
        sim.assist.reset()
    judge = Judge({**task["judge"], "table_top_z": isc.TABLE_TOP_Z})
    judge.table_xy = sim.from_ref(task["table_xy_world"])[
        0
    ]  # the task's table centre (reference world) -> this robot's
    fall = FallDetector()
    fall.armed = True

    frames: list[tuple[float, str, bytes]] = []

    def watch(phase):
        sim.record(rec, phase)
        if args.save_frames and sim.cam is not None and len(rec["t"]) % args.save_frames == 0:
            frames.append((sim.t, phase, sim.image(jpeg=True)))
        sim.record_hold(rec, holds)
        pel, pq = sim.pelvis()
        fell = fall.update(sim.t, pq, pel[2], sim.floor_contacts())
        b, bq = sim.bottle_state()
        judge.feed(sim.t, b, bq, sim.palms(), pel, pq, fell)
        return judge.early() is not None

    t0 = time.monotonic()
    ended = controller.run(sim, watch)
    verdict = Judge.to_gate(judge.final(ended))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"trial_{trial:03d}_sim.npz", **{k: np.asarray(v) for k, v in rec.items()},
                        **{f"ctl_{k}": np.asarray(v) for k, v in controller.log.items()},
                        joint_names=np.array(sim.robot.joint_names))  # fmt: skip
    if frames:
        np.savez(out / f"trial_{trial:03d}_frames.npz", t=np.array([f[0] for f in frames]), phase=np.array([f[1] for f in frames]),
                 jpeg=np.array([np.frombuffer(f[2], np.uint8) for f in frames], dtype=object))  # fmt: skip
    row = {"trial": trial, **verdict, "episode_end": ended, "bottle_xy": [round(v, 4) for v in xy],
           "case_near_edge_x": round(edge, 4),
           "bottle_xy_arena": [round(float(v), 4) for v in xy_world],
           "root_at_placement": [round(float(root0[0]), 4), round(float(root0[1]), 4), round(float(np.degrees(root0[2])), 2)],
           "sim_s": round(sim.t, 2), "wall_s": round(time.monotonic() - t0, 1),
           **controller.summary()}  # fmt: skip
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[trials] {json.dumps(row)}", flush=True)
    return row


class ReplayController:
    """Plays a reference run's ticks: every logged (token, hands) pair, in order."""

    def __init__(self, args):
        self.ref = np.load(Path(args.ref_run) / "streamer.npz", allow_pickle=True)
        self.stand_token = planner_token(str(Path(args.ref_run) / "streamer.npz"))
        self.freeze_m, self.freeze_ticks = args.freeze_lift_cm / 100, args.freeze_ticks
        self.log: dict = {}

    def run(self, sim, watch) -> str:
        import isaac_scene as isc

        self.log = {"support_z": isc.TABLE_TOP_Z, "freeze_lift_m": self.freeze_m, "bottle_h": isc.BOTTLE_H,
                    "bottle_r": isc.BOTTLE_R}  # fmt: skip
        lift = None
        finish = False
        for i, (tok, hands, phase) in enumerate(
            zip(self.ref["token"], self.ref["hands"], self.ref["phase"], strict=True)
        ):
            finish |= str(phase) == "blend out"
            sim.step(tok, hands)
            watch(str(phase))
            self._log(tok, hands, False)
            if (
                self.freeze_m
                and lift is None
                and not finish
                and sim.bottle_low_z() - isc.TABLE_TOP_Z >= self.freeze_m - 0.01
            ):
                lift = i
                break
        if not self.freeze_m:
            return "completed"
        if lift is None:
            self.log.update(outcome="lift_shortfall", lift_tick=-1, window_end=-1)
            return "lift_shortfall"
        for _ in range(self.freeze_ticks):  # the lift tick's command, held
            sim.step(tok, hands)
            watch("frozen")
            self._log(tok, hands, True)
        self.log.update(outcome="frozen", lift_tick=lift, window_end=lift + 1 + self.freeze_ticks)
        return "frozen"

    def _log(self, tok, hands, frozen):
        for k, v in (("token", tok), ("hands", hands), ("frozen", frozen)):
            self.log.setdefault(k, []).append(v)

    def summary(self):
        out = {"ticks": int(len(self.log.get("token", self.ref["token"])))}
        if self.freeze_m:
            out.update({k: self.log[k] for k in ("outcome", "lift_tick", "window_end")})
        return out


class PolicyController:
    """sonic_policy_streamer.py (SonicBackend, --start planner --end planner) in sim time."""

    def __init__(self, args):
        from sonic_policy_streamer import ARM_HI, ARM_LO, ARM_SPEED_TICKS, RemotePolicy

        self.a = args
        self.policy = RemotePolicy(args.policy_server, args.policy_timeout_s)
        self.arm_lo, self.arm_hi, self.arm_ticks = ARM_LO, ARM_HI, ARM_SPEED_TICKS
        self.stand_token = planner_token(args.planner_ref)
        self.log: dict = {}

    def _send(self, sim, token, hands, phase, watch):
        token = np.asarray(token, np.float32)
        if self.last is not None and self.a.max_token_step > 0:
            step = token - self.last
            if np.abs(step).max() > self.a.max_token_step:
                token = self.last + np.clip(step, -self.a.max_token_step, self.a.max_token_step)
                self.slewed += 1
        self.last, self.last_hands = token, np.asarray(hands, np.float32)
        sim.step(token, self.last_hands)
        state = sim.g1_debug_state()
        self.history.append((sim.t, state))
        del self.history[:-200]
        for k, v in (
            ("t", sim.t),
            ("phase", phase),
            ("token", token),
            ("hands", self.last_hands),
            ("state", state),
        ):
            self.log.setdefault(k, []).append(v)
        return watch(phase)

    def _obs(self, sim):
        import cv2

        img = sim.image()
        imgs = {}
        for key in self.policy.image_keys:
            _, h, w = self.policy.shapes[key]
            imgs[key] = (
                img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            )
        n, fps = self.policy.n_obs, self.a.policy_fps
        now = sim.g1_debug_state()
        states = []
        for i in reversed(range(n)):  # robot_states(): nearest earlier tick
            t = sim.t - i / fps
            earlier = [s for ts, s in self.history if ts <= t + 1e-9]
            states.append(earlier[-1] if earlier else now)
        t0 = time.monotonic()
        chunk = self.policy.chunk(states, [imgs] * n, self.a.task)
        self.wall_latency.append(time.monotonic() - t0)
        if not np.isfinite(chunk).all() or np.abs(chunk[:, :64]).max() > 1.25:
            raise ValueError("rejected chunk (nonfinite or |token| > 1.25)")
        return chunk

    def _watchdog(self) -> str | None:
        from stream_backends import max_arm_speed

        if len(self.history) <= self.arm_ticks:
            return None
        (w0, s0), (w1, s1) = self.history[-1 - self.arm_ticks], self.history[-1]
        fastest = max_arm_speed(w0, s0, w1, s1) if self.a.max_arm_speed > 0 else None
        if fastest and fastest[1] > self.a.max_arm_speed:
            return f"arm joint {fastest[0]} measured at {fastest[1]:.1f} rad/s > {self.a.max_arm_speed:g}"
        arm = s1[:14]
        outside = np.maximum(self.arm_lo - arm, arm - self.arm_hi)
        j = int(np.argmax(outside))
        if outside[j] > self.a.arm_range_margin:
            return f"arm joint {j} at {arm[j]:.2f} rad, {outside[j]:.2f} rad outside the training range"
        return None

    def run(self, sim, watch) -> str:
        from sonic_token_stream import ChunkResampler

        a = self.a
        self.log, self.history, self.wall_latency = {}, [], []
        self.last, self.last_hands, self.slewed = None, None, 0
        zero = np.zeros(14, np.float32)
        rest = self.stand_token
        stop = False
        for _ in range(
            50
        ):  # take_over: planner token, then POSE mode; --start planner rests on it (no blend)
            stop |= self._send(sim, rest, zero, "planner token", watch)
        for _ in range(int(a.hold_rest_s * 50)):
            stop |= self._send(sim, rest, zero, "hold rest", watch)
        first = self._obs(sim)
        for _ in range(int(round(a.latency_s / TICK))):
            stop |= self._send(sim, rest, zero, "wait first chunk", watch)
        res = ChunkResampler(a.policy_fps)
        res.set_chunk(first, t0=0.0)
        for i in range(50):  # begin(): 1 s ease-in from the rest pose to the first chunk
            w = (i + 1) / 50
            stop |= self._send(sim, (1 - w) * rest + w * first[0, :64], w * first[0, 64:], "blend in", watch)
        ended, pending, next_replan = "completed", None, a.replan_s
        for i in range(int(a.duration_s / TICK)):
            t_ep = i * TICK
            if stop:
                ended = "operator stop"
                break
            if pending is not None and t_ep + 1e-9 >= pending[0]:
                res.set_chunk(pending[2], t0=pending[1], blend_s=a.chunk_blend_s, now=t_ep,
                              anchor_s=a.chunk_anchor_s, anchor_dims=64, current=self.last)  # fmt: skip
                pending = None
            reason = self._watchdog()
            if reason:
                ended = f"watchdog: {reason}"
                break
            if t_ep >= next_replan and pending is None:
                pending = (t_ep + a.latency_s, t_ep, self._obs(sim))
                next_replan = t_ep + a.replan_s
            out = res.token_at(t_ep)
            stop |= self._send(sim, out[:64], out[64:], "episode", watch)
        last, last_h = (
            self.last,
            self.last_hands,
        )  # finish(): blend out, hold rest, handback to the planner token
        for i in range(50):
            w = (i + 1) / 50
            self._send(sim, (1 - w) * last + w * rest, (1 - w) * last_h, "blend out", watch)
        for _ in range(100):
            self._send(sim, rest, zero, "hold rest", watch)
        for _ in range(100):
            self._send(sim, rest, zero, "handback blend", watch)
        return ended

    def summary(self):
        lat = self.wall_latency
        return {"slewed_ticks": self.slewed, "chunks": len(lat),
                "server_wall_latency_s_median": round(float(np.median(lat)), 3) if lat else None}  # fmt: skip


def main():
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    parser = get_isaaclab_arena_cli_parser()
    add_args(parser)
    args, _ = parser.parse_known_args()
    with SimulationAppContext(args):
        import carb

        carb.settings.get_settings().set(
            "/rtx/translucency/enabled", True
        )  # the PET glass renders black without it
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.handover  # noqa: F401  registers g1_sonic_handover (and g1_sonic)

        parser = get_isaaclab_arena_environments_cli_parser(parser)
        args, hydra = parser.parse_known_args()
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        print(f"[trials] scene: {list(env.unwrapped.scene.keys())}", flush=True)
        if args.mode == "replay":  # the hands go out in the reference run's own --dex3-right-order
            ref_args = json.loads(
                str(np.load(Path(args.ref_run) / "streamer.npz", allow_pickle=True)["args"])
            )
            args.dex3_right_order = ref_args["dex3_right_order"]
        controller = ReplayController(args) if args.mode == "replay" else PolicyController(args)
        sim = Sim(env, args)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "args.json").write_text(json.dumps(vars(args), default=str, indent=1))
        for trial in range(args.first_trial, args.trials):
            run_trial(sim, args, trial, controller)
        import sys

        sys.stdout.flush()
        os._exit(0)  # Kit can hang for minutes in app.close() (isaac_scene.py note); every result is on disk


if __name__ == "__main__":
    main()
