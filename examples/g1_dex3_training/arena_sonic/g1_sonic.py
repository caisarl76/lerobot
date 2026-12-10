"""Isaac Lab-Arena embodiment `g1_sonic`: the G1 + Dex3 driven by SONIC v1.1 tokens inside the Isaac process.

Action (78-D, the `sonic78` layout of our datasets): 64-D SONIC token + 14 Dex3 joint targets (dataset hand order).
Once per control step (50 Hz) the v1.1 decoder (onnxruntime, the offline harness's `Decoder`, validated against
NVIDIA's C++ deploy within 0.2-0.8 cm) turns the token and the robot state into 29 body PD setpoints. Every physics
step (200 Hz) the term applies tau = kp (q* - q) - kd dq clipped to gear_sonic's motor effort limits, in effort mode,
as our Isaac 5.1 harness (isaac_scene.py) does for the C++ deploy. Dex3: kp 1.5, kd 0.1 (the deploy's hand gains).
Not ported (yet): the deploy's token watchdog, startup ramp and planner (walking).

Also here: `g1_sonic_replay`, an environment with the robot on a ground plane, and `SonicReplayPolicy`, which plays
the tokens a reference run sent (its streamer.npz) and records the run in the sim_state.npz format that
sonic_stream_eval.py scores. Container layout (arena_run.sh): this directory's parent at /code, GR00T-WholeBodyControl
at /gear (GEAR_ROOT=/gear), PYTHONPATH=/code.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
import yaml
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    SceneEntityCfg,
)
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab_arena.assets.register import register_asset, register_environment, register_policy
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from isaaclab_arena.terms.events import reset_all_articulation_joints
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.pose import Pose
from sim_scene import HANDS  # noqa: E402  dataset Dex3 order
from sonic_roundtrip_audit import BODY_NAMES, DEFAULT, KD, KP, Decoder  # noqa: E402  (PYTHONPATH=/code)
from sonic_targets import SonicEncoder  # noqa: E402

from arena_sonic.stream_encoder import (  # noqa: E402,F401  (hand-order helpers re-exported)
    AUTODATA_HAND_ORDER,
    LOOKAHEAD,
    StreamEncoderInputs,
    autodata_to_dataset_hands,
    dataset_to_autodata_hands,
)

GEAR_ROOT = Path(os.environ.get("GEAR_ROOT", "/gear"))
URDF = GEAR_ROOT / "gear_sonic/data/robots/g1/g1_29dof_with_hand_rev_1_0.urdf"  # same file as isaac_scene.py
EFFORT_YAML = GEAR_ROOT / "gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml"
HAND_KP, HAND_KD = 1.5, 0.1  # deploy log: "hand gains while streaming: kp [1.5] kd [0.1]"
STAND_Z = 0.775  # isaac_scene.STAND_Z: pelvis height with both feet on the floor at the default pose
DEX3 = (
    "thumb_0",
    "thumb_1",
    "thumb_2",
    "middle_0",
    "middle_1",
    "index_0",
    "index_1",
)  # gear_sonic actuator order
TOKEN_DIM, ACTION_DIM = 64, 78
JOINT_ACTION_DIM = 43  # q29 in motor order (BODY_NAMES) + 14 Dex3 targets in dataset order (HANDS)
SONIC_DIR = GEAR_ROOT / "gear_sonic_deploy/policy/sonic_v1_1"


def effort_limits() -> dict[str, float]:
    """gear_sonic motor_effort_limit_list by joint name (its g1_29dof_with_hand.xml actuator order)."""
    dex3 = [f"{s}_hand_{j}_joint" for s in ("left", "right") for j in DEX3]
    order = BODY_NAMES[:22] + dex3[:7] + BODY_NAMES[22:] + dex3[7:]
    lims = yaml.safe_load(EFFORT_YAML.read_text())["motor_effort_limit_list"]
    return dict(zip(order, map(float, lims), strict=True))


# ------------------------------------------------------------------------------------------------ action term
class SonicTokenAction(ActionTerm):
    """78-D sonic78 action -> v1.1 decoder at the control rate -> PD torques at the physics rate."""

    cfg: SonicTokenActionCfg

    def __init__(self, cfg: SonicTokenActionCfg, env):
        super().__init__(cfg, env)
        names = list(self._asset.joint_names)
        self._body_ids = [names.index(n) for n in BODY_NAMES]  # motor order
        self._hand_ids = [names.index(n) for n in HANDS]
        self._ids = self._body_ids + self._hand_ids
        lim = effort_limits()
        dev = self.device
        self._kp = torch.tensor(np.r_[KP, np.full(14, HAND_KP)], dtype=torch.float32, device=dev)
        self._kd = torch.tensor(np.r_[KD, np.full(14, HAND_KD)], dtype=torch.float32, device=dev)
        self._lim = torch.tensor([lim[n] for n in BODY_NAMES + list(HANDS)], dtype=torch.float32, device=dev)
        self._decoders = [Decoder() for _ in range(self.num_envs)]
        for d in self._decoders:
            d.reset()
        self._raw = torch.zeros(self.num_envs, ACTION_DIM, device=dev)
        self._queue: list[np.ndarray] = []  # tokens not yet decoded (token_delay_ticks)
        self._fresh = np.zeros(self.num_envs, bool)  # envs reset since the last process_actions
        self._decoded_token = np.zeros((self.num_envs, TOKEN_DIM))  # the token the decoder used this tick
        self._target = torch.tensor(np.r_[DEFAULT, np.zeros(14)], dtype=torch.float32, device=dev).repeat(
            self.num_envs, 1
        )

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._target

    @property
    def decoded_token(self) -> np.ndarray:  # the token the decoder used this tick
        return self._decoded_token

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions[:, :ACTION_DIM]
        d = self._asset.data
        q = wp.to_torch(d.joint_pos)[:, self._body_ids].cpu().double().numpy()
        dq = wp.to_torch(d.joint_vel)[:, self._body_ids].cpu().double().numpy()
        quat = wp.to_torch(d.root_link_quat_w).cpu().double().numpy()[:, [3, 0, 1, 2]]  # xyzw -> wxyz
        gyro = wp.to_torch(d.root_link_ang_vel_b).cpu().double().numpy()  # pelvis IMU, body frame
        # the deploy decodes a received token on its next 50 Hz tick: decode the previous step's token
        now = self._raw[:, :TOKEN_DIM].cpu().double().numpy().copy()
        for old in self._queue:  # envs reset since: no stale pre-reset token, start on the new one
            old[self._fresh] = now[self._fresh]
        self._fresh[:] = False
        self._queue.append(now)
        tok = self._queue.pop(0) if len(self._queue) > self.cfg.token_delay_ticks else self._queue[0]
        self._decoded_token = tok.copy()
        body = np.stack([dec(tok[i], q[i], dq[i], quat[i], gyro[i]) for i, dec in enumerate(self._decoders)])
        self._target[:, :29] = torch.as_tensor(body, dtype=torch.float32, device=self.device)
        self._target[:, 29:] = self._raw[:, TOKEN_DIM:]

    def apply_actions(self):
        d = self._asset.data
        q = wp.to_torch(d.joint_pos)[:, self._ids]
        dq = wp.to_torch(d.joint_vel)[:, self._ids]
        tau = torch.clamp(self._kp * (self._target - q) - self._kd * dq, -self._lim, self._lim)
        self._asset.set_joint_effort_target(tau, joint_ids=self._ids)

    def reset(self, env_ids=None) -> None:
        ids = range(self.num_envs) if env_ids is None else [int(i) for i in env_ids]
        for i in ids:
            self._fresh[i] = True
            self._decoders[i].reset()
            self._raw[i] = 0
            self._target[i, :29] = torch.as_tensor(DEFAULT, dtype=torch.float32)
            self._target[i, 29:] = 0


@configclass
class SonicTokenActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = SonicTokenAction
    token_delay_ticks: int = 1
    """Control ticks between receiving a token and decoding it (C++ deploy: 1, matched in the step-2 gate)."""


class SonicJointTargetAction(SonicTokenAction):
    """43-D joint targets -> SONIC encoder in the loop (stream_encoder, LOOKAHEAD ticks of look-ahead) -> the 78-D
    token path of SonicTokenAction (same token delay, decoder and PD).

    Per tick and env: `last_q43` (input), `last_enc_input` (sent to the encoder), `label78` = [token_k, hands_k]
    handed to the token path (the dataset label: the deploy decodes token_k at k+1 and applies hands_k at once),
    `decoded_token` (the token the decoder used this tick, diagnosis only).
    """

    cfg: SonicJointTargetActionCfg

    def __init__(self, cfg: SonicJointTargetActionCfg, env):
        super().__init__(cfg, env)
        self._encoder = SonicEncoder(SONIC_DIR / "model_encoder.onnx", SONIC_DIR / "observation_config.yaml")
        self._streams = [StreamEncoderInputs() for _ in range(self.num_envs)]
        self._need_reset = np.ones(self.num_envs, bool)
        self._finished = np.zeros(self.num_envs, bool)
        self._last_pushed = np.zeros((self.num_envs, JOINT_ACTION_DIM))
        self._raw43 = torch.zeros(self.num_envs, JOINT_ACTION_DIM, device=self.device)
        self.lookahead_ticks = LOOKAHEAD
        self.last_q43 = np.zeros((self.num_envs, JOINT_ACTION_DIM))
        self.last_enc_input = np.zeros((self.num_envs, 1751), np.float32)
        self.label78 = np.zeros((self.num_envs, ACTION_DIM), np.float32)
        self.last_root_quat = np.zeros((self.num_envs, 4))  # wxyz, the quaternion the anchor used this tick
        # this tick started a stream (first tick or after a reset)
        self.stream_reset = np.zeros(self.num_envs, bool)

    @property
    def action_dim(self) -> int:
        return JOINT_ACTION_DIM

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw43

    def init_quat(self, i: int) -> np.ndarray:
        return self._streams[i]._init_quat.copy()

    def finish(self, env_ids=None) -> None:
        """No more targets for these envs: hold the last one; keep stepping until pending() == 0."""
        for i in range(self.num_envs) if env_ids is None else env_ids:
            self._streams[i].finish()
            self._finished[i] = True

    def pending(self, env_ids=None) -> np.ndarray:
        return np.array(
            [self._streams[i].pending() for i in (range(self.num_envs) if env_ids is None else env_ids)]
        )

    def process_actions(self, actions: torch.Tensor):
        self._raw43[:] = actions[:, :JOINT_ACTION_DIM]
        a = self._raw43.cpu().double().numpy()
        quat = (
            wp.to_torch(self._asset.data.root_link_quat_w).cpu().double().numpy()[:, [3, 0, 1, 2]]
        )  # xyzw -> wxyz
        hands = np.zeros((self.num_envs, 14))
        self.stream_reset = self._need_reset.copy()
        for i, st in enumerate(self._streams):
            if self._need_reset[i]:
                st.reset(a[i, :29], quat[i])
                self._need_reset[i] = False
            if not self._finished[i]:
                st.push(a[i, :29], a[i, 29:])
                self._last_pushed[i] = a[i]
            elif not np.array_equal(a[i], self._last_pushed[i]):
                raise RuntimeError(
                    f"env {i}: a new joint target after finish() would be ignored; reset the env or finish only "
                    "at the end of the episode"
                )
            self.last_enc_input[i], hands[i] = st.pop(quat[i])
        self.last_q43 = a.copy()
        self.last_root_quat = quat.copy()
        tokens = self._encoder.encode(self.last_enc_input)
        self.label78 = np.concatenate([tokens, hands], axis=1).astype(np.float32)
        super().process_actions(torch.as_tensor(self.label78, device=self.device))

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        for i in range(self.num_envs) if env_ids is None else [int(i) for i in env_ids]:
            self._need_reset[i] = True
            self._finished[i] = False


@configclass
class SonicJointTargetActionCfg(SonicTokenActionCfg):
    class_type: type[ActionTerm] = SonicJointTargetAction


# ------------------------------------------------------------------------------------------------ embodiment
def _actuator(expr, friction):  # isaac_scene.py: effort mode, MJCF passive damping 0.05, armature 0.01
    return ImplicitActuatorCfg(
        joint_names_expr=expr, stiffness=0.0, damping=0.05, armature=0.01, friction=friction,
        effort_limit_sim=1000.0, velocity_limit_sim=100.0,
    )  # fmt: skip


G1_SONIC_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(URDF),
        fix_base=False,
        merge_fixed_joints=True,
        activate_contact_sensors=True,
        usd_dir=os.environ.get("G1_SONIC_USD_DIR", str(Path.home() / ".cache/g1_sonic_usd")),
        collision_type="Convex Hull",
        self_collision=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),  # fmt: skip
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, STAND_Z),
        joint_pos={n: float(v) for n, v in zip(BODY_NAMES, DEFAULT, strict=True)} | {".*_hand_.*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={
        "main": _actuator(
            [".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "waist_.*", ".*_shoulder_.*", ".*_elbow_.*"], 0.2
        ),
        "fine": _actuator([".*_wrist_.*", ".*_hand_.*"], 0.1),
    },
)


@configclass
class G1SonicSceneCfg:
    robot: ArticulationCfg = G1_SONIC_CFG.copy()


@configclass
class G1SonicActionCfg:
    sonic: ActionTermCfg = SonicTokenActionCfg(asset_name="robot")


@configclass
class G1SonicObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        robot_joint_pos = ObsTerm(func=base_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        robot_joint_vel = ObsTerm(func=base_mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


HEAD_CAMERA = json.loads((Path(__file__).parent.parent / "cameras" / "d435i_head.json").read_text())
HEAD_CAMERA_FPS = float(os.environ.get("HEAD_CAMERA_FPS", "30"))


@configclass
class G1SonicCameraCfg(ArenaCameraCfg):
    """The D435i head camera as in isaac_scene.py (cameras/d435i_head.json: torso_link mount, nominal intrinsics)."""

    head_cam: CameraCfg = CameraCfg(
        # Isaac Sim 6.1's URDF importer nests the link prims under Robot/Geometry along the kinematic chain;
        # Robot/<link> would be a new prim under the static Robot Xform: 4.4 cm below the mount at the spawn pose (in
        # front of the neck, the chest shell fills the lower half of the view) and never moving (7 cm, 7.6 deg off in a reach)
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/"
        + HEAD_CAMERA["parent"]
        + "/head_cam",
        update_period=1.0 / HEAD_CAMERA_FPS,
        height=HEAD_CAMERA["height"],
        width=HEAD_CAMERA["width"],
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=[
                HEAD_CAMERA["fx"],
                0.0,
                HEAD_CAMERA["cx"],
                0.0,
                HEAD_CAMERA["fy"],
                HEAD_CAMERA["cy"],
                0,
                0,
                1,
            ],
            width=HEAD_CAMERA["width"],
            height=HEAD_CAMERA["height"],
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(HEAD_CAMERA["pos"]),
            rot=tuple(HEAD_CAMERA["rot_wxyz"][1:] + HEAD_CAMERA["rot_wxyz"][:1]),  # Isaac Lab 3: xyzw
            convention="world",
        ),
    )


@configclass
class G1SonicEventCfg:
    reset_all = EventTerm(func=reset_all_articulation_joints, mode="reset")


@register_asset
class G1SonicEmbodiment(EmbodimentBase):
    """G1 + Dex3 with the SONIC v1.1 decoder as its action term (sonic78 actions) and the D435i head camera."""

    name = "g1_sonic"

    def __init__(self, enable_cameras: bool = False, initial_pose: Pose | None = None, **_):
        super().__init__(enable_cameras, initial_pose)
        self.scene_config = G1SonicSceneCfg()
        self.camera_config = G1SonicCameraCfg()
        self.camera_config.set_use_tiled_camera(False)
        self.action_config = G1SonicActionCfg()
        self.observation_config = G1SonicObservationsCfg()
        self.event_config = G1SonicEventCfg()


@configclass
class G1SonicJointActionCfg:
    sonic: ActionTermCfg = SonicJointTargetActionCfg(asset_name="robot")


@register_asset
class G1SonicJointEmbodiment(G1SonicEmbodiment):
    """g1_sonic with 43-D joint-target actions (encoder in the loop) instead of sonic78 tokens."""

    name = "g1_sonic_joint"

    def __init__(self, enable_cameras: bool = False, initial_pose: Pose | None = None, **_):
        super().__init__(enable_cameras, initial_pose)
        self.action_config = G1SonicJointActionCfg()


# ------------------------------------------------------------------------------------------------ replay environment
@dataclass
class G1SonicReplayEnvironmentCfg(ArenaEnvironmentCfg):
    embodiment: str = "g1_sonic"
    spawn_yaw_deg: float = 0.0  # initial root yaw (frame-invariance gate)


def _control_50hz(env_cfg):
    """50 Hz control (sim dt 1/200, decimation 4); render every ARENA_RENDER_INTERVAL physics steps (default 4)."""
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import set_control_rate_50hz

    env_cfg = set_control_rate_50hz(env_cfg)
    env_cfg.sim.render_interval = int(os.environ.get("ARENA_RENDER_INTERVAL", "4"))
    return env_cfg


@register_environment
class G1SonicReplayEnvironment(ArenaEnvironmentFactory[G1SonicReplayEnvironmentCfg]):
    """The g1_sonic robot on a ground plane, no task (token replays, the step-2 gate)."""

    name: str = "g1_sonic_replay"
    _legacy_argparse_cfg_type = G1SonicReplayEnvironmentCfg

    def build(self, cfg: G1SonicReplayEnvironmentCfg):
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.no_task import NoTask

        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(enable_cameras=cfg.enable_cameras)
        h = np.radians(cfg.spawn_yaw_deg) / 2
        embodiment.set_initial_pose(
            Pose(
                position_xyz=(0.0, 0.0, STAND_Z), rotation_xyzw=(0.0, 0.0, float(np.sin(h)), float(np.cos(h)))
            )
        )
        scene = Scene(
            assets=[
                self.asset_registry.get_asset_by_name("ground_plane")(),
                self.asset_registry.get_asset_by_name("light")(),
            ]
        )
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=NoTask(),
            env_cfg_callback=_control_50hz,
        )


# ------------------------------------------------------------------------------------------------ replay policy
@dataclass
class SonicReplayPolicyCfg(PolicyCfg):
    """Play the tokens and hands of a reference run's streamer.npz; record sim/sim_state.npz under out_dir.

    mode "joint" (embodiment g1_sonic_joint) sends the streamer's joint_q29 + hands instead, finishes the term's
    stream after the last reference tick and steps until it is drained (+1 tick) before writing; it also records the
    term's label78, decoded token, applied hand target and encoder input per tick.
    """

    ref_run: str = ""
    out_dir: str = ""
    settle_ticks: int = 150  # 3 s on the reference's first (planner) token before its tick 0
    mode: str = "token"  # "token" | "joint"
    yaw_kick_deg: float = (
        0.0  # heading-wiring gate: rotate the root about z once, before call yaw_kick_tick's step
    )
    yaw_kick_tick: int = -1


@register_policy
class SonicReplayPolicy(PolicyBase[SonicReplayPolicyCfg]):
    name = "sonic_replay"

    def __init__(self, config: SonicReplayPolicyCfg):
        super().__init__(config)
        self.ref = dict(np.load(Path(config.ref_run) / "streamer.npz", allow_pickle=True))
        self.n_ticks = len(self.ref["token"])
        from arena_sonic.handover_trials import replay_hands

        self.hands = replay_hands(
            self.ref
        )  # in the term's order; self.ref stays as stored (written back as is)
        self.calls = 0
        keys = ["wall", "t", "body_q", "hand_q", "pelvis", "palm", "wrist_R", "torso_R"]
        if config.mode == "joint":
            keys += [
                "label78",
                "decoded_token",
                "applied_hands",
                "enc_input",
                "root_quat_used",
                "init_quat",
                "stream_reset",
            ]
        elif config.mode != "token":
            raise ValueError(f"mode must be token or joint, not {config.mode!r}")
        self.rec: dict[str, list] = {k: [] for k in keys}
        self.done = False
        self.finished_at = None  # joint mode: the call that finished the term's stream
        self.drained_at = None  # joint mode: the first call that saw the stream drained

    def has_length(self) -> bool:
        return True

    def length(self) -> int:
        extra = (
            LOOKAHEAD + 2 if self.config.mode == "joint" else 0
        )  # drain the look-ahead buffer, then one tick
        return self.config.settle_ticks + self.n_ticks + 1 + extra

    def _yaw_kick(self, env):
        robot = env.unwrapped.scene["robot"]
        pose = wp.to_torch(robot.data.root_link_pose_w).clone()  # pos + quat xyzw
        h = np.radians(self.config.yaw_kick_deg) / 2
        x, y, z, w = pose[:, 3], pose[:, 4], pose[:, 5], pose[:, 6]
        sz, cz = float(np.sin(h)), float(np.cos(h))  # Rz(kick) * q
        pose[:, 3:7] = torch.stack([cz * x - sz * y, cz * y + sz * x, cz * z + sz * w, cz * w - sz * z], -1)
        robot.write_root_link_pose_to_sim_index(root_pose=pose)

    def _wall(self, k: int) -> float:  # reference wall of tick k, extrapolated at 50 Hz outside the reference
        w = self.ref["wall"]
        return (
            float(w[k])
            if 0 <= k < len(w)
            else float(w[0] + 0.02 * k if k < 0 else w[-1] + 0.02 * (k - len(w) + 1))
        )

    def _record(self, env, wall: float):
        robot = env.unwrapped.scene["robot"]
        d = robot.data
        names = list(robot.body_names)
        bpos = wp.to_torch(d.body_link_pos_w)[0].cpu().double().numpy()
        bquat = wp.to_torch(d.body_link_quat_w)[0].cpu().double().numpy()  # xyzw
        jpos = wp.to_torch(d.joint_pos)[0].cpu().double().numpy()
        jn = list(robot.joint_names)
        origin = env.unwrapped.scene.env_origins[0].cpu().double().numpy()

        def rot(i):
            x, y, z, w = bquat[i]
            return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip

        pel = names.index("pelvis")
        palm = [np.mean([bpos[names.index(f"{s}_hand_{f}_0_link")] for f in ("index", "middle")], 0) - origin
                for s in ("left", "right")]  # fmt: skip
        r = self.rec
        r["wall"].append(wall)
        r["t"].append(self.calls * 0.02)
        r["body_q"].append([jpos[jn.index(n)] for n in BODY_NAMES])
        r["hand_q"].append([jpos[jn.index(n)] for n in HANDS])
        r["pelvis"].append(np.r_[bpos[pel] - origin, bquat[pel][[3, 0, 1, 2]]])
        r["palm"].append(palm)
        r["wrist_R"].append([rot(names.index(f"{s}_wrist_yaw_link")) for s in ("left", "right")])
        r["torso_R"].append(rot(names.index("torso_link")))
        if self.config.mode == "joint":
            term = env.unwrapped.action_manager.get_term("sonic")
            r["label78"].append(term.label78[0].copy())
            r["decoded_token"].append(term.decoded_token[0].copy())
            r["applied_hands"].append(term.processed_actions[0, 29:].cpu().numpy().copy())
            r["enc_input"].append(term.last_enc_input[0].copy())
            r["root_quat_used"].append(term.last_root_quat[0].copy())
            r["init_quat"].append(term.init_quat(0))
            r["stream_reset"].append(bool(term.stream_reset[0]))

    def _write(self):
        out = Path(self.config.out_dir) / "sim"
        out.mkdir(parents=True, exist_ok=True)
        rec = {k: np.asarray(v) for k, v in self.rec.items()}
        n = len(rec["wall"])
        # no floor-contact sensor and no table in this scene: contacts unknown (-1), table metrics empty
        rec.update(floor_contacts=np.full(n, -1), table_clear=np.full(n, np.nan), table_hits=np.zeros(n, int))
        rec.update(
            settle_ticks=np.array(self.config.settle_ticks), yaw_kick_tick=np.array(self.config.yaw_kick_tick)
        )
        if self.finished_at is not None:
            rec["finished_at_call"] = np.array(self.finished_at)
        np.savez(out / "sim_state.npz", **rec)
        if self.config.mode == "joint":  # streamer.npz = what was sent (replay with --settle_ticks 0)
            lab = rec["label78"]
            np.savez(Path(self.config.out_dir) / "reference.npz", **self.ref)
            np.savez(
                Path(self.config.out_dir) / "streamer.npz", wall=rec["wall"], phase=np.full(n, "sent label78"),
                token=lab[:, :64], hands=lab[:, 64:],
            )  # fmt: skip
        else:
            np.savez(Path(self.config.out_dir) / "streamer.npz", **self.ref)
        (out / "termination.json").write_text(
            json.dumps({"reason": "completed", "detail": "arena token replay"})
        )
        print(f"[sonic_replay] wrote {out / 'sim_state.npz'} ({n} records)")

    def get_action(self, env, observation) -> torch.Tensor:
        k = self.calls - self.config.settle_ticks  # reference tick to send now
        if self.calls == self.config.yaw_kick_tick:
            self._yaw_kick(env)
        if (
            self.calls > 0 and not self.done
        ):  # the state after the previous call's action; wall just after its tick
            self._record(env, self._wall(k - 1) + 1e-6)
        if self.config.mode == "joint":
            term = env.unwrapped.action_manager.get_term("sonic")
            if k >= self.n_ticks and self.finished_at is None:
                term.finish()
                self.finished_at = self.calls
            if self.finished_at is not None and self.drained_at is None and not term.pending().any():
                self.drained_at = (
                    self.calls
                )  # the previous call's pop had the last target as its centre frame
            elif self.drained_at is not None and not self.done:
                self._write()  # one more tick: the decoder has used the last token (token delay 1)
                self.done = True
        elif k >= self.n_ticks and not self.done:
            self._write()
            self.done = True
        i = int(np.clip(k, 0, self.n_ticks - 1))
        src = self.ref["joint_q29"] if self.config.mode == "joint" else self.ref["token"]
        act = np.r_[src[i], self.hands[i]].astype(np.float32)
        self.calls += 1
        return torch.as_tensor(act, device=env.unwrapped.device).repeat(env.unwrapped.num_envs, 1)
