"""Arena environment `g1_sonic_handover`: the Isaac 5.1 handover scene (isaac_scene.py) on the g1_sonic embodiment.

Same objects and looks as isaac_scene.py, whose constants and helpers it reuses: the measured black flight case
(CASE, kinematic, parked until the robot stands), the clear PET bottle (0.5 kg rigid root with a hidden cylinder;
body, shoulder cone, neck and cap colliders; water core and green-yellow cap looks), a 1 mm grey floor slab over the
ground plane, a 1200 dome light, the robot's metal / dark / black-Dex3 looks and the D435i head camera. COMPOSITE_BG
(a real head frame .npy) adds instance segmentation to the camera so trials can composite the rendered robot and bottle
over it (isaac_scene.composite). Foot contacts come from a contact sensor on the ankle-roll links. The bottle carries
`bottle_touch` (g1_robot): force columns = the Dex3 hand links (g1_robot.HAND_LINKS), then the case; with contact
points tracked, so its PhysX view gives separations. BOTTLE_MASS_KG (default 0.5) overrides the bottle mass.
Contact settings (plan 2026-11-27, Task 7): the Dex3 finger links and the bottle's colliders get their own physics
materials (static = dynamic friction; FINGER_FRICTION / OBJECT_FRICTION, default 0.6, env DEX3_FRICTION /
OBJ_FRICTION), the bottle colliders contact offset CONTACT_OFFSET_M and rest offset REST_OFFSET_M,
the bottle body OBJECT_SOLVER_ITERS (position, velocity).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import isaac_scene as isc  # noqa: E402  constants and helpers of the 5.1 harness (no side effects at import)
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass
from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory
from isaaclab_arena.utils.pose import Pose

from arena_sonic.g1_robot import FINGERS, HAND_LINKS, hand_filter_exprs  # noqa: E402
from arena_sonic.g1_sonic import STAND_Z, _control_50hz  # noqa: E402

PARK_CASE = (10.0, 0.0, isc.CASE[2] / 2)
PARK_BOTTLE = (10.0, 2.0, isc.BOTTLE_H / 2)
CASE_COL = len(HAND_LINKS)  # bottle_touch column of the case


def _friction(var: str, default: float) -> float:
    return float(os.environ.get(var) or default)


# Task 7 grid hold sweep (2026-12-01): lowest friction where every non-shortfall trial kept contact through the frozen
# window (0.6 and 0.8 qualified; 1.0-1.5 lost contact on some ticks). The closed Dex3 holds this bottle by shape: at
# 0.05 (read back from PhysX on the finger and bottle shapes) it still held with no slip.
FINGER_FRICTION = _friction("DEX3_FRICTION", 0.6)
OBJECT_FRICTION = _friction("OBJ_FRICTION", 0.6)
CONTACT_OFFSET_M = 0.002
REST_OFFSET_M = 0.0
OBJECT_SOLVER_ITERS = (16, 4)


def _material(friction: float):
    return sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction)


def spawn_bottle(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    """isaac_scene.py's bottle: the rigid root's own cylinder hidden, the BOTTLE_PARTS colliders and the looks under it."""
    from pxr import UsdGeom

    prim = sim_utils.spawn_cylinder(prim_path, cfg, translation, orientation, **kwargs)
    stage = prim.GetStage()
    look = os.environ.get(
        "BOTTLE_LOOK", "opaque"
    )  # opaque: closest mean colour to the 5.1 frames (cam check 11-25)
    if look == "pet":  # isaac_scene.py's materials (Isaac Sim 6.1 renders this glass darker and the cap lime)
        shell = sim_utils.GlassMdlCfg(glass_color=(0.95, 0.97, 1.0), glass_ior=1.45, thin_walled=True)
        cap = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.85, 0.10))
    elif look in (
        "opaque",
        "core",
    ):  # colours fitted so the 6.1 render matches the 5.1 frames (BOTTLE_BODY_RGB / CAP_RGB);
        # core: invisible glass colliders around a visible core cylinder, as the 5.1 glass rendered (rim and neck see-through)
        rgb = [float(v) for v in os.environ.get("BOTTLE_BODY_RGB", "0.235,0.255,0.275").split(",")]
        shell = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb), roughness=0.3)
        cap = sim_utils.PreviewSurfaceCfg(
            diffuse_color=tuple(
                float(v) for v in os.environ.get("BOTTLE_CAP_RGB", "0.35,0.37,0.13").split(",")
            )
        )
    else:
        raise ValueError(f"BOTTLE_LOOK must be pet, opaque or core, not {look!r}")
    for path in sim_utils.find_matching_prim_paths(prim_path):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/geometry/mesh")).MakeInvisible()
        if look in ("pet", "core"):
            core = (
                shell
                if look == "core"
                else sim_utils.PreviewSurfaceCfg(diffuse_color=(0.70, 0.92, 1.0), roughness=0.3)
            )
            water = sim_utils.CylinderCfg(radius=0.027, height=0.100, visual_material=core)
            water.func(f"{path}/water", water, translation=(0.0, 0.0, 0.055 - isc.BOTTLE_H / 2))
        for name, shape, r, h, zc in isc.BOTTLE_PARTS:
            part = (sim_utils.ConeCfg if shape == "cone" else sim_utils.CylinderCfg)(
                radius=r, height=h,
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=CONTACT_OFFSET_M, rest_offset=REST_OFFSET_M),
                visual_material=cap if name == "cap" else shell, physics_material=_material(OBJECT_FRICTION),
            )  # fmt: skip
            part.func(f"{path}/{name}", part, translation=(0.0, 0.0, zc - isc.BOTTLE_H / 2))
            if look == "core" and name != "cap":
                UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/{name}")).MakeInvisible()
    return prim


@configclass
class BottleCfg(sim_utils.CylinderCfg):
    func: object = spawn_bottle


def add_handover_objects(env_cfg):
    """env_cfg_callback: 50 Hz control plus the case, bottle, floor look, dome light and foot contact sensor."""
    env_cfg = _control_50hz(env_cfg)
    scene = env_cfg.scene
    scene.case = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=isc.CASE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.03, 0.03), roughness=0.35),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=PARK_CASE),
    )
    scene.bottle = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bottle",
        spawn=BottleCfg(
            radius=isc.BOTTLE_R,
            height=isc.BOTTLE_H,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=OBJECT_SOLVER_ITERS[0],
                solver_velocity_iteration_count=OBJECT_SOLVER_ITERS[1],
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=float(os.environ.get("BOTTLE_MASS_KG", "0.5"))),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.76, 0.78), roughness=0.05),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=PARK_BOTTLE),
    )
    scene.floor_look = AssetBaseCfg(
        prim_path="/World/floor_look",
        spawn=sim_utils.CuboidCfg(
            size=(20.0, 20.0, 0.002),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.24), roughness=0.9),
        ),
    )
    scene.dome_light = AssetBaseCfg(
        prim_path="/World/dome_light",
        spawn=sim_utils.DomeLightCfg(intensity=float(os.environ.get("DOME_LIGHT", "1200"))),
    )
    scene.feet = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link")
    scene.bottle_touch = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Bottle",
        filter_prim_paths_expr=[*hand_filter_exprs(), "{ENV_REGEX_NS}/Table"],
        track_contact_points=True,  # makes the view keep per-contact data (separations)
        max_contact_data_count_per_prim=256,
    )
    # before the physics view exists: editing the stage later invalidates it
    env_cfg.events.robot_looks = EventTerm(func=lambda env, env_ids: bind_robot_looks(), mode="prestartup")
    env_cfg.events.finger_material = EventTerm(
        func=lambda env, env_ids: bind_finger_material(), mode="prestartup"
    )
    return env_cfg


@dataclass
class G1SonicHandoverEnvironmentCfg(ArenaEnvironmentCfg):
    embodiment: str = "g1_sonic"


@register_environment
class G1SonicHandoverEnvironment(ArenaEnvironmentFactory[G1SonicHandoverEnvironmentCfg]):
    """g1_sonic standing in front of the measured flight case with the PET bottle (the 5.1 harness handover scene)."""

    name: str = "g1_sonic_handover"
    _legacy_argparse_cfg_type = G1SonicHandoverEnvironmentCfg

    def build(self, cfg: G1SonicHandoverEnvironmentCfg):
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.no_task import NoTask

        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(enable_cameras=cfg.enable_cameras)
        if os.environ.get("COMPOSITE_BG"):
            cam = embodiment.camera_config.head_cam
            cam.data_types = ["rgb", "instance_id_segmentation_fast"]
            cam.colorize_instance_id_segmentation = False
        embodiment.set_initial_pose(
            Pose(position_xyz=(0.0, 0.0, STAND_Z), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
        )
        scene = Scene(assets=[self.asset_registry.get_asset_by_name("ground_plane")()])
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=NoTask(),
            env_cfg_callback=add_handover_objects,
        )


def bind_finger_material(robot: str = "/World/envs/env_.*/Robot") -> int:
    """FINGER_FRICTION on the Dex3 finger links: bound (physics purpose, stronger than descendants) on each finger
    link prim, so it reaches the colliders inside the link's instanced geometry. Returns the bindings."""
    from pxr import UsdShade

    path = "/World/Materials/dex3_finger"
    _material(FINGER_FRICTION).func(path, _material(FINGER_FRICTION))
    stage = sim_utils.get_current_stage()
    mat = UsdShade.Material(stage.GetPrimAtPath(path))
    bound = 0
    for expr in hand_filter_exprs(robot)[: len(FINGERS)]:
        for prim_path in sim_utils.find_matching_prim_paths(expr):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(prim_path)).Bind(
                mat, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
            bound += 1
    if not bound:
        raise RuntimeError("no Dex3 finger link prims found for the finger material")
    return bound


def bind_robot_looks(robot_prim: str = "/World/envs/env_0/Robot") -> int:
    """isaac_scene.py's robot materials (Isaac's URDF importer drops the URDF colours). Isaac Sim 6.1 imports the link
    geometry as instances nested along the kinematic chain (Robot/Geometry/pelvis/.../<link>/...), which cannot be edited
    inside: each link's material is bound on its own geometry children, stronger than descendants. Returns the bindings."""
    from pxr import Usd, UsdShade

    looks = {
        "g1_metal": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85,) * 3, metallic=0.4, roughness=0.4),
        "g1_dark": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.105,) * 3, metallic=0.85, roughness=0.3),
        "dex3_black": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.03, 0.03), roughness=0.4),
    }
    for name, look in looks.items():
        look.func(f"/World/Looks/{name}", look)
    stage = sim_utils.get_current_stage()
    mats = {n: UsdShade.Material(stage.GetPrimAtPath(f"/World/Looks/{n}")) for n in looks}

    # links are nested (pelvis/.../torso_link/.../wrist_yaw_link): a binding on a link would override every link below
    # it, so each link's look goes on its geometry: its instance children (named after the link, e.g.
    # left_elbow_link/left_elbow_link, left_wrist_yaw_link/left_hand_palm_link); the link Xforms are never instances
    bound = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_prim)):
        name = prim.GetName()
        if prim.IsInstanceProxy() or prim.IsInstance() or not (name.endswith("_link") or name == "pelvis"):
            continue
        for child in prim.GetChildren():
            if not child.IsInstance():
                continue
            UsdShade.MaterialBindingAPI.Apply(child).Bind(
                mats[isc.robot_look(name)], UsdShade.Tokens.strongerThanDescendants
            )
            bound += 1
    return bound
