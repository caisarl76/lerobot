"""G1 + Dex3 robot-side helpers in Arena: palm and wrist frames, the finger filter of an object's contact sensor,
a hold detector and finger-object penetration depth (plan 2026-11-27, Task 5).

An object `obj` that hands touch carries a ContactSensorCfg named `{obj}_touch` on its rigid body, filtered with
`hand_filter_exprs()` (+ optional extra bodies after them): column m of its force matrix is the force from
HAND_LINKS[m] (the 14 Dex3 finger links, then each side's wrist_yaw_link, which carries the merged palm).
Isaac Sim 6.1 nests the robot's link prims along the kinematic chain and a physics glob `*` spans one path segment,
so each link gets its full path (one filter per link, in HAND_LINKS order).
"""

from __future__ import annotations

import torch

SIDES = ("left", "right")
_CHAINS = (("thumb_0",), ("thumb_0", "thumb_1"), ("thumb_0", "thumb_1", "thumb_2"), ("index_0",),
           ("index_0", "index_1"), ("middle_0",), ("middle_0", "middle_1"))  # fmt: skip
FINGERS = tuple(f"{s}_hand_{c[-1]}_link" for s in SIDES for c in _CHAINS)
PALMS = tuple(f"{s}_wrist_yaw_link" for s in SIDES)  # the URDF merges the Dex3 palm into wrist_yaw_link
HAND_LINKS = FINGERS + PALMS
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def hand_filter_exprs(robot: str = "{ENV_REGEX_NS}/Robot") -> list[str]:
    def wrist(s):
        return f"{robot}/Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link/" + "/".join(
            f"{s}_{j}_link" for j in _ARM
        )

    fingers = [
        f"{wrist(s)}/" + "/".join(f"{s}_hand_{link}_link" for link in c) for s in SIDES for c in _CHAINS
    ]
    return fingers + [wrist(s) for s in SIDES]


def finger_columns(side: str) -> tuple[list[int], list[int]]:
    """(thumb columns, index/middle columns) of `side` in the force matrix."""
    cols = [m for m, n in enumerate(FINGERS) if n.startswith(f"{side}_")]
    return [m for m in cols if "thumb" in FINGERS[m]], [m for m in cols if "thumb" not in FINGERS[m]]


def cylinder_low_z(
    pos_z: torch.Tensor, quat_xyzw: torch.Tensor, radius: float, height: float
) -> torch.Tensor:
    """Lowest point of a cylinder (axis = body z) at any tilt: centre z - (h/2 |cos t| + r sin t)."""
    x, y = quat_xyzw[..., 0], quat_xyzw[..., 1]
    cos_t = (1 - 2 * (x * x + y * y)).abs()  # R22 = world z of the body axis
    return pos_z - (height / 2 * cos_t + radius * (1 - cos_t * cos_t).clamp(min=0).sqrt())


def hold_count(count: torch.Tensor, thumb_force, finger_force, min_force_n: float) -> torch.Tensor:
    """Consecutive ticks on which a thumb link and an index/middle link each push above min_force_n."""
    on = (thumb_force > min_force_n).any(-1) & (finger_force > min_force_n).any(-1)
    return torch.where(on, count + 1, torch.zeros_like(count))


def _body_pose(env, body: str):
    import warp as wp

    u = env.unwrapped
    robot = u.scene["robot"]
    i = list(robot.body_names).index(body)
    pos = wp.to_torch(robot.data.body_link_pos_w)[:, i] - u.scene.env_origins
    return pos, wp.to_torch(robot.data.body_link_quat_w)[:, i]


def wrist_pose(env, side: str):
    """`{side}_wrist_yaw_link` (AutoData's control frame): (pos[N,3] env-origin relative, quat_xyzw[N,4])."""
    return _body_pose(env, f"{side}_wrist_yaw_link")


def palm_pose(env, side: str):
    """Palm point = mean of the index_0 and middle_0 links (as the judge and the replay record); wrist rotation."""
    pos = torch.stack([_body_pose(env, f"{side}_hand_{f}_0_link")[0] for f in ("index", "middle")]).mean(0)
    return pos, wrist_pose(env, side)[1]


def touch_forces(env, obj_name: str) -> torch.Tensor:
    """|normal force| per filter column of the object's sensor: [N, M] (HAND_LINKS first, then any extra filters)."""
    import warp as wp

    f = wp.to_torch(env.unwrapped.scene[f"{obj_name}_touch"].data.normal_force_matrix_w)
    return f.reshape(f.shape[0], -1, 3).norm(dim=-1)


def min_separation_m(env, obj_name: str, columns) -> torch.Tensor:
    """Smallest PhysX contact separation between the object and the listed filter columns, last physics substep:
    [N] (< 0 = penetration, inf = no contact)."""
    import warp as wp

    u = env.unwrapped
    view = u.scene[f"{obj_name}_touch"].contact_view
    _, _, _, sep, counts, starts = view.get_contact_data(dt=u.physics_dt)
    sep = wp.to_torch(sep).reshape(-1).cpu()
    counts = wp.to_torch(counts).reshape(view.sensor_count, view.filter_count).cpu()
    starts = wp.to_torch(starts).reshape(view.sensor_count, view.filter_count).cpu()
    out = torch.full((view.sensor_count,), float("inf"))
    for i in range(view.sensor_count):  # one sensor body per env: sensor i = env i
        for m in columns:
            c, s = int(counts[i, m]), int(starts[i, m])
            if c:
                out[i] = min(out[i], float(sep[s : s + c].min()))
    return out.to(u.device)


def max_penetration_m(env, obj_name: str) -> torch.Tensor:
    """Deepest hand-object penetration this tick (>= 0, fingers and palm), from the last physics substep's contacts."""
    return (-min_separation_m(env, obj_name, range(len(HAND_LINKS)))).clamp(min=0.0)


class HoldDetector:
    """`touching`: a thumb link and an index/middle link of `side` each push on the object above min_force_n for
    min_ticks consecutive ticks. `grasped`: touching and the object's lowest point >= 2 cm above where it started
    (captured by reset(), after the object is placed)."""

    LIFT_M = 0.02

    def __init__(self, env, side: str, obj_name: str, min_force_n: float = 0.5, min_ticks: int = 10):
        self.env, self.obj_name, self.min_force_n, self.min_ticks = env, obj_name, min_force_n, min_ticks
        self.thumb, self.fingers = finger_columns(side)
        self.obj = env.unwrapped.scene[obj_name]
        spawn = self.obj.cfg.spawn
        self.radius, self.height = float(spawn.radius), float(spawn.height)
        n = env.unwrapped.num_envs
        self.count = torch.zeros(n, dtype=torch.long, device=env.unwrapped.device)
        self.start_low_z = None

    def low_z(self) -> torch.Tensor:
        import warp as wp

        u = self.env.unwrapped
        pos = wp.to_torch(self.obj.data.root_link_pos_w)[:, 2] - u.scene.env_origins[:, 2]
        return cylinder_low_z(pos, wp.to_torch(self.obj.data.root_link_quat_w), self.radius, self.height)

    def reset(self) -> None:
        self.count.zero_()
        self.start_low_z = self.low_z()

    def update(self):
        if self.start_low_z is None:
            self.reset()
        f = touch_forces(self.env, self.obj_name)
        self.count = hold_count(self.count, f[:, self.thumb], f[:, self.fingers], self.min_force_n)
        touching = self.count >= self.min_ticks
        return touching, touching & (self.low_z() - self.start_low_z >= self.LIFT_M)
