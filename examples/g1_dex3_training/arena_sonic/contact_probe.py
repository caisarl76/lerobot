"""Task 5 Step 1 depth-source check (plan 2026-11-27): sign and unit of the PhysX contact separation.

The bottle stands on the parked case (resting: about 0 mm), then is spawned 5 mm into it (about -5 mm on the first
physics substep). Also prints the bottle_touch filter count (14 finger links + 2 palms + the case). Arena container:
  python /code/arena_sonic/contact_probe.py --device cpu g1_sonic_handover
"""

import json
import os


def main():
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    parser = get_isaaclab_arena_cli_parser()
    args, _ = parser.parse_known_args()
    with SimulationAppContext(args):
        import isaac_scene as isc
        import torch
        import warp as wp
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import arena_sonic.handover  # noqa: F401
        from arena_sonic.g1_robot import min_separation_m
        from arena_sonic.handover import CASE_COL, PARK_CASE

        parser = get_isaaclab_arena_environments_cli_parser(parser)
        args, hydra = parser.parse_known_args()
        env = get_arena_builder_from_cli(args, hydra_overrides=hydra).make_registered()
        env.reset()
        u = env.unwrapped
        bottle, dev = u.scene["bottle"], u.device
        origin = u.scene.env_origins[0]
        act = torch.zeros(u.num_envs, 78, device=dev)
        view = u.scene["bottle_touch"].contact_view
        out = {"filter_count": int(view.filter_count), "expected": CASE_COL + 1}
        top = isc.TABLE_TOP_Z

        def place(dz):
            pose = torch.tensor(
                [[PARK_CASE[0], PARK_CASE[1], top + isc.BOTTLE_H / 2 + dz, 0, 0, 0, 1]], device=dev
            )
            pose[:, :3] += origin
            bottle.write_root_pose_to_sim(pose)
            bottle.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))

        place(0.0)
        for _ in range(25):  # 0.5 s resting
            env.step(act)
        out["resting_sep_mm"] = 1000 * float(min_separation_m(env, "bottle", [CASE_COL])[0])
        out["resting_low_z_above_top_mm"] = 1000 * float(
            wp.to_torch(bottle.data.root_link_pos_w)[0, 2] - origin[2] - isc.BOTTLE_H / 2 - top
        )
        place(-0.005)
        u.scene.write_data_to_sim()
        u.sim.step(render=False)  # one physics substep: the contact is generated at the spawned depth
        out["sunk_5mm_first_substep_sep_mm"] = 1000 * float(min_separation_m(env, "bottle", [CASE_COL])[0])
        for _ in range(3):
            u.sim.step(render=False)
        out["sunk_5mm_after_3_more_substeps_sep_mm"] = 1000 * float(
            min_separation_m(env, "bottle", [CASE_COL])[0]
        )
        # friction as PhysX holds it (static, dynamic, restitution per shape): DEX3_FRICTION / OBJ_FRICTION check
        bm = (
            bottle.root_view.get_material_properties()
            if hasattr(bottle, "root_view")
            else bottle.root_physx_view.get_material_properties()
        )
        rob = u.scene["robot"]
        rm = (
            rob.root_view.get_material_properties()
            if hasattr(rob, "root_view")
            else rob.root_physx_view.get_material_properties()
        )
        bm, rm = (
            wp.to_torch(bm) if not isinstance(bm, torch.Tensor) else bm,
            wp.to_torch(rm) if not isinstance(rm, torch.Tensor) else rm,
        )
        out["bottle_shape_friction"] = [
            [round(float(v), 3) for v in row] for row in bm.reshape(-1, 3).tolist()
        ]
        vals, counts = torch.unique(rm.reshape(-1, 3)[:, 0].cpu(), return_counts=True)
        out["robot_shape_static_friction_counts"] = {
            round(float(v), 3): int(c) for v, c in zip(vals, counts, strict=True)
        }
        print("[contact_probe] " + json.dumps(out), flush=True)
        ok = out["filter_count"] == out["expected"] and abs(out["resting_sep_mm"]) < 1.0
        ok &= -6.0 < out["sunk_5mm_first_substep_sep_mm"] < -4.0
        print("[contact_probe] DEPTH " + ("PASS" if ok else "CHECK"), flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
