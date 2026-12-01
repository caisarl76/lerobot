"""`replay_demos.py --external_callback arena_sonic.replay_no_camera.patch`: replay without the task's image terms.

Isaac Lab 3 humanoid tasks carry a teleop preview camera (`image_obs_list`). AutoData's generator drops it unless
images are requested (autodata_interfaces/env/isaaclab_env_interface.py); replay_demos.py keeps it, and headless
(`--viz none`, no CLI switch for cameras) the camera's render graph fails to build. This drops the same terms the
generator drops, so the replay runs the scene the demos were generated in. It also swaps the pause/play keyboard
(Se3Keyboard needs an app window, which a headless run has not) for a stub; the replay never pauses.
"""


class _NoKeyboard:
    def __init__(self, *_, **__):
        pass

    def add_callback(self, *_):
        pass

    def reset(self):
        pass


def patch():
    import isaaclab.devices as devices
    import isaaclab_tasks.utils as utils

    devices.Se3Keyboard = _NoKeyboard

    resolve = utils.resolve_task_config

    def without_cameras(*args, **kwargs):
        env_cfg, rest = resolve(*args, **kwargs)
        for name in getattr(env_cfg, "image_obs_list", []):
            term = getattr(env_cfg.observations.policy, name, None)
            sensor = term.params.get("sensor_cfg") if term is not None else None
            if sensor is not None:
                setattr(env_cfg.scene, sensor.name, None)
            setattr(env_cfg.observations.policy, name, None)
        env_cfg.image_obs_list = []
        return env_cfg, rest

    utils.resolve_task_config = without_cameras
    return None  # no arguments consumed: Hydra gets the rest unchanged
