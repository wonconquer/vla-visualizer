"""LeRobot 0.6.1 environment boundary. Only reset uses an official initial state."""

import hashlib
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from vla_visualizer.simulation.tasks import active_task, task_spec
from vla_visualizer.simulation.cpu_runtime import cpu_profile, prepare_scene_assets

from vla_visualizer.config import path_setting
from vla_visualizer.execution.jobs import atomic_json
from vla_visualizer.simulation.compatibility import (
    SUITE,
    verify_assets,
    assets_dir,
)


def scene_rgb(observation):
    """Agentview RGB in the same orientation as LeRobot's policy input."""
    import numpy as np

    return np.ascontiguousarray(observation["pixels"]["image"][::-1, ::-1])


def validate_scene(observation):
    for camera in ("image", "image2"):
        rgb = observation["pixels"][camera]
        if (
            rgb.shape != (256, 256, 3) or rgb.dtype.name != "uint8"
            or not any(rgb[:, :, c].min() < rgb[:, :, c].max() for c in range(3))
        ):
            raise ValueError(f"Invalid genuine RGB observation from {camera}")


def import_libero(render_assets=None, config=None):
    """Configure the pinned task assets before LIBERO initializes its package."""
    spec = importlib.util.find_spec("libero")
    if spec is None:
        raise ModuleNotFoundError("No module named 'libero'", name="libero")
    package = Path(next(iter(spec.submodule_search_locations))) / "libero"
    root = assets_dir() if render_assets is None else render_assets
    config = config or path_setting("VLA_LIBERO_CONFIG", ".cache/libero/config")
    config.mkdir(parents=True, exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    backend = os.environ.get("MUJOCO_GL")
    if backend in {"egl", "osmesa"}:
        os.environ["PYOPENGL_PLATFORM"] = backend
    # JSON is valid YAML. Keep LIBERO config and all asset lookups project-local.
    atomic_json(
        config / "config.yaml",
        {
            "benchmark_root": str(package),
            "assets": str(root),
            "bddl_files": str(package / "bddl_files"),
            "init_states": str(package / "init_files"),
            "datasets": str(config / "unused_datasets"),
        },
    )
    import libero.libero as runtime

    runtime._assets_path_cache = str(root)
    return runtime


class LiberoEnvironment:
    def __init__(self, task_id=None):
        self.task = active_task() if task_id is None else task_spec(task_id)
        self.env = None
        self.asset_workspace = None

    def reset(self, seed: int):
        manifest = verify_assets()
        resized = {}
        compact = cpu_profile()
        if compact:
            self.asset_workspace = TemporaryDirectory(
                prefix="libero-render-", dir=os.environ.get("VLA_SIM_TEMP_DIR")
            )
            root = Path(self.asset_workspace.name)
            resized = prepare_scene_assets(assets_dir(), root / "assets", manifest)
            import_libero(root / "assets", root / "config")
        else:
            import_libero()
        from libero.libero import benchmark
        from lerobot.envs.libero import LiberoEnv

        suite = benchmark.get_benchmark_dict()[SUITE](task_order_index=0)
        native = suite.get_task(self.task.id)
        if native.name != self.task.name:
            raise RuntimeError("Installed LIBERO task ID/order differs from the reviewed source.")
        bddl = Path(suite.get_task_bddl_file_path(self.task.id))
        if hashlib.sha256(bddl.read_bytes()).hexdigest() != self.task.bddl_sha256:
            raise RuntimeError("Installed LIBERO goal definition differs from the reviewed source.")
        self.env = LiberoEnv(
            task_suite=suite,
            task_id=self.task.id,
            task_suite_name=SUITE,
            obs_type="pixels_agent_pos",
            observation_height=256,
            observation_width=256,
            init_states=True,
            episode_index=0,
            n_envs=1,
            num_steps_wait=10,
            control_freq=20,
            control_mode="relative",
            hard_reset=not compact,
        )
        observation, info = self.env.reset(seed=seed)
        validate_scene(observation)
        controller = self.env._env.robots[0].controller
        import numpy as np

        if not controller.use_delta or not np.allclose(
            controller.output_max, [0.05] * 3 + [0.5] * 3
        ):
            raise RuntimeError("OSC_POSE relative action scaling differs from the reviewed source.")
        self.controller_metadata = {
            "class": type(controller).__name__,
            "task_bddl_sha256": self.task.bddl_sha256,
            "use_delta": bool(controller.use_delta),
            "input_min": np.asarray(controller.input_min).tolist(),
            "input_max": np.asarray(controller.input_max).tolist(),
            "output_min": np.asarray(controller.output_min).tolist(),
            "output_max": np.asarray(controller.output_max).tolist(),
            "physics_timestep_seconds": float(self.env._env.sim.model.opt.timestep),
            "control_frequency_hz": 20,
            "cpu_profile": "compact" if compact else "reference",
            "resized_render_textures": resized,
            "warmup_control_steps": 10,
            "official_initial_state_index": 0,
            "asset_lookup": "project manifest / explicit hf-libero runtime cache path",
        }
        return observation, info

    def step(self, action):
        return self.env.step(action)

    def simulator_time(self) -> float:
        return float(self.env._env.sim.data.time)

    def close(self):
        try:
            if self.env is not None:
                self.env.close()
        finally:
            self.env = None
            if self.asset_workspace is not None:
                self.asset_workspace.cleanup()
                self.asset_workspace = None
