"""Run a saved MuJoCo MJCF model directly, without a task-framework runtime."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .utils import RobotObservation, canonical_observation

__all__ = ["canonical_observation", "conventions", "env_fns"]


class MJCFSceneEnv(gym.Env):
    """Position-control Gym wrapper over a saved MuJoCo scene.

    It resets from the MJCF `home` keyframe (or `qpos0`) and ends episodes at
    a fixed horizon. It does not implement task rewards or scene randomization.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        task: str,
        model_path: str,
        joint_names: Sequence[str],
        actuator_names: Sequence[str],
        state_names: Sequence[str],
        action_names: Sequence[str],
        action_scales: Sequence[float] = (),
        action_offsets: Sequence[float] = (),
        camera_names: Sequence[str] = ("wrist",),
        fps: int = 30,
        image_width: int = 640,
        image_height: int = 480,
        episode_length: int = 1000,
    ) -> None:
        import mujoco

        super().__init__()
        self.task_description = task
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {self.model_path}")
        if len(joint_names) != len(state_names) or len(actuator_names) != len(action_names):
            raise ValueError("Joint/state and actuator/action names must have matching lengths")
        if action_scales and len(action_scales) != len(action_names):
            raise ValueError("action_scales must have one value per action")
        if action_offsets and len(action_offsets) != len(action_names):
            raise ValueError("action_offsets must have one value per action")
        if fps <= 0 or episode_length <= 0 or image_width <= 0 or image_height <= 0:
            raise ValueError("fps, episode_length and image dimensions must be positive")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.fps = int(fps)
        self.task = task
        self._max_episode_steps = int(episode_length)
        self._elapsed_steps = 0
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.joint_names = tuple(joint_names)
        self.state_names = tuple(state_names)
        self.action_names = tuple(action_names)
        self.action_scales = np.asarray(action_scales or [1.0] * len(action_names), dtype=np.float32)
        self.action_offsets = np.asarray(action_offsets or [0.0] * len(action_names), dtype=np.float32)
        self.camera_names = tuple(camera_names)
        self.joint_qpos_addresses = []
        for name in self.joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"MuJoCo scene has no joint named {name!r}")
            if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Joint {name!r} must be a hinge joint")
            self.joint_qpos_addresses.append(int(self.model.jnt_qposadr[joint_id]))
        self.actuator_ids = []
        for name in actuator_names:
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if actuator_id < 0:
                raise ValueError(f"MuJoCo scene has no actuator named {name!r}")
            self.actuator_ids.append(actuator_id)
        for camera_name in self.camera_names:
            if camera_name and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name) < 0:
                raise ValueError(f"MuJoCo scene has no camera named {camera_name!r}")
        self._home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self._substeps = max(1, round(1.0 / (self.fps * self.model.opt.timestep)))
        self.observation_space = spaces.Dict(
            {
                "agent_pos": spaces.Box(-np.inf, np.inf, shape=(len(self.state_names),), dtype=np.float32),
                "pixels": spaces.Dict(
                    {
                        camera or "image": spaces.Box(
                            0, 255, (self.image_height, self.image_width, 3), dtype=np.uint8
                        )
                        for camera in self.camera_names
                    }
                ),
            }
        )
        self.action_space = spaces.Box(-np.inf, np.inf, shape=(len(self.action_names),), dtype=np.float32)
        self._renderer = None
        self._closed = False

    def _observe(self) -> RobotObservation:
        import mujoco

        mujoco.mj_forward(self.model, self.data)
        state = np.asarray([self.data.qpos[i] for i in self.joint_qpos_addresses], dtype=np.float32)
        pixels: dict[str, np.ndarray] = {}
        if self.camera_names:
            if self._renderer is None:
                self._renderer = mujoco.Renderer(
                    self.model, height=self.image_height, width=self.image_width
                )
            for camera_name in self.camera_names:
                self._renderer.update_scene(self.data, camera=camera_name or None)
                pixels[camera_name or "image"] = self._renderer.render().copy()
        return {"agent_pos": state, "pixels": pixels}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        import mujoco

        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self._home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key_id)
        self._elapsed_steps = 0
        return self._observe(), {"is_success": False, "task": self.task}

    def step(self, action: np.ndarray):
        import mujoco

        action = np.asarray(action, dtype=np.float32)
        if action.shape != (len(self.action_names),):
            raise ValueError(f"Expected action shape {(len(self.action_names),)}, got {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("MuJoCo joint targets must all be finite")
        controls = action * self.action_scales + self.action_offsets
        for actuator_id, value in zip(self.actuator_ids, controls, strict=True):
            if self.model.actuator_ctrllimited[actuator_id]:
                lo, hi = self.model.actuator_ctrlrange[actuator_id]
                value = np.clip(value, lo, hi)
            self.data.ctrl[actuator_id] = value
        mujoco.mj_step(self.model, self.data, nstep=self._substeps)
        self._elapsed_steps += 1
        truncated = self._elapsed_steps >= self._max_episode_steps
        return self._observe(), 0.0, False, truncated, {"is_success": False, "task": self.task}

    def render(self) -> np.ndarray:
        obs = self._observe()
        if not obs["pixels"]:
            raise RuntimeError("This MJCF environment has no configured cameras")
        return next(iter(obs["pixels"].values()))

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._closed = True


def env_fns(
    task: str,
    n_envs: int,
    *,
    model_path: str,
    joint_names: Sequence[str],
    actuator_names: Sequence[str],
    state_names: Sequence[str],
    action_names: Sequence[str],
    action_scales: Sequence[float] = (),
    action_offsets: Sequence[float] = (),
    camera_names: Sequence[str] = ("wrist",),
    fps: int = 30,
    image_width: int = 640,
    image_height: int = 480,
    episode_length: int = 1000,
) -> dict[str, dict[int, list[Callable[[], gym.Env]]]]:
    """Create factories for one static MJCF task scene."""
    make = partial(
        MJCFSceneEnv,
        task=task,
        model_path=model_path,
        joint_names=tuple(joint_names),
        actuator_names=tuple(actuator_names),
        state_names=tuple(state_names),
        action_names=tuple(action_names),
        action_scales=tuple(action_scales),
        action_offsets=tuple(action_offsets),
        camera_names=tuple(camera_names),
        fps=fps,
        image_width=image_width,
        image_height=image_height,
        episode_length=episode_length,
    )
    return {task: {0: [make] * n_envs}}


def conventions(kwargs: dict[str, Any]) -> dict[str, Any]:
    joints = tuple(kwargs.get("joint_names", [f"joint_{i}" for i in range(1, 8)]))
    return {
        "fps": kwargs.get("fps", 30),
        "control_mode": "position",
        "semantics": "mjcf-joint-position-v1",
        "state_names": tuple(kwargs.get("state_names", [f"joint_id_{i}.pos" for i in range(len(joints))])),
        "action_names": tuple(kwargs.get("action_names", [f"joint_id_{i}.pos" for i in range(len(joints))])),
        "robot_type": kwargs.get("robot_type", "kinova_gen3"),
    }

