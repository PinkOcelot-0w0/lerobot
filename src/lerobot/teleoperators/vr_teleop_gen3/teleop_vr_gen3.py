"""Meta Quest WebXR teleoperator for a Kinova Gen3, with MuJoCo IK."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.lerobot_types import RobotAction
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import require_package

from .config_vr_teleop_gen3 import KinovaGen3VRTeleopConfig

if TYPE_CHECKING:
    from .ik_gen3 import Gen3IK

logger = logging.getLogger(__name__)


def _quat_xyzw_to_wxyz(q: list[float]) -> np.ndarray:
    return np.asarray([q[3], q[0], q[1], q[2]], dtype=np.float64)


class KinovaGen3VRTeleoperator(Teleoperator):
    """Reads Quest XR poses from vr-teleop-kit relay and returns Gen3 joint targets."""

    config_class = KinovaGen3VRTeleopConfig
    name = "kinova_gen3_vr"

    def __init__(self, config: KinovaGen3VRTeleopConfig):
        require_package("mujoco", extra="vr_teleop")
        require_package("websockets", extra="vr_teleop")
        super().__init__(config)
        self.config = config
        self._solver: Gen3IK | None = None
        self._lock = threading.Lock()
        self._frame: dict[str, Any] | None = None
        self._frame_time = 0.0
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws = None
        self._mapper: Any | None = None
        self._last_action_time = time.perf_counter()
        self._rotation_calib = np.asarray(config.r_calib, dtype=np.float64)
        self._last_gripper = float(config.gripper_open)

    @property
    def action_features(self) -> dict:
        features: dict[str, type] = dict.fromkeys(self.config.action_joint_names, float)
        if self.config.gripper_action_name:
            features[self.config.gripper_action_name] = float
        return features

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if self._connected:
            raise RuntimeError(f"{self} is already connected")
        if not self.config.model_path.expanduser().is_file():
            raise FileNotFoundError(f"Kinova Gen3 MuJoCo XML not found: {self.config.model_path}")
        from .ik_gen3 import Gen3IK
        from .core.pose_mapping import ClutchPoseMapper

        self._solver = Gen3IK(
            self.config.model_path, self.config.ee_site_name, self.config.joint_names,
            self.config.rest_qpos, self.config.damping, self.config.nullspace_gain,
            self.config.max_joint_speed_rad_s,
        )
        self._mapper = ClutchPoseMapper(
            R=self._rotation_calib,
            scale=self.config.translation_gain,
            scale_rotation=self.config.rotation_gain,
            pos_reach_limit=self.config.position_reach_limit_m,
            rot_reach_limit=self.config.rotation_reach_limit_rad,
        )
        self._stop.clear()
        self._connected = True
        self._thread = threading.Thread(target=self._run_ws_loop, name="quest-gen3-ws", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + self.config.connect_timeout_s
        while time.monotonic() < deadline:
            if self._loop is not None:
                break
            time.sleep(0.02)

    def disconnect(self) -> None:
        if not self._connected:
            return
        self._connected = False
        self._stop.set()
        if self._loop is not None:
            future = asyncio.run_coroutine_threadsafe(self._close_ws(), self._loop)
            try:
                future.result(timeout=1.0)
            except Exception:
                logger.debug("Quest WebSocket was already closed", exc_info=True)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        self._solver = None
        self._mapper = None

    def calibrate(self) -> None:
        return

    def configure(self) -> None:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected")

    def get_action(self) -> RobotAction:
        if not self._connected or self._solver is None:
            raise DeviceNotConnectedError(f"{self} is not connected")
        with self._lock:
            frame = self._frame
            frame_time = self._frame_time
        angle_scale = 180.0 / np.pi if self.config.action_angle_unit == "degrees" else 1.0
        action = {
            name: float(value * angle_scale)
            for name, value in zip(self.config.action_joint_names, self._solver.q, strict=True)
        }
        if self.config.gripper_action_name:
            action[self.config.gripper_action_name] = self._last_gripper
        if frame is None or time.monotonic() - frame_time > self.config.frame_timeout_s:
            if self._mapper is not None:
                self._mapper.disengage()
            return action
        controller = (frame.get("controllers") or {}).get(self.config.hand)
        if not controller:
            if self._mapper is not None:
                self._mapper.disengage()
            return action
        buttons = controller.get("buttons") or []
        clutch = bool(buttons[1].get("p")) if len(buttons) > 1 else False
        trigger = float(buttons[0].get("v", 0.0)) if buttons else 0.0
        trigger = float(np.clip(trigger, 0.0, 1.0))
        ctrl_pos = np.asarray(controller.get("position", [0, 0, 0]), dtype=np.float64)
        ctrl_quat = _quat_xyzw_to_wxyz(controller.get("orientation", [0, 0, 0, 1]))
        ee_pos, ee_quat = self._solver.fk()
        if self._mapper is None:
            return action
        if clutch and not self._mapper.engaged:
            self._mapper.engage(ctrl_pos, ctrl_quat, ee_pos, ee_quat)
        if clutch and self._mapper.engaged:
            target = self._mapper.target(ctrl_pos, ctrl_quat, ee_pos, ee_quat)
            if target is None:
                return action
            target_pos, target_quat = target
            now = time.perf_counter()
            dt = min(max(now - self._last_action_time, 0.0), 0.1)
            self._last_action_time = now
            q = self._solver.step(
                target_pos, target_quat, dt,
                self.config.position_gain, self.config.rotation_gain_ik,
                self.config.max_position_error_m, self.config.max_rotation_error_rad,
            )
            action.update(
                {name: float(value * angle_scale) for name, value in zip(self.config.action_joint_names, q, strict=True)}
            )
            self._last_gripper = float(
                self.config.gripper_open + trigger * (self.config.gripper_closed - self.config.gripper_open)
            )
            if self.config.gripper_action_name:
                action[self.config.gripper_action_name] = self._last_gripper
        elif not clutch:
            self._mapper.disengage()
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        del feedback

    def _run_ws_loop(self) -> None:
        asyncio.run(self._ws_main())

    async def _close_ws(self) -> None:
        if self._ws is not None:
            await self._ws.close()

    async def _ws_main(self) -> None:
        import websockets

        self._loop = asyncio.get_running_loop()
        backoff = 0.25
        while not self._stop.is_set():
            try:
                async with websockets.connect(self.config.ws_url, open_timeout=self.config.connect_timeout_s) as ws:
                    self._ws = ws
                    backoff = 0.25
                    async for raw in ws:
                        try:
                            message = json.loads(raw)
                        except (json.JSONDecodeError, TypeError):
                            continue
                        if message.get("type") == "xr_frame":
                            with self._lock:
                                self._frame = message
                                self._frame_time = time.monotonic()
                        elif message.get("type") == "request_settings":
                            continue
            except Exception as exc:
                if not self._stop.is_set():
                    logger.warning("Quest relay disconnected (%s); retrying", type(exc).__name__)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 3.0)
            finally:
                self._ws = None

