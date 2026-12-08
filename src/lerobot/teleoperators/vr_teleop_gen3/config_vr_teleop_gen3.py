"""Configuration for Quest 3 teleoperation of a Kinova Gen3 arm."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("kinova_gen3_vr")
@dataclass
class KinovaGen3VRTeleopConfig(TeleoperatorConfig):
    """Quest-to-Gen3 differential IK settings.

    The URDF and MuJoCo body names are robot-model specific and must be supplied
    for the Gen3 model used by the simulator (or by the real robot workflow).
    """

    ws_url: str = "ws://127.0.0.1:8443/ws"
    urdf_path: Path | None = None
    ee_body_name: str = "end_effector_link"
    ee_site_name: str = "vr_ee"
    ee_site_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    ee_site_quat_wxyz: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    joint_names: list[str] = field(default_factory=lambda: [f"joint_{i}" for i in range(1, 8)])
    action_joint_names: list[str] = field(default_factory=lambda: [f"joint_id_{i}.pos" for i in range(7)])
    action_angle_unit: str = "radians"
    rest_qpos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gripper_open: float = 0.0
    gripper_closed: float = 1.0
    r_calib: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    translation_gain: float = 1.0
    rotation_gain: float = 1.0
    position_reach_limit_m: float = 0.25
    rotation_reach_limit_rad: float = 0.6
    damping: float = 0.08
    position_gain: float = 2.0
    rotation_gain_ik: float = 2.0
    nullspace_gain: float = 0.05
    max_joint_speed_rad_s: float = 0.6
    max_position_error_m: float = 0.35
    max_rotation_error_rad: float = 1.2
    frame_timeout_s: float = 0.2
    connect_timeout_s: float = 5.0
    hand: str = "right"

    def __post_init__(self) -> None:
        if self.hand not in {"left", "right"}:
            raise ValueError("hand must be 'left' or 'right'")
        if len(self.joint_names) != 7 or len(self.action_joint_names) != 7:
            raise ValueError("Kinova Gen3 teleoperation requires seven ordered arm joints")
        if len(self.rest_qpos) != 7:
            raise ValueError("rest_qpos must contain seven values in radians")
        if self.action_angle_unit not in {"radians", "degrees"}:
            raise ValueError("action_angle_unit must be 'radians' or 'degrees'")
        if len(self.r_calib) != 3 or any(len(row) != 3 for row in self.r_calib):
            raise ValueError("r_calib must be a 3x3 rotation matrix")
        rotation = np.asarray(self.r_calib, dtype=float)
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3):
            raise ValueError("r_calib must be an orthonormal rotation matrix")
        if self.damping <= 0 or self.max_joint_speed_rad_s <= 0:
            raise ValueError("damping and max_joint_speed_rad_s must be positive")
