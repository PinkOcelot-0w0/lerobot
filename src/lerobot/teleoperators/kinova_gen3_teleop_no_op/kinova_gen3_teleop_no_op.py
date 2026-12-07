from typing import Any

from ..teleoperator import Teleoperator
from .config_kinova_gen3_teleop_no_op import KinovaGen3TeleopNoOpConfig


class KinovaGen3TeleopNoOp(Teleoperator):
    """Emit zero-valued position targets for workflows requiring a teleoperator."""

    config_class = KinovaGen3TeleopNoOpConfig
    name = "kinova_gen3_teleop_no_op"

    def __init__(self, config: KinovaGen3TeleopNoOpConfig):
        super().__init__(config)
        self._connected = False

    @property
    def action_features(self) -> dict[str, type]:
        return {**{f"joint_id_{i}.pos": float for i in range(7)}, "gripper.pos": float}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        self._connected = True

    def calibrate(self) -> None:
        return

    def configure(self) -> None:
        return

    def get_action(self) -> dict[str, Any]:
        return {**{f"joint_id_{i}.pos": 0.0 for i in range(7)}, "gripper.pos": 0.0}

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        del feedback

    def disconnect(self) -> None:
        self._connected = False
