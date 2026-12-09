"""MuJoCo differential IK for a seven-axis Kinova Gen3 MJCF."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


class Gen3IK:
    """Damped least-squares pose controller with joint-limit and speed bounds."""

    def __init__(self, model_path: str | Path, site_name: str, joint_names: list[str],
                 rest_qpos: list[float] | None, damping: float, nullspace_gain: float,
                 max_joint_speed_rad_s: float) -> None:
        model_path = Path(model_path).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Kinova Gen3 MuJoCo model not found: {model_path}")
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"MuJoCo model has no end-effector site {site_name!r}")
        self.joint_ids: list[int] = []
        self.qpos_adr: list[int] = []
        self.dof_adr: list[int] = []
        self.limits: list[tuple[float, float]] = []
        for name in joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"MuJoCo model has no Gen3 joint named {name!r}")
            if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Gen3 joint {name!r} must be a hinge joint")
            self.joint_ids.append(joint_id)
            self.qpos_adr.append(int(self.model.jnt_qposadr[joint_id]))
            self.dof_adr.append(int(self.model.jnt_dofadr[joint_id]))
            if self.model.jnt_limited[joint_id]:
                lo, hi = self.model.jnt_range[joint_id]
            else:
                lo, hi = -np.inf, np.inf
            self.limits.append((float(lo), float(hi)))
        if rest_qpos is None:
            key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
            initial_q = self.model.qpos0.copy()
            if key_id >= 0:
                initial_q = self.model.key_qpos[key_id].copy()
            rest_qpos = [initial_q[address] for address in self.qpos_adr]
        self.q = np.asarray(rest_qpos, dtype=np.float64).copy()
        self.rest_q = self.q.copy()
        self.damping = float(damping)
        self.nullspace_gain = float(nullspace_gain)
        self.max_joint_speed = float(max_joint_speed_rad_s)
        self._sync()

    def _sync(self) -> None:
        for qpos_adr, value in zip(self.qpos_adr, self.q, strict=True):
            self.data.qpos[qpos_adr] = value
        mujoco.mj_forward(self.model, self.data)

    def fk(self) -> tuple[np.ndarray, np.ndarray]:
        self._sync()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id])
        return self.data.site_xpos[self.site_id].copy(), quat

    def step(self, target_pos: np.ndarray, target_quat: np.ndarray, dt: float,
             position_gain: float, rotation_gain: float,
             max_position_error: float, max_rotation_error: float) -> np.ndarray:
        current_pos, current_quat = self.fk()
        pos_error = np.asarray(target_pos, dtype=np.float64) - current_pos
        pos_norm = float(np.linalg.norm(pos_error))
        if pos_norm > max_position_error:
            pos_error *= max_position_error / pos_norm
        rot_error = np.zeros(3, dtype=np.float64)
        mujoco.mju_subQuat(rot_error, np.asarray(target_quat, dtype=np.float64), current_quat)
        rot_norm = float(np.linalg.norm(rot_error))
        if rot_norm > max_rotation_error:
            rot_error *= max_rotation_error / rot_norm
        error = np.concatenate([position_gain * pos_error, rotation_gain * rot_error])

        jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, self.site_id)
        jac = np.vstack([jac_pos[:, self.dof_adr], jac_rot[:, self.dof_adr]])
        # DLS pseudoinverse avoids the singularity spikes common to a plain inverse.
        gram = jac @ jac.T + self.damping**2 * np.eye(6)
        pinv = jac.T @ np.linalg.solve(gram, np.eye(6))
        dq = pinv @ error
        if self.nullspace_gain:
            nullspace = np.eye(7) - pinv @ jac
            dq += nullspace @ (self.nullspace_gain * (self.rest_q - self.q))
        max_step = self.max_joint_speed * max(float(dt), 0.0)
        dq = np.clip(dq, -max_step, max_step)
        self.q += dq
        for i, (lo, hi) in enumerate(self.limits):
            self.q[i] = np.clip(self.q[i], lo, hi)
        self._sync()
        return self.q.copy()
