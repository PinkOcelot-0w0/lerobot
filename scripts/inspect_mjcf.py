#!/usr/bin/env python
"""Print the joint, actuator, camera, and keyframe names in an MJCF model."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    args = parser.parse_args()

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(args.model_path.expanduser().resolve()))
    for kind, count, enum in (
        ("joint", model.njnt, mujoco.mjtObj.mjOBJ_JOINT),
        ("actuator", model.nu, mujoco.mjtObj.mjOBJ_ACTUATOR),
        ("camera", model.ncam, mujoco.mjtObj.mjOBJ_CAMERA),
        ("keyframe", model.nkey, mujoco.mjtObj.mjOBJ_KEY),
    ):
        names = [mujoco.mj_id2name(model, enum, index) for index in range(count)]
        print(f"{kind}s: {', '.join(name for name in names if name) or '(none)'}")


if __name__ == "__main__":
    main()
