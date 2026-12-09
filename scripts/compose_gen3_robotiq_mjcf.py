#!/usr/bin/env python
"""Compose the checked-in Kinova Gen3 and Robotiq 2F-85 MJCF descriptions."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
GEN3 = ROOT / "assets" / "kinova_gen3" / "gen3.xml"
GRIPPER = ROOT / "assets" / "robotiq_2f85" / "2f85.xml"
OUTPUT = ROOT / "assets" / "kinova_gen3" / "gen3_robotiq.xml"
SCENE = ROOT / "assets" / "kinova_gen3" / "scene.xml"


def _section(root: ET.Element, name: str) -> ET.Element:
    node = root.find(name)
    if node is None:
        node = ET.SubElement(root, name)
    return node


def compose(*, write_scene: bool = True) -> Path:
    gen3_root = ET.parse(GEN3).getroot()
    gripper_root = ET.parse(GRIPPER).getroot()
    compiler = gen3_root.find("compiler")
    if compiler is None:
        raise ValueError("Gen3 MJCF must declare a compiler element")
    # One compiler meshdir is shared by both models; make source paths explicit.
    compiler.set("meshdir", ".")

    gen3_assets = _section(gen3_root, "asset")
    for mesh in gen3_assets.findall("mesh"):
        mesh.set("file", f"assets/{mesh.get('file')}")
    gripper_assets = gripper_root.find("asset")
    if gripper_assets is None:
        raise ValueError("Robotiq MJCF has no asset section")
    for asset in gripper_assets:
        asset = copy.deepcopy(asset)
        if asset.tag == "mesh" and asset.get("file"):
            asset.set("file", f"../robotiq_2f85/assets/{asset.get('file')}")
        gen3_assets.append(asset)

    gen3_defaults = _section(gen3_root, "default")
    gripper_defaults = gripper_root.find("default")
    if gripper_defaults is not None:
        imported_defaults = copy.deepcopy(list(gripper_defaults))
        for default in imported_defaults:
            for nested in default.iter("default"):
                if nested.get("class") in {"visual", "collision"}:
                    nested.set("class", f"robotiq_{nested.get('class')}")
            gen3_defaults.append(default)

    gen3_world = _section(gen3_root, "worldbody")
    bracelet = gen3_world.find(".//body[@name='bracelet_link']")
    if bracelet is None:
        raise ValueError("Gen3 MJCF has no bracelet_link body")
    pinch_site = bracelet.find("site[@name='pinch_site']")
    if pinch_site is None:
        raise ValueError("Gen3 MJCF has no pinch_site")
    pinch_site.set("pos", "0 0 -0.181525")
    pinch_site.set("quat", "0 1 0 0")

    gripper_world = gripper_root.find("worldbody")
    gripper_base = None if gripper_world is None else gripper_world.find("body[@name='base_mount']/body[@name='base']")
    if gripper_base is None:
        raise ValueError("Robotiq MJCF must contain base_mount/base bodies")
    gripper_base = copy.deepcopy(gripper_base)
    # Kinova's end-effector flange already provides the mechanical coupling.
    gripper_base.set("pos", "0 0 -0.06149039")
    gripper_base.set("quat", "0 -1 1 0")
    for geom in gripper_base.iter("geom"):
        if geom.get("class") in {"visual", "collision"}:
            geom.set("class", f"robotiq_{geom.get('class')}")
    bracelet.append(gripper_base)

    for section_name in ("contact", "tendon", "equality"):
        source_section = gripper_root.find(section_name)
        if source_section is not None:
            target_section = _section(gen3_root, section_name)
            for child in source_section:
                target_section.append(copy.deepcopy(child))

    gen3_actuators = _section(gen3_root, "actuator")
    gripper_actuators = gripper_root.find("actuator")
    if gripper_actuators is None:
        raise ValueError("Robotiq MJCF has no actuator section")
    for actuator in gripper_actuators:
        actuator = copy.deepcopy(actuator)
        actuator.set("name", "gripper_actuator")
        gen3_actuators.append(actuator)

    keyframes = gen3_root.find("keyframe")
    if keyframes is not None:
        for key in keyframes.findall("key"):
            qpos = key.get("qpos", "").split()
            ctrl = key.get("ctrl", "").split()
            key.set("qpos", " ".join([*qpos, *(["0"] * 8)]))
            key.set("ctrl", " ".join([*ctrl, "0"]))

    ET.indent(gen3_root, space="  ")
    OUTPUT.write_bytes(ET.tostring(gen3_root, encoding="utf-8", xml_declaration=True))
    if write_scene:
        scene_root = ET.parse(SCENE).getroot()
        include = scene_root.find("include")
        if include is None:
            include = ET.SubElement(scene_root, "include")
        include.set("file", "gen3_robotiq.xml")
        ET.indent(scene_root, space="  ")
        SCENE.write_bytes(ET.tostring(scene_root, encoding="utf-8", xml_declaration=True))
    return OUTPUT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-scene-update", action="store_true", help="Write gen3_robotiq.xml only")
    args = parser.parse_args()
    print(compose(write_scene=not args.no_scene_update))


if __name__ == "__main__":
    main()
