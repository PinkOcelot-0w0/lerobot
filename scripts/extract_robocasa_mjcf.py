#!/usr/bin/env python
"""Extract a static RoboCasa episode MJCF from a LeRobot-format dataset."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import shutil


def extract_model(dataset_root: Path, episode_index: int, output: Path | None = None) -> Path:
    episode_dir = dataset_root.expanduser().resolve() / "extras" / f"episode_{episode_index:06d}"
    source = episode_dir / "model.xml.gz"
    if not source.is_file():
        raise FileNotFoundError(f"RoboCasa episode model not found: {source}")
    destination = output.expanduser().resolve() if output else episode_dir / "model.xml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(source, "rb") as compressed, destination.open("wb") as xml_file:
        shutil.copyfileobj(compressed, xml_file)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Root of a RoboCasa LeRobot-format dataset")
    parser.add_argument("episode_index", type=int)
    parser.add_argument("--output", type=Path, help="Output XML path (defaults beside model.xml.gz)")
    args = parser.parse_args()
    print(extract_model(args.dataset_root, args.episode_index, args.output))


if __name__ == "__main__":
    main()
