"""Entry point for the vendored vr-teleop-kit WebXR relay."""

from lerobot.utils.import_utils import require_package


def main() -> None:
    require_package("fastapi", extra="vr_teleop")
    require_package("uvicorn", extra="vr_teleop")
    from .upstream_server import main as run_server

    run_server()
