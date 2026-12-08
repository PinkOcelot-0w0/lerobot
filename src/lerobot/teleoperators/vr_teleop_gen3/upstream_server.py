"""Minimal WebXR WebSocket relay adapted from Apache-2.0 vr-teleop-kit.

Camera/WebRTC publishing is intentionally omitted. The upstream Quest UI still
handles controller tracking, clutch controls, calibration and pose streaming.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger("lerobot.vr_teleop")
WEB_DIR = Path(__file__).parent / "web"
RELAY_TYPES = {"xr_frame", "ik_state", "config_update", "request_settings", "haptic_calibrate", "haptic_calibrate_result"}
app = FastAPI()
clients: set[WebSocket] = set()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    clients.add(websocket)
    await websocket.send_json({"type": "camera_list", "cameras": []})
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue
            message_type = message.get("type")
            if message_type in RELAY_TYPES:
                stale: list[WebSocket] = []
                for client in tuple(clients):
                    if client is websocket:
                        continue
                    try:
                        await client.send_text(raw)
                    except Exception:
                        stale.append(client)
                clients.difference_update(stale)
            elif message_type == "ping":
                await websocket.send_json({"echo": message, "server_time": time.time()})
            elif message_type == "latency_report":
                logger.info("VR transport latency report: %s", message)
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(websocket)


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Quest WebXR teleoperation page and pose relay.")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 for LAN access.")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--ssl-keyfile", default=None)
    parser.add_argument("--ssl-certfile", default=None)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        ssl_keyfile=args.ssl_keyfile,
        ssl_certfile=args.ssl_certfile,
    )
