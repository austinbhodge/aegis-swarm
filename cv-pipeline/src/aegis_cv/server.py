"""FastAPI WebSocket server for streaming annotated frames to the dashboard."""

import asyncio
import threading
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


class FrameServer:
    """Streams annotated frames over WebSocket for the confirmation dashboard."""

    def __init__(self, config: dict) -> None:
        self._host = config.get("host", "0.0.0.0")
        self._port = config.get("port", 8765)
        self._jpeg_quality = config.get("jpeg_quality", 80)

        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._threat_count = 0
        self._fps = 0.0

        self._app = self._create_app()
        self._server_thread: threading.Thread | None = None
        self._uvicorn_server: uvicorn.Server | None = None

    def _create_app(self) -> FastAPI:
        app = FastAPI(title="Aegis CV Feed")
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.get("/status")
        async def status() -> JSONResponse:
            return JSONResponse({
                "threats": self._threat_count,
                "fps": round(self._fps, 1),
                "streaming": self._latest_frame is not None,
            })

        @app.websocket("/ws/feed")
        async def feed(websocket: WebSocket) -> None:
            await websocket.accept()
            try:
                while True:
                    frame = self._get_frame_jpeg()
                    if frame is not None:
                        await websocket.send_bytes(frame)
                    await asyncio.sleep(1 / 15)  # Cap at ~15 fps
            except WebSocketDisconnect:
                pass

        return app

    def _get_frame_jpeg(self) -> bytes | None:
        with self._frame_lock:
            frame = self._latest_frame

        if frame is None:
            return None

        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality]
        success, jpeg = cv2.imencode(".jpg", frame, encode_params)
        if not success:
            return None
        return jpeg.tobytes()

    def set_frame(self, frame: np.ndarray, threat_count: int = 0, fps: float = 0.0) -> None:
        """Update the latest frame for streaming."""
        with self._frame_lock:
            self._latest_frame = frame
        self._threat_count = threat_count
        self._fps = fps

    def start(self) -> None:
        """Start the server in a background thread."""
        config = uvicorn.Config(
            self._app,
            host=self._host,
            port=self._port,
            log_level="warning",
        )
        self._uvicorn_server = uvicorn.Server(config)

        self._server_thread = threading.Thread(
            target=self._uvicorn_server.run,
            daemon=True,
        )
        self._server_thread.start()
        print(f"Frame server started on ws://{self._host}:{self._port}/ws/feed")

    def stop(self) -> None:
        """Signal the server to shut down."""
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
