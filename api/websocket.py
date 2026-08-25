"""
api/websocket.py — WebSocket connection manager.
Real-time updates to frontend for new theses, trades, errors, cycle events.
"""
import json
import logging

from fastapi import WebSocket

from utils.time_utils import now_ist

logger = logging.getLogger(__name__)


class WebSocketManager:
    """Manages active WebSocket connections and broadcasts events."""

    def __init__(self):
        self._connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self._connections.append(websocket)
        logger.info("WebSocket connected. Total connections: %d", len(self._connections))

    def disconnect(self, websocket: WebSocket):
        if websocket in self._connections:
            self._connections.remove(websocket)
        logger.info("WebSocket disconnected. Total connections: %d", len(self._connections))

    async def broadcast(self, data: dict):
        """Send JSON message to all connected clients."""
        if not self._connections:
            return

        if "timestamp" not in data:
            data["timestamp"] = now_ist().isoformat()

        message = json.dumps(data)
        dead_connections = []

        for ws in self._connections:
            try:
                await ws.send_text(message)
            except Exception as e:
                logger.warning("WebSocket send failed: %s", str(e))
                dead_connections.append(ws)

        for ws in dead_connections:
            self.disconnect(ws)

    async def send_quota_warning(self, tier: str, pct_used: float):
        await self.broadcast({
            "type": "quota_warning",
            "tier": tier,
            "pct_used": pct_used,
            "message": f"API quota {pct_used:.0f}% used for {tier}"
        })

    @property
    def connection_count(self) -> int:
        return len(self._connections)


# Singleton instance — shared across the app
ws_manager = WebSocketManager()
