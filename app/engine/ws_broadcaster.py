from __future__ import annotations

import asyncio
import os
import socket
from typing import Optional

from fastapi import WebSocket
from pydantic import BaseModel


def _is_private_ipv4(ip: str) -> bool:
    if ip.startswith("192.168.") or ip.startswith("10."):
        return True
    if ip.startswith("172."):
        parts = ip.split(".")
        if len(parts) == 4 and parts[1].isdigit():
            second = int(parts[1])
            return 16 <= second <= 31
    return False


def detect_lan_ips() -> list[str]:
    """Detect local non-loopback IPv4 addresses for LAN Wi-Fi phone pairing."""
    found: list[str] = []

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                found.append(ip)
        finally:
            sock.close()
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if (
                ip
                and not ip.startswith("127.")
                and not ip.startswith("169.254.")
                and ip not in found
            ):
                found.append(ip)
    except OSError:
        pass

    found.sort(key=lambda x: (0 if _is_private_ipv4(x) else 1, x))
    return found


def build_lan_urls(port: int) -> tuple[list[str], str]:
    public = os.environ.get("SNIPER_PUBLIC_URL", "").strip().rstrip("/")
    if public:
        return [public], public
    ips = detect_lan_ips()
    urls = [f"http://{ip}:{port}" for ip in ips]
    local_url = f"http://localhost:{port}"
    if local_url not in urls:
        urls.append(local_url)
    primary = f"http://{ips[0]}:{port}" if ips else local_url
    return urls, primary


class WSBroadcaster:
    """Manages active UI WebSocket connections and non-blocking state broadcast."""

    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    @property
    def client_count(self) -> int:
        return len(self.clients)

    async def register(self, ws: WebSocket, latest_payload: Optional[BaseModel] = None) -> None:
        self.clients.add(ws)
        if latest_payload is not None:
            await ws.send_text(latest_payload.model_dump_json())

    def unregister(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, payload: BaseModel) -> None:
        if not self.clients:
            return
        text = payload.model_dump_json()
        stale: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_text(text), timeout=1.5)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)
