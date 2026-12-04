"""Пакет пробуждения. MAC запоминает координатор, когда узел отвечает в первый раз."""

from __future__ import annotations

import re
import socket

_MAC = re.compile(r"^([0-9a-f]{2}:){5}[0-9a-f]{2}$")


def normalize_mac(value: str) -> str:
    text = (value or "").strip().lower().replace("-", ":")
    if not _MAC.match(text):
        return ""
    if text == "00:00:00:00:00:00":
        return ""
    return text


def magic_packet(mac: str) -> bytes:
    cleaned = normalize_mac(mac)
    if not cleaned:
        raise ValueError("Нужен MAC вида aa:bb:cc:dd:ee:ff")
    raw = bytes(int(part, 16) for part in cleaned.split(":"))
    return b"\xff" * 6 + raw * 16


def send_magic(mac: str, broadcast: str = "255.255.255.255", port: int = 9) -> None:
    packet = magic_packet(mac)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(packet, (broadcast, int(port)))
    finally:
        sock.close()
