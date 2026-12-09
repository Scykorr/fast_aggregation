"""UDP-пакет присутствия. В нём же короткий снимок CPU, RAM и GPU."""

from __future__ import annotations

import json

from fast_aggregation.constants import DISCOVERY_MAGIC, PROTOCOL_VERSION
from fast_aggregation.models import Announce
from fast_aggregation.security.token import attach_mac, mac_ok


def encode_announce(announce: Announce, token: str | None = None) -> bytes:
    payload = {
        "v": PROTOCOL_VERSION,
        "magic": DISCOVERY_MAGIC,
        "kind": "announce",
        **announce.to_dict(),
    }
    if token:
        payload = attach_mac(payload, token)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def decode_announce(packet: bytes, token: str | None = None) -> Announce | None:
    try:
        text = packet.decode("utf-8")
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("magic") != DISCOVERY_MAGIC or data.get("v") != PROTOCOL_VERSION:
        return None
    if data.get("kind") != "announce":
        return None
    if token is not None and not mac_ok(data, token):
        return None
    try:
        http_port = int(data["http_port"])
        rpc_port = int(data["rpc_port"])
        node_id = str(data["node_id"]).strip()
        host = str(data["advertise_host"]).strip()
        name = str(data["name"]).strip() or node_id
    except (KeyError, TypeError, ValueError):
        return None
    if not node_id or not host:
        return None
    if not _valid_port(http_port) or not _valid_port(rpc_port):
        return None
    return Announce(
        node_id=node_id,
        name=name,
        advertise_host=host,
        http_port=http_port,
        rpc_port=rpc_port,
        os_name=str(data.get("os_name") or ""),
        arch=str(data.get("arch") or ""),
        preferred_backend=str(data.get("preferred_backend") or "auto"),
        software=str(data.get("software") or ""),
        version=str(data.get("version") or ""),
        paired=bool(data.get("paired", True)),
        summary=str(data.get("summary") or ""),
        role=str(data.get("role") or "node"),
        fingerprint=str(data.get("fingerprint") or ""),
        resources=data.get("resources") if isinstance(data.get("resources"), dict) else None,
        resource_error=str(data.get("resource_error") or "") if "resource_error" in data else "",
        rpc_running=bool(data["rpc_running"]) if isinstance(data.get("rpc_running"), bool) else None,
        rpc_error=str(data["rpc_error"]) if isinstance(data.get("rpc_error"), str) else None,
        rpc_pid=int(data["rpc_pid"]) if isinstance(data.get("rpc_pid"), int) and int(data["rpc_pid"]) > 0 else None,
        http_scheme=str(data.get("http_scheme") or ""),
    )


def _valid_port(port: int) -> bool:
    return 1 <= port <= 65535
