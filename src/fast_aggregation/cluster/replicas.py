"""Реплики: у каждого узла своя копия GGUF, запрос идёт на наименее загруженную."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_copy(local_size: int, local_hash: str, remote_size: int | None, remote_hash: str | None) -> bool:
    """Повторно не копируем, если на узле уже лежит тот же размер и тот же sha256."""

    if not local_size or not local_hash:
        return True
    return not (remote_size == local_size and (remote_hash or "").lower() == local_hash.lower())


def pick_replica(replicas: list[dict], online_ids: set[str]) -> dict | None:
    ready = [
        item
        for item in replicas
        if item.get("state") == "available" and item.get("node_id") in online_ids
    ]
    if not ready:
        return None
    return min(ready, key=lambda item: (int(item.get("inflight") or 0), str(item.get("name") or "")))


def note_replica_link(replicas: list[dict], node_id: str, online: bool) -> None:
    """Пропажа связи прячет реплику. Возврат связи включает её без нового копирования."""

    for item in replicas:
        if item.get("node_id") != node_id:
            continue
        if not online and item.get("state") == "available":
            item["state"] = "unavailable"
            item["error"] = "недоступен"
        elif online and item.get("state") == "unavailable":
            item["state"] = "available"
            item["error"] = None


def replica_public(item: dict) -> dict:
    return {
        "node_id": item.get("node_id"),
        "name": item.get("name"),
        "host": item.get("host"),
        "port": item.get("port"),
        "state": item.get("state") or "unavailable",
        "error": item.get("error"),
        "model": item.get("model"),
        "inflight": int(item.get("inflight") or 0),
        "copied": bool(item.get("copied")),
        "bytes_done": int(item.get("bytes_done") or 0),
        "bytes_total": int(item.get("bytes_total") or 0),
    }
