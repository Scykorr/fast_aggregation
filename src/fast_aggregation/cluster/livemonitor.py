"""Живой мониторинг API-запросов и расхода VRAM по ролям."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Any


ROLE_LABELS = {
    "llm": "LLM",
    "embedding": "Embeddings",
    "rerank": "Reranker",
}


class LiveMonitor:
    def __init__(self, *, history: int = 64) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, dict] = {}
        self._queue_waits: deque[float] = deque(maxlen=history)
        self._speeds: deque[float] = deque(maxlen=history)
        self._role_last: dict[str, float] = {}
        self._completed = 0

    def begin(
        self,
        *,
        route: str,
        role: str = "llm",
        model: str = "",
        queued_at: float | None = None,
    ) -> str:
        token = uuid.uuid4().hex
        now = time.time()
        wait = max(0.0, now - float(queued_at or now))
        with self._lock:
            self._active[token] = {
                "id": token,
                "route": route,
                "role": role,
                "model": model,
                "started_at": now,
                "queue_wait_sec": wait,
                "tokens": 0,
                "tps": None,
            }
            self._queue_waits.append(wait)
            self._role_last[role] = now
        return token

    def note_tokens(self, token: str, tokens: int, elapsed_sec: float | None = None) -> None:
        with self._lock:
            item = self._active.get(token)
            if not item:
                return
            item["tokens"] = max(0, int(tokens))
            if elapsed_sec and elapsed_sec > 0:
                item["tps"] = round(item["tokens"] / float(elapsed_sec), 2)

    def end(self, token: str, *, tokens: int | None = None) -> None:
        with self._lock:
            item = self._active.pop(token, None)
            if not item:
                return
            self._completed += 1
            started = float(item.get("started_at") or time.time())
            elapsed = max(0.001, time.time() - started)
            count = int(tokens if tokens is not None else item.get("tokens") or 0)
            if count > 0:
                self._speeds.append(count / elapsed)
            role = str(item.get("role") or "llm")
            self._role_last[role] = time.time()

    def touch_role(self, role: str) -> None:
        with self._lock:
            self._role_last[str(role)] = time.time()

    def role_idle_sec(self, role: str, now: float | None = None) -> float | None:
        with self._lock:
            stamp = self._role_last.get(str(role))
        if stamp is None:
            return None
        return max(0.0, float(now if now is not None else time.time()) - float(stamp))

    def snapshot(self, *, vram: dict | None = None, queue: dict | None = None) -> dict:
        with self._lock:
            active = [dict(item) for item in self._active.values()]
            waits = list(self._queue_waits)
            speeds = list(self._speeds)
            role_last = dict(self._role_last)
            completed = self._completed
        avg_wait = round(sum(waits) / len(waits), 3) if waits else 0.0
        avg_tps = round(sum(speeds) / len(speeds), 2) if speeds else None
        current_tps = None
        for item in active:
            if item.get("tps") is not None:
                current_tps = item["tps"]
                break
        return {
            "active": sorted(active, key=lambda row: row.get("started_at") or 0),
            "active_count": len(active),
            "completed": completed,
            "queue": queue or {},
            "queue_wait_avg_sec": avg_wait,
            "queue_wait_current_sec": active[0]["queue_wait_sec"] if active else 0.0,
            "tps_avg": avg_tps,
            "tps_current": current_tps,
            "role_last_request": role_last,
            "vram": vram or {},
        }


def vram_by_role(service: Any) -> dict:
    """Оценка занятой VRAM по ролям рядом с эффективной квотой."""

    roles = getattr(service, "_roles", {}) or {}
    launch = getattr(service, "_launch", None) or {}
    profile = getattr(service, "_profile", None) or {}
    rows = {
        "llm": {
            "label": ROLE_LABELS["llm"],
            "used_mb": float(getattr(service, "_running_gpu_mb", 0) or 0),
            "model": str((launch or profile).get("model_path") or "") or None,
            "running": str(getattr(service, "phase", "") or "") == "running",
        },
        "embedding": {
            "label": ROLE_LABELS["embedding"],
            "used_mb": float((roles.get("embedding") or {}).get("vram_mb") or (roles.get("embedding") or {}).get("need_mb") or 0),
            "model": str((roles.get("embedding") or {}).get("model_path") or "") or None,
            "running": bool((roles.get("embedding") or {}).get("running") or (roles.get("embedding") or {}).get("ready")),
        },
        "rerank": {
            "label": ROLE_LABELS["rerank"],
            "used_mb": float((roles.get("rerank") or {}).get("vram_mb") or (roles.get("rerank") or {}).get("need_mb") or 0),
            "model": str((roles.get("rerank") or {}).get("model_path") or "") or None,
            "running": bool((roles.get("rerank") or {}).get("running") or (roles.get("rerank") or {}).get("ready")),
        },
    }
    quota_mb = None
    method = getattr(service, "effective_cluster_vram_mb", None)
    if callable(method):
        try:
            quota_mb = method()
        except Exception:
            quota_mb = None
    if quota_mb is None:
        try:
            from fast_aggregation.cluster.vramquota import effective_vram_mb

            free = 0.0
            for node in service.listed_nodes():
                for gpu in ((node.get("resources") or {}).get("gpus") or []):
                    free += float(gpu.get("vram_free_mb") or 0)
            quota_mb = effective_vram_mb(free, local_cap_mb=None, coordinator_cap_mb=None)
        except Exception:
            quota_mb = None
    used = sum(float(row["used_mb"] or 0) for row in rows.values())
    return {
        "roles": rows,
        "used_mb": used,
        "quota_mb": quota_mb,
        "free_within_quota_mb": None if quota_mb is None else max(0.0, float(quota_mb) - used),
    }


def get_monitor(service: Any) -> LiveMonitor:
    monitor = getattr(service, "_live_monitor", None)
    if isinstance(monitor, LiveMonitor):
        return monitor
    monitor = LiveMonitor()
    service._live_monitor = monitor
    return monitor
