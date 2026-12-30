"""Реестр узлов: UDP-объявления, ручное добавление и опрос HTTP."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from fast_aggregation.constants import PEER_TTL_SEC, STALE_NODE_SEC
from fast_aggregation.models import Announce, ClusterNode, MachineResources, NodeLimits, resources_from_dict


@dataclass
class TrackedNode:
    node_id: str
    name: str
    host: str
    http_port: int
    rpc_port: int
    os_name: str = ""
    arch: str = ""
    preferred_backend: str = "auto"
    source: str = "discovery"
    last_seen: float = 0.0
    resources: MachineResources | None = None
    rpc_running: bool = False
    rpc_backend: str | None = None
    rpc_error: str | None = None
    last_error: str | None = None
    manual: bool = False
    rtt_ms: float | None = None
    bandwidth_mbps: float | None = None
    limits: NodeLimits | None = None
    paired: bool = True
    summary: str = ""
    version: str = ""
    resource_error: str = ""
    rpc_pid: int | None = None
    reach: dict | None = None
    mac: str = ""
    fingerprint: str = ""
    rpc_cache: dict | None = None
    max_vram_mb: int | None = None

    def online(self, now: float, ttl: float) -> bool:
        return (now - self.last_seen) <= ttl

    def to_cluster_node(self, now: float, ttl: float) -> ClusterNode:
        return ClusterNode(
            node_id=self.node_id,
            name=self.name,
            host=self.host,
            http_port=self.http_port,
            rpc_port=self.rpc_port,
            online=self.online(now, ttl),
            resources=self.resources,
            preferred_backend=self.preferred_backend,
            source="manual" if self.manual else self.source,
            rtt_ms=self.rtt_ms,
            bandwidth_mbps=self.bandwidth_mbps,
            limits=self.limits,
            resource_error=self.resource_error,
            max_vram_mb=self.max_vram_mb,
        )

    def to_public(self, now: float, ttl: float) -> dict:
        from fast_aggregation.cluster.identity import node_label
        from fast_aggregation.version import version_status

        status = version_status(self.version)
        return {
            "node_id": self.node_id,
            "name": self.name,
            "label": node_label(self.name, self.host, self.node_id),
            "host": self.host,
            "http_port": self.http_port,
            "rpc_port": self.rpc_port,
            "os_name": self.os_name,
            "arch": self.arch,
            "preferred_backend": self.preferred_backend,
            "source": "manual" if self.manual else self.source,
            "online": self.online(now, ttl),
            "last_seen": self.last_seen,
            "age_sec": round(max(0.0, now - self.last_seen), 1),
            "resources": self.resources.to_dict() if self.resources else None,
            "rpc": {
                "running": self.rpc_running,
                "backend": self.rpc_backend,
                "error": self.rpc_error,
                "pid": self.rpc_pid,
                "port": self.rpc_port,
            },
            "resource_error": self.resource_error,
            "reach": dict(self.reach) if isinstance(self.reach, dict) else None,
            "last_error": self.last_error,
            "availability": "unavailable" if not self.online(now, ttl) or (self.last_error or "").startswith("недоступен") else "ok",
            "rtt_ms": self.rtt_ms,
            "bandwidth_mbps": self.bandwidth_mbps,
            "limits": self.limits.to_dict() if self.limits else None,
            "paired": self.paired,
            "summary": self.summary,
            "version": self.version,
            "version_mismatch": status["mismatch"],
            "version_detail": status["detail"],
            "mac": self.mac,
            "rpc_cache": dict(self.rpc_cache) if isinstance(self.rpc_cache, dict) else None,
            "max_vram_mb": self.max_vram_mb,
            "vram_quota": self._vram_quota_view(),
        }


    def _vram_quota_view(self) -> dict:
        from fast_aggregation.cluster.vramquota import effective_vram_mb, mb_to_gb, normalize_cap_mb, quota_label

        total = 0
        free = 0
        if self.resources is not None:
            for gpu in self.resources.gpus:
                total += int(gpu.vram_total_mb or 0)
                free += int(gpu.vram_free_mb if gpu.vram_free_mb is not None else (gpu.vram_total_mb or 0))
        local = normalize_cap_mb(self.max_vram_mb)
        coordinator = normalize_cap_mb(self.limits.memory_cap_mb if self.limits else None)
        effective = effective_vram_mb(free, local_cap_mb=local, coordinator_cap_mb=coordinator) if (local or coordinator) else None
        return {
            "local_mb": local,
            "coordinator_mb": coordinator,
            "total_mb": total or None,
            "free_mb": free or None,
            "effective_mb": effective,
            "local_gb": mb_to_gb(local),
            "coordinator_gb": mb_to_gb(coordinator),
            "label": quota_label(total_mb=total, effective_mb=effective, local_cap_mb=local, coordinator_cap_mb=coordinator),
        }


def peer_ttl_sec() -> float:
    """PEER_TTL_SEC, либо FASTAGG_PEER_TTL из окружения, если он задан и больше нуля."""

    import os

    raw = os.environ.get("FASTAGG_PEER_TTL", "").strip()
    if not raw:
        return PEER_TTL_SEC
    try:
        value = float(raw)
    except ValueError:
        return PEER_TTL_SEC
    return value if value > 0 else PEER_TTL_SEC


@dataclass
class NodeRegistry:
    ttl: float = field(default_factory=peer_ttl_sec)
    _nodes: dict[str, TrackedNode] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def upsert_announce(self, announce: Announce, now: float | None = None) -> TrackedNode:
        moment = time.time() if now is None else now
        with self._lock:
            current = self._nodes.get(announce.node_id)
            if current is None:
                current = TrackedNode(
                    node_id=announce.node_id,
                    name=announce.name,
                    host=announce.advertise_host,
                    http_port=announce.http_port,
                    rpc_port=announce.rpc_port,
                )
                self._nodes[announce.node_id] = current
            current.name = announce.name
            current.host = announce.advertise_host
            current.http_port = announce.http_port
            current.rpc_port = announce.rpc_port
            current.os_name = announce.os_name
            current.arch = announce.arch
            current.preferred_backend = announce.preferred_backend or "auto"
            if announce.version:
                current.version = announce.version
            if isinstance(announce.resources, dict):
                current.resources = resources_from_dict(announce.resources)
                current.os_name = current.resources.os_name or current.os_name
                current.arch = current.resources.arch or current.arch
            if announce.resource_error or isinstance(announce.resources, dict):
                current.resource_error = announce.resource_error or ""
            if announce.rpc_running is not None:
                current.rpc_running = announce.rpc_running
            if announce.rpc_error is not None:
                current.rpc_error = announce.rpc_error or None
            if announce.rpc_pid:
                current.rpc_pid = announce.rpc_pid
            if announce.fingerprint:
                current.fingerprint = announce.fingerprint
            if getattr(announce, "max_vram_mb", None) is not None:
                current.max_vram_mb = announce.max_vram_mb
            current.last_seen = moment
            current.source = "manual" if current.manual else "discovery"
            return self._dedupe_locked(current)

    def upsert_details(
        self,
        node_id: str,
        *,
        name: str | None = None,
        host: str | None = None,
        http_port: int | None = None,
        rpc_port: int | None = None,
        resources: MachineResources | None = None,
        preferred_backend: str | None = None,
        rpc_running: bool | None = None,
        rpc_backend: str | None = None,
        rpc_error: str | None = None,
        rpc_pid: int | None = None,
        resource_error: str | None = None,
        reach: dict | None = None,
        last_error: str | None = None,
        manual: bool | None = None,
        rtt_ms: float | None = None,
        reset_rtt: bool = False,
        bandwidth_mbps: float | None = None,
        limits: NodeLimits | None = None,
        paired: bool | None = None,
        summary: str | None = None,
        version: str | None = None,
        mac: str | None = None,
        rpc_cache: dict | None = None,
        max_vram_mb: int | None = None,
        set_max_vram: bool = False,
        seen: bool = True,
        now: float | None = None,
    ) -> TrackedNode:
        moment = time.time() if now is None else now
        with self._lock:
            current = self._nodes.get(node_id)
            if current is None:
                current = TrackedNode(
                    node_id=node_id,
                    name=name or node_id,
                    host=host or "",
                    http_port=http_port or 0,
                    rpc_port=rpc_port or 0,
                )
                self._nodes[node_id] = current
            if name:
                current.name = name
            if host:
                current.host = host
            if http_port:
                current.http_port = http_port
            if rpc_port:
                current.rpc_port = rpc_port
            if resources is not None:
                current.resources = resources
                current.os_name = resources.os_name
                current.arch = resources.arch
            if preferred_backend:
                current.preferred_backend = preferred_backend
            if rpc_running is not None:
                current.rpc_running = rpc_running
            if rpc_backend is not None:
                current.rpc_backend = rpc_backend
            if rpc_error is not None:
                current.rpc_error = rpc_error
            if rpc_pid is not None:
                current.rpc_pid = rpc_pid or None
            if resource_error is not None:
                current.resource_error = resource_error
            if reach is not None:
                current.reach = reach or None
            if last_error is not None:
                current.last_error = last_error
            if manual is not None:
                current.manual = manual
            if rtt_ms is not None:
                current.rtt_ms = rtt_ms
            elif reset_rtt:
                current.rtt_ms = None
            if bandwidth_mbps is not None:
                current.bandwidth_mbps = bandwidth_mbps
            if limits is not None:
                current.limits = limits
            if paired is not None:
                current.paired = paired
            if summary is not None:
                current.summary = summary
            if version is not None:
                current.version = version
            if mac and not current.mac:
                from fast_aggregation.cluster.wol import normalize_mac

                current.mac = normalize_mac(mac)
            if rpc_cache is not None:
                current.rpc_cache = dict(rpc_cache) if rpc_cache else None
            if set_max_vram or max_vram_mb is not None:
                from fast_aggregation.cluster.vramquota import normalize_cap_mb

                current.max_vram_mb = normalize_cap_mb(max_vram_mb)
            if seen:
                current.last_seen = moment
            return self._dedupe_locked(current)

    def touch(self, node_id: str, now: float | None = None) -> bool:
        """Освежить last_seen без опроса. Для собственного узла координатора после сна."""

        moment = time.time() if now is None else now
        with self._lock:
            current = self._nodes.get(node_id)
            if current is None:
                return False
            current.last_seen = moment
            return True

    def mark_error(self, node_id: str, message: str) -> None:
        with self._lock:
            current = self._nodes.get(node_id)
            if current is not None:
                current.last_error = message

    def mark_unavailable(self, node_id: str, message: str = "недоступен") -> None:
        with self._lock:
            current = self._nodes.get(node_id)
            if current is not None:
                current.last_error = message if message.startswith("недоступен") else f"недоступен: {message}"

    def expire(self, now: float | None = None, keep: set[str] | None = None) -> list[str]:
        """Убирает записи, которые молчат дольше STALE_NODE_SEC. Свой узел не трогает."""

        moment = time.time() if now is None else now
        kept = keep or set()
        with self._lock:
            stale = [
                node.node_id
                for node in self._nodes.values()
                if node.node_id not in kept and moment - node.last_seen > STALE_NODE_SEC
            ]
            for node_id in stale:
                self._nodes.pop(node_id, None)
            return stale

    def _dedupe_locked(self, current: TrackedNode) -> TrackedNode:
        """Один компьютер — одна запись. Остаётся более новая и более полная."""

        drop: list[str] = []
        for other in list(self._nodes.values()):
            if other.node_id == current.node_id or not _same_machine(current, other):
                continue
            if _keep_score(current) >= _keep_score(other):
                drop.append(other.node_id)
            else:
                drop.append(current.node_id)
                break
        for node_id in drop:
            self._nodes.pop(node_id, None)
        if current.node_id in self._nodes:
            return current
        survivors = [node for node in self._nodes.values() if _same_machine(current, node)]
        return survivors[0] if survivors else current

    def remove(self, node_id: str) -> bool:
        with self._lock:
            return self._nodes.pop(node_id, None) is not None

    def get(self, node_id: str) -> TrackedNode | None:
        with self._lock:
            return self._nodes.get(node_id)

    def cluster_nodes(self, now: float | None = None) -> list[ClusterNode]:
        moment = time.time() if now is None else now
        with self._lock:
            nodes = [node.to_cluster_node(moment, self.ttl) for node in self._nodes.values()]
        nodes.sort(key=lambda item: (item.name.lower(), item.node_id))
        return nodes

    def public_nodes(self, now: float | None = None) -> list[dict]:
        moment = time.time() if now is None else now
        with self._lock:
            rows = [node.to_public(moment, self.ttl) for node in self._nodes.values()]
        rows.sort(key=lambda item: (str(item["name"]).lower(), str(item["node_id"])))
        return rows


def _same_machine(left: TrackedNode, right: TrackedNode) -> bool:
    """Один адрес или один отпечаток — одна машина, даже если node_id разный."""

    if left.host and right.host and left.host == right.host:
        return True
    if left.mac and right.mac and left.mac == right.mac:
        return True
    if left.fingerprint and right.fingerprint and left.fingerprint == right.fingerprint:
        return True
    return False


def _keep_score(node: TrackedNode) -> tuple:
    has_resources = 1 if node.resources is not None else 0
    real_name = 0 if node.node_id == "coordinator" or node.name in {"coordinator", node.host} else 1
    return (has_resources, real_name, node.last_seen)
