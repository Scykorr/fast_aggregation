"""Кластер не гасит модель на координаторе, если пропал второй узел или его LAN-адрес."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.models import NodeLimits, PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine


class _Node:
    def __init__(self, node_id: str = "desk") -> None:
        self.settings = type("S", (), {"node_id": node_id, "name": "DESKTOP-AKTF4DT", "bind_host": "10.32.237.25"})()
        self.resources = None
        self._aux: dict = {}
        self.calls: list[tuple] = []

    def refresh_resources(self):
        return None

    def describe(self):
        return {"node_id": self.settings.node_id, "advertise_host": "127.0.0.1", "name": "DESKTOP-AKTF4DT", "http_port": 18090, "rpc_port": 50052}

    def start_aux(self, role, model_path, port, extra_args):
        self.calls.append((role, port))
        self._aux[role] = {"process": type("P", (), {"running": lambda self: True})(), "port": port}

    def stop_aux(self, role, force=False):
        self._aux.pop(role, None)

    def stop_rpc(self, force=False):
        return None


class _Client:
    def fetch(self, host, port):
        raise FastAggError("нет связи")

    def model_exists(self, host, port, path):
        return {"present": False}


def _service(tmp_path: Path) -> CoordinatorService:
    registry = NodeRegistry(ttl=12)
    now = time.time()
    registry.upsert_details(
        "desk",
        name="DESKTOP-AKTF4DT",
        host="10.32.237.25",
        http_port=18090,
        rpc_port=50052,
        resources=machine(gpus=[gpu(name="RTX 5060 Ti", total=16311, free=2200)]),
        now=now,
    )
    registry.upsert_details(
        "dod",
        name="DOD-VC",
        host="10.32.237.73",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(name="RTX 5060 Ti", total=16311, free=14000)]),
        now=now,
    )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=_Node(), client=_Client(), background=False)
    service.public_host = "10.32.237.25"
    service._host_name = "DESKTOP-AKTF4DT"
    service._lan_ips = ["10.32.237.25"]
    service._tcp_open = lambda host, port, timeout=0.4: host != "10.32.237.73"
    return service


def _plan_local() -> PlacementPlan:
    return PlacementPlan([PlannedDevice("desk", "DESKTOP-AKTF4DT", "10.32.237.25", 50052, 18090, 0, "cuda", "5060", "gpu", 14000, 1, 14000)])


def test_missing_worker_moves_roles_and_keeps_the_local_llm(tmp_path: Path):
    service = _service(tmp_path)
    model = tmp_path / "bge-m3-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    service.phase = "running"
    service.plan = _plan_local()
    service._launch = {"model_path": str(tmp_path / "Qwen3-14B-Q5_K_M.gguf"), "ctx_size": 8192}
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "up",
            "node_id": "dod",
            "host": "10.32.237.73",
            "node_label": "DOD-VC · 10.32.237.73",
            "model_path": str(model),
            "port": 18081,
            "argv": ["-ngl", "0"],
            "device": "cpu",
            "pin": False,
        }
    }
    service.registry.upsert_details("dod", now=time.time() - 100)
    service.reconcile_aux()
    spec = service._roles["embedding"]
    assert spec["node_id"] == "desk"
    assert spec["host"] == "127.0.0.1"
    assert service.phase == "running"
    assert "DESKTOP-AKTF4DT недоступен" not in (service.error or "")


def test_excluded_worker_is_not_chosen_for_auto_placement(tmp_path: Path):
    service = _service(tmp_path)
    service.registry.upsert_details("dod", limits=NodeLimits(excluded=True), seen=False)
    spec = {"role": "embedding", "n_ctx": 512, "argv": ["-ngl", "0"]}
    picked = service._best_aux_node(spec, str(tmp_path / "bge-m3-Q8_0.gguf"))
    assert picked is not None
    assert picked.node_id == "desk"


def test_worker_down_from_the_start_places_roles_on_the_coordinator(tmp_path: Path):
    service = _service(tmp_path)
    service.registry.upsert_details("dod", now=time.time() - 100)
    model = tmp_path / "bge-m3-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    assigned = service.assign_role("embedding", None, str(model))
    assert assigned["node_id"] == "desk"


def test_poll_does_not_block_on_a_hung_upload(tmp_path: Path):
    service = _service(tmp_path)
    model = tmp_path / "bge-reranker-v2-m3-Q8_0.gguf"
    model.write_bytes(b"x" * 1024)

    def hang(*_args, **_kwargs):
        time.sleep(3)
        return ""

    service._upload_aux_model = hang
    service._roles = {
        "rerank": {
            "role": "rerank",
            "status": "assigned",
            "node_id": "dod",
            "host": "10.32.237.73",
            "model_path": str(model),
            "port": 18082,
            "argv": ["-ngl", "0"],
            "device": "cpu",
        }
    }
    service.client.model_exists = lambda *_args, **_kwargs: {"present": False}
    started = time.monotonic()
    service._poll_once()
    assert time.monotonic() - started < 2
    own = next(node for node in service.registry.cluster_nodes() if node.node_id == "desk")
    assert own.online is True


def test_coordinator_is_not_a_shed_reason(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service.plan = PlacementPlan(
        [PlannedDevice("stale-id", "DESKTOP-AKTF4DT", "10.32.237.25", 50052, 18090, 0, "cuda", "5060", "gpu", 14000, 1, 14000)]
    )
    service._launch = {"model_path": "Qwen3-14B-Q5_K_M.gguf"}
    service.registry.upsert_details("stale-id", name="DESKTOP-AKTF4DT", host="10.32.237.25", http_port=18090, rpc_port=50052, now=time.time() - 100)
    assert service._confirmed_shed() == []
    assert "DESKTOP-AKTF4DT недоступен" not in (service.error or "")


def test_pinned_role_is_not_moved_silently(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service._roles = {
        "rerank": {
            "role": "rerank",
            "status": "up",
            "node_id": "dod",
            "host": "10.32.237.73",
            "node_label": "DOD-VC",
            "model_path": "bge.gguf",
            "port": 18082,
            "pin": True,
        }
    }
    service.registry.upsert_details("dod", now=time.time() - 100)
    service.reconcile_aux()
    assert service._roles["rerank"]["node_id"] == "dod"
    assert "Перенести на координатор" in (service._role_banner or "")


def test_stale_heartbeat_with_open_port_does_not_restart_the_split(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service._launch = {"model_path": "Qwen3-Coder-30B.gguf", "ctx_size": 8192, "parallel": 1}
    service.plan = PlacementPlan(
        [
            PlannedDevice("desk", "DESKTOP-AKTF4DT", "10.32.237.25", 50052, 18090, 0, "cuda", "5060", "gpu", 8000, 1, 8000),
            PlannedDevice("dod", "DOD-VC", "10.32.237.73", 50052, 47080, 0, "cuda", "5060", "gpu", 8000, 1, 8000),
        ]
    )
    service.registry.upsert_details("dod", now=time.time() - 100)
    service._tcp_open = lambda host, port, timeout=0.4: True
    assert service._degrade_pending() is False
    calls = []
    service.start_cluster = lambda **kwargs: calls.append(kwargs) or {"phase": "running"}
    service._tcp_open = lambda host, port, timeout=0.4: False
    assert service._degrade_pending() is True
    service._run_degrade_once()
    service._run_degrade_once()
    assert len(calls) == 1
    assert service._degrade_once is True


def test_restarts_reset_after_stable_running_and_stop_is_audited(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service._restarts = 4
    service._degrade_once = True
    service._running_since = time.time() - 301
    service._note_stable_running()
    assert service._restarts == 0
    service._roles = {"embedding": {"role": "embedding", "status": "up", "node_id": "desk", "host": "127.0.0.1", "port": 18081, "model_path": "bge.gguf"}}
    service.stop_cluster(reason="Остановить всё", actor="пользователь")
    text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "Остановить всё" in text
    assert "пользователь" in text
    assert service._roles["embedding"]["status"] == "stopped"
    assert service._roles["embedding"]["host"] == ""


def test_lost_lan_address_keeps_the_coordinator_running_on_loopback(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service.plan = _plan_local()
    service._launch = {"model_path": "Qwen3-14B-Q5_K_M.gguf", "ctx_size": 8192}
    service._roles = {
        "embedding": {"role": "embedding", "status": "up", "node_id": "desk", "host": "10.32.237.25", "port": 18081, "model_path": "bge.gguf"},
        "rerank": {"role": "rerank", "status": "up", "node_id": "desk", "host": "10.32.237.25", "port": 18082, "model_path": "rerank.gguf"},
    }
    service._lan_ips = []
    service._watch_local_address()
    assert service.phase == "running"
    assert service._roles["embedding"]["host"] == "127.0.0.1"
    assert service._roles["rerank"]["host"] == "127.0.0.1"
    assert "DESKTOP-AKTF4DT недоступен" not in (service.error or "")
    saved = json.loads((tmp_path / "roles.json").read_text(encoding="utf-8"))
    assert saved["embedding"]["host"] == "127.0.0.1"
    assert "пропал" in (tmp_path / "audit.jsonl").read_text(encoding="utf-8")


def test_changed_lan_address_keeps_local_services_on_loopback(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service._roles = {
        "embedding": {"role": "embedding", "status": "up", "node_id": "desk", "host": "10.32.237.25", "port": 18081, "model_path": "bge.gguf"}
    }
    service._lan_ips = ["10.32.237.40"]
    service._watch_local_address()
    assert service.phase == "running"
    assert service.public_host == "10.32.237.40"
    assert service._roles["embedding"]["host"] == "127.0.0.1"
    assert "сменился" in (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "DESKTOP-AKTF4DT недоступен" not in (service.error or "")
