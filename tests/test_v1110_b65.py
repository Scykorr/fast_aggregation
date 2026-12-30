"""b65: ложный рестарт LLM, застрявшие роли и порт модели в интерфейсе."""

from __future__ import annotations

import time
from pathlib import Path

import httpx

from fast_aggregation.api.bridge import _call_role
from fast_aggregation.cluster.ladder import walk_ladder
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.models import PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine


class _Engine:
    def __init__(self, alive: bool = True) -> None:
        self.alive = alive

    def running(self) -> bool:
        return self.alive

    def pid(self) -> int:
        return 7

    def tail(self, limit: int = 80) -> list[str]:
        del limit
        return []

    args: list[str] = []


class _Node:
    def __init__(self, node_id: str = "coord") -> None:
        self.settings = type("S", (), {"node_id": node_id})()


def _service(tmp_path: Path) -> CoordinatorService:
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=_Node(), background=False)
    service.phase = "running"
    service.engine = _Engine()
    service.engine_port = 18080
    service.plan = PlacementPlan(
        devices=[
            PlannedDevice(
                node_id="heilerin",
                node_name="heilerin",
                host="192.168.1.13",
                rpc_port=50052,
                http_port=47080,
                device_index=0,
                backend="cuda",
                name="GTX 1060",
                kind="cuda",
                memory_mb=6144,
                share=0.6,
            )
        ]
    )
    return service


def test_slow_rpc_while_llama_is_healthy_does_not_restart(tmp_path: Path, monkeypatch):
    service = _service(tmp_path)
    service.registry.upsert_details("heilerin", name="heilerin", host="192.168.1.13", http_port=47080, rpc_port=50052, rtt_ms=68, bandwidth_mbps=50, now=time.time())
    calls: list[str] = []
    service._restart_checked_role = lambda key: calls.append(key)

    class Response:
        status_code = 200

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: Response())
    monkeypatch.setattr("fast_aggregation.coordinator.service._tcp_open", lambda *args, **kwargs: False)
    ok, error, _latency = service._probe_llm()
    assert ok is True
    assert error == ""
    assert "не перезапускаю" in service._llm_rpc_note
    service.probe_roles_once()
    assert calls == []


def test_llama_server_down_restarts_after_the_window(tmp_path: Path, monkeypatch):
    service = _service(tmp_path)
    service.engine = _Engine(False)
    calls: list[str] = []
    service._restart_checked_role = lambda key: calls.append(key)
    clock = {"t": 1_000.0}
    monkeypatch.setattr("fast_aggregation.coordinator.service.time.time", lambda: clock["t"])
    service.probe_roles_once()
    assert calls == []
    clock["t"] = 1_040.0
    service.probe_roles_once()
    service.probe_roles_once()
    assert calls == ["llm"]


def test_inflight_request_blocks_llm_restart(tmp_path: Path, monkeypatch):
    service = _service(tmp_path)
    clock = {"t": 2_000.0}
    monkeypatch.setattr("fast_aggregation.coordinator.service.time.time", lambda: clock["t"])
    service.begin_run(600)
    calls: list[str] = []
    service._restart_checked_role = lambda key: calls.append(key)

    def down(*_args, **_kwargs):
        raise httpx.ConnectError("нет ответа")

    monkeypatch.setattr(httpx, "get", down)
    monkeypatch.setattr("fast_aggregation.coordinator.service._tcp_open", lambda *args, **kwargs: True)
    service.probe_roles_once()
    clock["t"] = 2_050.0
    service.probe_roles_once()
    service.probe_roles_once()
    assert calls == []
    assert service.engine.running() is True


def test_assigned_role_with_open_port_becomes_up(tmp_path: Path):
    service = _service(tmp_path)
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "assigned",
            "host": "192.168.1.13",
            "port": 18083,
            "node_id": "heilerin",
            "model_path": "bge.gguf",
            "launch_at": time.time() - 10,
        }
    }
    service.probe_roles_once(results={"embedding": (True, "", 12.0)})
    assert service._roles["embedding"]["status"] == "up"
    assert service._roles["embedding"]["state"] == "available"


def test_assigned_role_closed_past_grace_restarts(tmp_path: Path):
    service = _service(tmp_path)
    service.begin_run(3600)
    calls: list[str] = []
    service._restart_checked_role = lambda key: calls.append(key)
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "assigned",
            "host": "192.168.1.13",
            "port": 18083,
            "node_id": "heilerin",
            "model_path": "bge.gguf",
            "launch_at": time.time() - 180,
        }
    }
    for _ in range(3):
        service.probe_roles_once(results={"embedding": (False, "соединение оборвалось", None)})
    assert calls == ["embedding"]


def test_remote_role_probe_uses_the_reported_port(tmp_path: Path, monkeypatch):
    service = _service(tmp_path)
    remote = type("N", (), {"node_id": "heilerin", "name": "heilerin"})()
    assert service._claim_role_port(18081, remote) == 18081
    service._roles = {
        "rerank": {
            "role": "rerank",
            "status": "assigned",
            "host": "192.168.1.13",
            "port": 18082,
            "bound_port": 18083,
            "node_id": "heilerin",
            "model_path": "rerank.gguf",
        }
    }
    urls: list[str] = []

    class Response:
        status_code = 200

        def json(self):
            return {"results": [{"index": 0}]}

    def post(url, **_kwargs):
        urls.append(url)
        return Response()

    monkeypatch.setattr(httpx, "post", post)
    _call_role(service, "rerank", {"query": "q", "documents": ["a"]}, "rerank", allow_starting=True)
    assert urls and urls[0].endswith(":18083/v1/rerank")
    service._remember_aux_port(service._roles["rerank"], {"port": 18083, "running": True})
    assert service._roles["rerank"]["port"] == 18083


def test_ports_view_engine_is_visible_in_state(tmp_path: Path):
    service = _service(tmp_path)
    service.engine = None
    snapshot = service.state()
    assert snapshot["ports"]["engine"] == 18080
    assert snapshot["engine_port"] == 18080
    page = Path("src/fast_aggregation/web/index.html").read_text(encoding="utf-8")
    assert "state.engine_port" in page
    assert "if (own && own.fits) return \"\";" in page


def test_weak_profile_4gb_cpu_and_wifi_latency(tmp_path: Path):
    card = walk_ladder(weight_mb=4800, kv_f16_mb=1600, base_ctx=8192, ctx=8192, cache="f16", free_mb=3800, min_ctx=4096, ram_mb=16000)
    assert card["fits"] is True
    assert card["ctx_size"] >= 4096
    cpu = walk_ladder(weight_mb=4800, kv_f16_mb=1600, base_ctx=8192, ctx=8192, cache="q4_0", free_mb=0, min_ctx=4096, ram_mb=16000, cpu_layers=True)
    assert cpu["ctx_size"] >= 4096
    service = _service(tmp_path)
    service.registry.upsert_details(
        "heilerin",
        name="heilerin",
        host="192.168.1.13",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(total=4096, free=3500)]),
        rtt_ms=70,
        bandwidth_mbps=50,
        now=time.time(),
    )
    assert service._rpc_probe_timeout("heilerin") >= 8
