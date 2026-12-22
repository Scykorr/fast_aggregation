"""b71: холодное переключение RPC, jinja в /api/chat и честный контекст слота."""

from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from fast_aggregation.api.bridge import ServiceBridge
from fast_aggregation.api.compat import create_compat_app
from fast_aggregation.cluster.ladder import choose_parallel
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator import service as module
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.models import PlacementPlan, PlannedDevice
from fast_aggregation.runtime.processes import ManagedProcess, pid_alive


def _device(name, memory, node="n"):
    return PlannedDevice(node, node, "10.0.0.2", 50052, 47000, 0, "cuda", name, "gpu", memory, 0, memory)


class _Engine:
    def __init__(self, args):
        self.args = list(args)
        self.argv = list(args)
        self._running = True
        self.stopped = False
        self.killed = False

    def start(self):
        self._running = True

    def stop(self, timeout=8):
        del timeout
        self.stopped = True
        self._running = False

    def kill(self):
        self.killed = True
        self._running = False

    def running(self):
        return self._running

    def pid(self):
        return 424242

    def tail(self, limit=20):
        del limit
        return []

    def exit_code(self):
        return None


def test_rpc_switch_stops_the_old_server_before_the_new_one(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False, health_check=lambda: True)
    service.phase = "running"
    service.plan = PlacementPlan(devices=[_device("RTX 5060 Ti", 16000)])
    service._launch = {
        "model_path": str(tmp_path / "Qwen3-30B-A3B-Q8_0.gguf"),
        "parallel": 1,
        "ctx_size": 4096,
        "jinja": True,
        "cache_type": "q8_0",
    }
    engine = _Engine(["llama-server", "--rpc", "127.0.0.1:50160,10.32.237.73:50052", "--model", "Qwen3-30B-A3B-Q8_0.gguf"])
    service.engine = engine
    swapped = {"live": False}

    def no_live(*_args, **_kwargs):
        swapped["live"] = True
        raise AssertionError("RPC нельзя переключать второй копией")

    started: list[str] = []

    def fake_start(**kwargs):
        started.append(str(kwargs.get("model_path") or ""))
        service.phase = "running"
        service._launch = dict(service._launch or {})
        service._launch["model_path"] = kwargs.get("model_path")
        return service.state()

    service._swap_live = no_live
    service._project_fit = lambda *_args, **_kwargs: None
    service.start_cluster = fake_start
    target = tmp_path / "Qwen3-14B-Q5_K_M.gguf"
    target.write_bytes(b"gguf")
    (tmp_path / "Qwen3-30B-A3B-Q8_0.gguf").write_bytes(b"gguf")
    state = service.switch_model(str(target))
    assert swapped["live"] is False
    assert engine.stopped or engine.killed
    assert started == [str(target)]
    assert state["phase"] == "running"
    assert "остановкой" in (service._swap_note or "")


def test_failed_cold_switch_restores_the_previous_model(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    old = tmp_path / "old.gguf"
    new = tmp_path / "new.gguf"
    old.write_bytes(b"gguf")
    new.write_bytes(b"gguf")
    service.phase = "running"
    service.plan = PlacementPlan(devices=[_device("RTX 5060 Ti", 16000)])
    service._launch = {"model_path": str(old), "parallel": 1, "ctx_size": 8192, "cache_type": "q8_0", "jinja": True}
    service.engine = _Engine(["llama-server", "--rpc", "127.0.0.1:50160"])
    service._project_fit = lambda *_args, **_kwargs: None
    calls: list[str] = []

    def fake_start(**kwargs):
        path = str(kwargs.get("model_path") or "")
        calls.append(path)
        if path == str(new):
            service.phase = "error"
            raise FastAggError("новая не встала")
        service.phase = "running"
        service._launch = {
            "model_path": path,
            "ctx_size": kwargs.get("ctx_size"),
            "cache_type": kwargs.get("cache_type"),
            "jinja": kwargs.get("jinja"),
        }
        return service.state()

    service.start_cluster = fake_start
    try:
        service.switch_model(str(new))
        raise AssertionError("переключение должно было откатиться")
    except FastAggError as exc:
        assert "Снова запущена" in str(exc)
    assert calls == [str(new), str(old)]
    assert service.phase == "running"
    assert service._launch["model_path"] == str(old)
    assert service._launch["ctx_size"] == 8192
    assert service._launch["jinja"] is True


def test_stop_all_kills_a_real_child_process(tmp_path: Path):
    log = tmp_path / "child.log"
    process = ManagedProcess([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, log_path=log)
    process.start()
    pid = process.pid()
    assert pid and pid_alive(pid)
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service.engine = process
    service._launch = {"model_path": "model.gguf", "ctx_size": 4096}
    service.stop_cluster(reason="Остановить всё", actor="пользователь")
    deadline = time.time() + 5
    while pid_alive(pid) and time.time() < deadline:
        time.sleep(0.05)
    assert service.phase == "idle"
    assert service.engine is None
    assert not pid_alive(pid)


def test_api_chat_uses_jinja_chat_completions(tmp_path: Path, monkeypatch):
    seen: dict = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "Привет"}}]}

    def fake_post(url, json=None, timeout=None):
        del timeout
        seen["url"] = url
        seen["json"] = json
        return _Resp()

    monkeypatch.setattr("fast_aggregation.api.bridge.httpx.post", fake_post)
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service.engine_port = 18080
    service._launch = {"model_path": "Qwen3.5-2B-Q4_K_M.gguf", "ctx_size": 4096, "parallel": 1, "jinja": True}
    bridge = ServiceBridge(service)
    app = create_compat_app(bridge)
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"model": "qwen", "messages": [{"role": "user", "content": "Привет"}], "stream": False},
        )
    assert response.status_code == 200
    assert response.json()["message"]["content"] == "Привет"
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["json"]["messages"][0]["role"] == "user"
    assert "Привет" in seen["json"]["messages"][0]["content"]
    assert "user:" not in str(seen["json"].get("prompt") or "")


def test_effective_ctx_is_the_slot_context(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service._launch = {"model_path": "Qwen3-14B-Q5_K_M.gguf", "ctx_size": 16384, "parallel": 4}
    service._engine_props = lambda: {}
    assert service.slot_context() == 4096
    service._engine_props = lambda: {"default_generation_settings": {"n_ctx": 4096}, "total_slots": 4, "kv_unified": False}
    assert service.slot_context() == 4096
    bridge = ServiceBridge(service)
    assert bridge.cluster_ctx() == 4096
    health = bridge.health()
    assert health["effective_ctx"] == 4096
    assert health["roles"]["llm"]["effective_ctx"] == 4096
    view = service.integration_view()
    assert view["effective_ctx"] == 4096


def test_tune_parallel_keeps_requested_slot_context():
    picked = choose_parallel(16000, 16384, 0, 16384)
    assert picked["parallel"] == 1
    assert picked["ctx"] == 16384
    wide = choose_parallel(30000, 4096, 0, 4096)
    assert wide["parallel"] == 1
    assert wide["ctx"] // wide["parallel"] >= 4096


def test_stop_does_not_kill_a_foreign_llama_server(tmp_path: Path, monkeypatch):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    foreign = tmp_path / "foreign" / "llama-server"
    killed: list[int] = []
    monkeypatch.setattr(
        "fast_aggregation.runtime.supervisor.snapshot_processes",
        lambda: [{"pid": 77, "exe": str(foreign), "argv": ["llama-server", "--port", "18080"], "ports": [18080]}],
    )
    monkeypatch.setattr(service, "_pid_is_our_llama", lambda pid: False)
    monkeypatch.setattr("fast_aggregation.coordinator.service.kill_process_tree", lambda pid: killed.append(pid))
    service.engine_port = 18080
    service._reap_engine_leftovers(keep_aux=False)
    assert killed == []


def test_tune_branch_passes_the_requested_floor():
    source = inspect.getsource(module.CoordinatorService._start_cluster_once)
    assert "choose_parallel(" in source
    assert "floor" in source
    assert "self._client_min_ctx()" in source
