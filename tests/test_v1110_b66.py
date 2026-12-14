"""b66: роли переживают перезапуск модели, лестница не выбирает q4_0, генерация не обрывается."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from fast_aggregation.cluster.ladder import walk_ladder
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.models import PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine


class _Engine:
    def running(self) -> bool:
        return True


def _service(tmp_path: Path) -> CoordinatorService:
    return CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)


def _remote_roles() -> dict:
    return {
        "embedding": {
            "role": "embedding",
            "status": "up",
            "state": "available",
            "host": "192.168.1.13",
            "port": 18083,
            "bound_port": 18083,
            "node_id": "heilerin",
            "model_path": "bge.gguf",
        },
        "rerank": {
            "role": "rerank",
            "status": "up",
            "state": "available",
            "host": "192.168.1.13",
            "port": 18082,
            "bound_port": 18083,
            "node_id": "heilerin",
            "model_path": "rerank.gguf",
        },
    }


def test_model_restart_keeps_remote_roles_up(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service._roles = _remote_roles()
    service._role_checks = {
        "embedding": {"state": "ok", "detail": "ок", "error": "", "fails": 0},
        "rerank": {"state": "ok", "detail": "ок", "error": "", "fails": 0},
    }
    service._stop_unlocked(keep_launch=True, keep_aux=True, reason="перезапуск модели")
    for key in ("embedding", "rerank"):
        spec = service._roles[key]
        assert spec["status"] == "up"
        assert spec["host"] == "192.168.1.13"
        assert spec["bound_port"] == 18083
        assert service._role_checks[key]["detail"] != "остановлена"


def test_role_check_recovers_after_restart(tmp_path: Path, monkeypatch):
    service = _service(tmp_path)
    service._roles = _remote_roles()
    service._roles["embedding"]["status"] = "stopped"
    service._roles["embedding"]["state"] = "stopped"
    service._role_checks = {"embedding": {"state": "absent", "detail": "остановлена", "error": "", "fails": 0}}
    monkeypatch.setattr(service, "_probe_aux", lambda *args, **kwargs: (True, "", 4.0))
    service._reprobe_kept_roles()
    assert service._roles["embedding"]["status"] == "up"
    assert service._role_checks["embedding"]["detail"] == "роль отвечает"
    view = service.integration_view()["embedding"]["check"]["detail"]
    assert view != "остановлена"


def test_assigned_check_is_not_left_stopped(tmp_path: Path):
    service = _service(tmp_path)
    service._roles = _remote_roles()
    service._roles["embedding"]["status"] = "assigned"
    service._roles["embedding"]["state"] = "assigned"
    service._role_checks = {"embedding": {"state": "absent", "detail": "остановлена", "error": ""}}
    detail = service.integration_view()["embedding"]["check"]["detail"]
    assert detail != "остановлена"


def test_ladder_never_picks_q4_0_by_itself():
    tight = walk_ladder(weight_mb=4800, kv_f16_mb=1800, base_ctx=8192, ctx=8192, cache="f16", free_mb=4000, min_ctx=4096, ram_mb=16000)
    assert tight["cache_type"] != "q4_0"
    assert tight["ctx_size"] >= 4096
    blocked = walk_ladder(weight_mb=4800, kv_f16_mb=1800, base_ctx=8192, ctx=8192, cache="f16", free_mb=400, min_ctx=4096, ram_mb=1000)
    assert blocked["fits"] is False
    assert blocked["cache_type"] != "q4_0"
    assert blocked["confirm"]["cache_type"] == "q4_0"
    chosen = walk_ladder(weight_mb=4800, kv_f16_mb=1800, base_ctx=8192, ctx=8192, cache="q4_0", free_mb=20000, min_ctx=4096, ram_mb=16000)
    assert chosen["cache_type"] == "q4_0"
    assert chosen["fits"] is True


def test_default_cache_is_f16_not_q4_0(tmp_path: Path):
    service = _service(tmp_path)
    seen: dict = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return {}

    service.start_cluster = fake
    service._launch = {"model_path": "Qwen3-8B-Q4_K_M.gguf", "ctx_size": 8192, "cache_type": "f16", "placement": "split"}
    service._pending_confirm = {"reason": "нужно подтверждение", "model_path": "Qwen3-8B-Q4_K_M.gguf"}
    service.confirm_fit()
    assert seen["cache_type"] == "f16"
    assert seen["ctx_size"] == 8192


def test_no_restart_while_a_request_is_active(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service.engine = _Engine()
    service._launch = {"model_path": "Qwen3-8B-Q4_K_M.gguf", "ctx_size": 8192, "cache_type": "f16", "parallel": 1, "reserve_mb": 512}
    service._chat_active = 1
    calls: list[str] = []
    service._spawn = lambda key, fn: calls.append(key) or False

    with pytest.raises(FastAggError, match="отложен"):
        service.start_cluster(
            model_path="Qwen3-8B-Q4_K_M.gguf",
            hf_repo=None,
            ctx_size=8192,
            parallel=1,
            allow_cpu=False,
            reserve_mb=512,
            cache_type="f16",
            restart=True,
        )
    assert service.phase == "running"
    assert service._launch["ctx_size"] == 8192
    assert service._launch["cache_type"] == "f16"

    service._restart_llm(dict(service._launch), reason="llama-server остановился")
    service.plan = PlacementPlan(
        devices=[
            PlannedDevice("heilerin", "heilerin", "192.168.1.13", 50052, 47080, 0, "cuda", "1060", "cuda", 6144, 0.6)
        ]
    )
    service._confirmed_shed = lambda: [("heilerin", "порт закрыт")]
    service._run_degrade_once()
    assert getattr(service, "_degrade_once", False) is False
    service._restart_checked_role("llm")
    with pytest.raises(FastAggError, match="отложен"):
        service.switch_model("Qwen3-8B-Q4_K_M.gguf")
    service._pending_confirm = {"reason": "шаг", "model_path": "Qwen3-8B-Q4_K_M.gguf", "cache_type": "q4_0"}
    with pytest.raises(FastAggError, match="отложен"):
        service.confirm_fit()
    assert service._pending_confirm["cache_type"] == "q4_0"
    assert service._can_retry_fit(RuntimeError("out of memory"), "f16", 8192, False) is False
    service._fit_budget = lambda *_args, **_kwargs: (400, 16000, 4800, 1800)
    fitted = service._fit_before_launch("Qwen3-8B-Q4_K_M.gguf", "f16", 8192, False, 512)
    assert fitted["deferred"] is True
    assert fitted["cache_type"] == "f16"
    assert fitted["ctx_size"] == 8192
    service._watch_attempts = 0
    service._user_stop = False
    service.engine = type("Dead", (), {"running": lambda self: False})()
    service._watchdog()
    assert "llm-restart" not in calls
    queue = service.generation_queue()
    service._chat_active = 0
    service._run_until = 0
    queue.active = 1
    assert service._work_busy() is True


def test_weak_profile_4gb_plus_6gb_wifi_keeps_user_ctx(tmp_path: Path):
    occupied = walk_ladder(weight_mb=4800, kv_f16_mb=1800, base_ctx=8192, ctx=8192, cache="f16", free_mb=40, min_ctx=4096, ram_mb=16000)
    assert occupied["cache_type"] != "q4_0"
    assert occupied["ctx_size"] >= 4096
    service = _service(tmp_path)
    service.phase = "running"
    service.engine = _Engine()
    service._running_gpu_mb = 8000
    service._fit_budget = lambda *_args, **_kwargs: (40, 16000, 4800, 1800)
    fitted = service._fit_before_launch("Qwen3-8B-Q4_K_M.gguf", "f16", 8192, False, 512, credit_mb=service._running_gpu_credit())
    assert fitted["deferred"] is False
    assert fitted["cache_type"] == "f16"
    assert fitted["ctx_size"] == 8192
    service.registry.upsert_details(
        "heilerin",
        name="heilerin",
        host="192.168.1.13",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(total=6144, free=5200), gpu(total=4096, free=40)]),
        rtt_ms=70,
        bandwidth_mbps=50,
        now=time.time(),
    )
    assert service._rpc_probe_timeout("heilerin") >= 8


def test_installer_opens_role_ports_and_bindpick_fallbacks():
    from fast_aggregation.bindpick import firewall_rules

    iss = Path("packaging/fastagg.iss").read_text(encoding="utf-8")
    uninstall = iss.split("[UninstallRun]", 1)[1].split("[Code]", 1)[0]
    for name, _proto, ports in firewall_rules():
        assert name in iss
        assert ports in iss
        assert f'name=""{name}""' in uninstall or f"name={name}" in iss
    assert "fastagg-roles" in iss and "18080-18099" in iss
    assert "50160-50240" in iss and "47150-47249" in iss
    page = Path("src/fast_aggregation/web/index.html").read_text(encoding="utf-8")
    assert "check.restarts ?" in page
    assert '. попыток перезапуска " + (check.restarts || 0)' not in page


def test_node_adds_firewall_rules_or_keeps_a_banner():
    from fast_aggregation.node.firewall import ensure_firewall_rules

    seen: list[list[str]] = []

    def ok(args):
        seen.append(args)
        return 0

    result = ensure_firewall_rules(ok)
    assert result["ok"] is True
    flat = " ".join(" ".join(item) for item in seen)
    assert "name=fastagg-roles" in flat and "localport=18080-18099" in flat
    assert "name=fastagg-rpc-fallback" in flat

    def denied(args):
        return 1 if "add" in args else 0

    blocked = ensure_firewall_rules(denied)
    assert blocked["ok"] is False
    assert "нет прав администратора" in blocked["banner"]


def test_role_restart_uses_the_node_agent_not_the_role_port(tmp_path: Path):
    service = _service(tmp_path)
    service.registry.upsert_details("heilerin", name="heilerin", host="192.168.1.13", http_port=18081, rpc_port=50052, now=time.time())
    service.client.model_exists = lambda *_args, **_kwargs: {"present": True}
    calls: list[tuple] = []

    def starter(host, port, payload):
        calls.append((host, port, payload.get("role"), payload.get("port")))
        return {"port": 18083, "running": True}

    service.aux_starter = starter
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "up",
            "host": "192.168.1.13",
            "port": 18081,
            "bound_port": 18081,
            "node_id": "heilerin",
            "node_label": "heilerin · 192.168.1.13",
            "model_path": "bge.gguf",
            "device": "cpu",
            "argv": ["-ngl", "0"],
        }
    }
    service._role_checks = {"embedding": {"state": "down", "detail": "таймаут", "error": "таймаут", "restarts": [], "fails": 1}}
    service.restart_role("embedding")
    assert calls == [("192.168.1.13", 47000, "embedding", 18081)]
    assert service._roles["embedding"]["status"] == "up"
    assert service._role_checks["embedding"]["state"] == "ok"
    text = service._explain_aux_failure(
        type("N", (), {"name": "heilerin", "host": "192.168.1.13", "http_port": 47000})(),
        "embedding",
        "timed out",
        called_port=47000,
    )
    assert "Агент узла heilerin (192.168.1.13:47000) недоступен" in text
    assert "18081" not in text


def test_restarting_a_role_leaves_one_process(tmp_path: Path):
    from fast_aggregation.node.service import NodeService, NodeSettings

    folder = tmp_path / "cpu-runtime"
    folder.mkdir()
    (folder / "llama-server").write_text("srv", encoding="utf-8")
    (folder / "llama-server.exe").write_text("srv", encoding="utf-8")
    made: list = []

    class _Proc:
        def __init__(self, args, cwd, log_path):
            self.args = args
            self.alive = True
            made.append(self)

        def start(self):
            self.alive = True

        def running(self):
            return self.alive

        def stop(self, timeout=8):
            self.alive = False

        def kill(self):
            self.alive = False

        def tail(self, limit=80):
            return []

        def exit_code(self):
            return None

        def pid(self):
            return 100 + len(made)

    node = NodeService(
        NodeSettings(
            node_id="heilerin",
            name="heilerin",
            http_port=47000,
            rpc_port=50052,
            advertise_host="192.168.1.13",
            data_dir=tmp_path / "node",
            preferred_backend="cpu",
            release="b12359",
        ),
        prober=lambda: machine(gpus=[gpu(total=6144, free=5000)]),
        runtime_fetcher=lambda *_args: folder,
        process_factory=lambda argv, cwd, log_path: _Proc(argv, cwd, log_path),
        port_ready=lambda port, host="127.0.0.1": True,
    )
    model = tmp_path / "bge.gguf"
    model.write_bytes(b"GGUF")
    node._process_snapshot = lambda: []
    node.start_aux("embedding", str(model), 18081, ["--embedding"])
    node.start_aux("embedding", str(model), 18081, ["--embedding"])
    assert len(made) == 2
    assert made[0].running() is False
    assert made[1].running() is True
    assert node._aux["embedding"]["process"] is made[1]


def test_supervisor_cleans_duplicates_and_keeps_the_serving_llama(tmp_path: Path):
    from fast_aggregation.bindpick import exclusive_bind_free
    from fast_aggregation.runtime.supervisor import reconcile_processes

    root = tmp_path / "runtimes"
    root.mkdir()
    ours = str(root / "llama-server.exe")
    rpc = str(root / "ggml-rpc-server.exe")
    foreign = str(tmp_path / "other" / "llama-server.exe")
    seen = [
        {"pid": 10, "exe": ours, "argv": ["llama-server", "--port", "18080"], "ports": [18080], "vram_mb": 3900},
        {"pid": 11, "exe": ours, "argv": ["llama-server", "--port", "18080"], "ports": [18080], "vram_mb": 3900},
        {"pid": 12, "exe": ours, "argv": ["llama-server", "--port", "18110"], "ports": [18110]},
        {"pid": 20, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50052]},
        {"pid": 21, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50052]},
        {"pid": 30, "exe": ours, "argv": ["llama-server", "--embedding"], "ports": [18081]},
        {"pid": 40, "exe": str(tmp_path / "fastagg.exe"), "argv": ["fastagg"], "ports": [47080]},
        {"pid": 41, "exe": str(tmp_path / "fastagg.exe"), "argv": ["fastagg"], "ports": []},
        {"pid": 99, "exe": foreign, "argv": ["llama-server"], "ports": [18080]},
    ]
    expected = [
        {"role": "llm", "pid": 10, "port": 18080},
        {"role": "rpc", "pid": 20, "port": 50052},
        {"role": "agent", "pid": 1, "port": 47080},
        {"role": "agent", "pid": 1, "port": 11435},
        {"role": "agent", "pid": 1, "port": 18090},
    ]
    result = reconcile_processes(expected, seen, roots=[root], serving_pids={10}, busy_pids={10})
    stopped = {item["pid"] for item in result["stops"]}
    assert stopped == {11, 12, 21, 30, 40}
    assert 10 not in stopped and 20 not in stopped and 99 not in stopped and 41 not in stopped
    roles = {item["pid"]: item["status"] for item in result["rows"]}
    assert roles[10] == "expected"
    assert roles[11] == "extra"

    service = _service(tmp_path)
    service.phase = "running"
    service.engine = type("E", (), {"pid": lambda self: 10, "running": lambda self: True})()
    service.engine_port = 18080
    service._chat_active = 1
    killed: list[int] = []
    service._process_kill = killed.append
    service._process_snapshot = lambda: seen
    service.supervise_once()
    assert 10 not in killed and 99 not in killed
    assert 11 in killed and 12 in killed
    assert any(row.get("local") or row.get("processes") for row in service.listed_nodes()) or service._process_rows
    assert any(item["pid"] == 10 and item["status"] == "expected" for item in service._process_rows)
    page = Path("src/fast_aggregation/web/index.html").read_text(encoding="utf-8")
    assert "node.processes" in page and "ожидаемый" in page and "лишний" in page

    sock = __import__("socket").socket()
    sock.bind(("127.0.0.1", 0))
    held = sock.getsockname()[1]
    try:
        assert exclusive_bind_free(held, "127.0.0.1") is False
    finally:
        sock.close()


def test_role_port_timeout_names_the_firewall(monkeypatch):
    import httpx

    from fast_aggregation.api.bridge import _call_role

    service = type("S", (), {})()
    service._roles = {
        "embedding": {
            "status": "up",
            "host": "192.168.1.13",
            "port": 18081,
            "bound_port": 18081,
            "node_label": "heilerin · 192.168.1.13",
        }
    }

    def timed_out(*_args, **_kwargs):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(httpx, "post", timed_out)
    with pytest.raises(Exception, match="порт 18081 закрыт брандмауэром на узле heilerin") as caught:
        _call_role(service, "embedding", {"input": ["ping"]}, "embeddings")
    assert "18081" in str(caught.value)
    assert "таймаут соединения" not in str(caught.value)

    def refused(*_args, **_kwargs):
        raise httpx.ConnectError("WinError 10061")

    monkeypatch.setattr(httpx, "post", refused)
    with pytest.raises(Exception, match="не слушает процесс"):
        _call_role(service, "embedding", {"input": ["ping"]}, "embeddings")
