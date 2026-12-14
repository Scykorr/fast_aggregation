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
