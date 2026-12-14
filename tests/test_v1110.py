"""1.1.10: локальная роль без HTTP, проверка только развёрнутых ролей, переключение с учётом VRAM."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.fit import ModelNeed
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.models import PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine


class _LocalNode:
    def __init__(self) -> None:
        self.settings = type("S", (), {"node_id": "coord"})()
        self.calls: list[tuple] = []
        self._aux: dict = {}

    def describe(self):
        return {"node_id": "coord", "advertise_host": "127.0.0.1", "name": "coord"}

    def stop_rpc(self, force=False):
        self.calls.append(("stop-rpc", force))

    def start_aux(self, role, model_path, port, extra_args):
        self.calls.append(("start", role, model_path, port))
        self._aux[role] = {"process": type("P", (), {"running": lambda self: True})(), "port": port}

    def stop_aux(self, role, force=False):
        self.calls.append(("stop", role, force))
        self._aux.pop(role, None)


def test_local_aux_starts_in_process_when_coordinator_is_https(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    node = _LocalNode()
    service.node = node

    def refuse(*_args, **_kwargs):
        raise FastAggError("Server disconnected without sending a response")

    service.client.start_aux = refuse
    service.client.stop_aux = refuse
    model = tmp_path / "bge.gguf"
    model.write_bytes(b"GGUF")
    spec = {"role": "embedding", "node_id": "coord", "model_path": str(model), "port": 18081, "argv": ["-ngl", "0"]}
    service._launch_aux("10.32.237.25", 47080, spec)
    assert spec["host"] == "127.0.0.1"
    assert node.calls[0][0] == "start"
    service._stop_processes()
    assert ("stop", "embedding", False) in node.calls


def test_unconfigured_rerank_is_not_restarted(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "failed",
            "node_id": "coord",
            "model_path": "bge.gguf",
            "error": "Нет связи с узлом http://127.0.0.1:47080/v1/aux/start: обрыв",
            "detail": "Нет связи с узлом http://127.0.0.1:47080/v1/aux/start: обрыв",
        }
    }
    calls = []
    service._restart_checked_role = lambda key: calls.append(key)
    service.probe_roles_once(
        now=100.0,
        results={
            "embedding": (False, "Роль embedding не размещена или узел недоступен", None),
            "rerank": (False, "Роль rerank не размещена или узел недоступен", None),
            "llm": (True, "", 5.0),
        },
    )
    assert calls == []
    assert service._role_checks["rerank"]["state"] == "absent"
    assert service._role_checks["rerank"]["detail"] == "не развёрнута"
    view = service.integration_view()["embedding"]
    assert "47080" in (view["error"] or "")
    assert "не размещена" not in (view["error"] or "")


def test_switch_credits_the_running_model_vram(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "fast_aggregation.coordinator.service.estimate_need",
        lambda *args, **kwargs: ModelNeed(1749, 448, 2197, "q8"),
    )
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service._running_gpu_mb = 1200
    service.plan = PlacementPlan(
        devices=[PlannedDevice("coord", "WIN", "127.0.0.1", 50052, 47080, 0, "cuda", "3050", "gpu", 2158, 1, 2158)]
    )
    service.preview_plan = lambda **kwargs: service.plan
    service._coordinator_ram_mb = lambda: 8000
    service._project_fit("Qwen3-1.7B-Q8_0.gguf", ctx_size=8192, parallel=1, allow_cpu=False, reserve_mb=512, placement="auto", moe_on=False, cache="q8_0")


def test_header_uses_the_nvidia_gpu_not_the_empty_igpu(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "coord",
        name="WIN-USGU67M1UAM",
        host="127.0.0.1",
        http_port=47080,
        resources=machine(
            gpus=[
                gpu(name="Intel UHD Graphics", vendor="intel", total=0, free=0, source="wmi"),
                gpu(name="NVIDIA GeForce RTX 3050 Laptop GPU", total=4096, free=1721),
            ]
        ),
    )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    row = service.cluster_panel()[0]
    assert row["vram_total_mb"] == 4096
    assert row["vram_free_mb"] == 1721
    page = Path(__file__).resolve().parents[1] / "src" / "fast_aggregation" / "web" / "index.html"
    text = page.read_text(encoding="utf-8")
    assert 'id="header-gpu"' in text
    assert "не развёрнута" in text


def test_role_failure_does_not_replace_the_deployed_llm(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._persisted_llm = {
        "model_path": r"D:\models\Qwen3-30B-A3B-Q8_0.gguf",
        "ctx_size": 8192,
        "placement": "split",
    }
    service._launch = {"model_path": r"D:\models\Qwen3-14B-Q5_K_M.gguf", "ctx_size": 4096}
    service._save_persisted()
    saved = service._roles_path().read_text(encoding="utf-8")
    assert "Qwen3-30B-A3B-Q8_0" in saved
    assert "8192" in saved
    seen = {}

    def start_cluster(**kwargs):
        seen.update(kwargs)
        raise FastAggError("узел занят")

    service.start_cluster = start_cluster
    service.phase = "idle"
    service.prepare_rag()
    assert seen["model_path"].endswith("Qwen3-30B-A3B-Q8_0.gguf")
    assert seen["ctx_size"] == 8192


def test_aux_stays_on_the_chosen_node(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details("dod", name="DOD-VC", host="10.32.237.73", http_port=47080)
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service.client.model_exists = lambda *args, **kwargs: {"present": False}
    node = registry.get("dod")
    spec = {
        "role": "embedding",
        "node_id": "dod",
        "node_label": "DOD-VC · 10.32.237.73",
        "model_path": r"D:\models\bge-m3-Q8_0.gguf",
        "device": "cpu",
        "argv": ["-ngl", "0"],
        "port": 18081,
    }
    assert service._retarget_aux_model(spec, node) is None
    assert spec["node_id"] == "dod"
    assert "не переносится" in spec["error"]
    spec["pin"] = True
    service._failover_role(spec, {"dod": node})
    assert spec["node_id"] == "dod"
    assert "Перенести на координатор" in (spec.get("error") or "")


def test_slow_cpu_aux_is_not_counted_as_down(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "up",
            "node_id": "dod",
            "model_path": "bge.gguf",
            "argv": ["-ngl", "0"],
            "device": "cpu",
        }
    }
    calls = []
    service._restart_checked_role = lambda key: calls.append(key)
    service.probe_roles_once(
        now=10,
        results={
            "embedding": (False, "Узел DOD-VC:18081 не отвечает (таймаут)", None),
            "rerank": (True, "", 4.0),
            "llm": (True, "", 5.0),
        },
    )
    assert calls == []
    assert service._role_checks["embedding"]["detail"].startswith("Ответ роли медленный")
    assert int(service._role_checks["embedding"].get("fails") or 0) == 0
