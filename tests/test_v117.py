"""1.1.7: дашборд без входа, роли на свободную ОЗУ, запущенная модель в таблице."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.app import create_coordinator_app
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.cluster.fit import ModelNeed
from fast_aggregation.models import PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_is_open_until_auth_is_enabled(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False, token="cluster-token")
    assert service.auth_enabled is False
    app = create_coordinator_app(service)
    browser = TestClient(app, client=("10.32.237.25", 18090))
    assert browser.get("/api/state").status_code == 200
    session = browser.get("/api/session").json()
    assert session["role"] == "admin"
    assert session["auth_enabled"] is False
    service.set_auth_enabled(True)
    denied = browser.get("/api/state")
    assert denied.status_code == 401
    assert denied.json()["detail"] == "Нужен вход"
    service.set_auth_enabled(False)
    turned = browser.post("/api/auth", json={"enabled": True})
    assert turned.status_code == 200
    assert browser.get("/api/state").status_code == 200
    blocked = browser.get("/v1/updates/installer")
    assert blocked.status_code == 401
    assert blocked.json()["detail"] == "Нужен токен кластера"
    again = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    assert again.auth_enabled is True
    assert again._sessions
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="login-form" hidden' in page
    assert 'id="request-error"' in page
    assert "Требовать вход в дашборд" in page
    assert "credentials" in page
    assert "http://" not in page
    assert "https://" not in page


def test_cpu_role_goes_to_the_node_with_free_ram(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "coord",
        name="DESKTOP-AKTF4DT",
        host="10.32.237.25",
        http_port=18090,
        resources=machine(gpus=[gpu(free=400, total=16384)], ram=1600),
    )
    registry.upsert_details(
        "dod",
        name="DOD-VC",
        host="10.32.237.73",
        http_port=47000,
        resources=machine(gpus=[gpu(free=400, total=16384)], ram=27000),
    )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    model = tmp_path / "bge-m3-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    chosen = service._best_aux_node({"role": "embedding", "n_ctx": 512}, str(model))
    assert chosen is not None
    assert chosen.node_id == "dod"


def test_running_model_row_is_marked_and_vram_is_credited(tmp_path: Path, monkeypatch):
    devices = [
        PlannedDevice("coord", "DESKTOP-AKTF4DT", "10.32.237.25", 50160, 18090, 0, "cuda", "5060", "gpu", 800, 0.5, 13751),
        PlannedDevice("dod", "DOD-VC", "10.32.237.73", 50052, 47000, 0, "cuda", "5060", "gpu", 900, 0.5, 15625),
    ]
    monkeypatch.setattr(
        "fast_aggregation.coordinator.service.estimate_need",
        lambda *args, **kwargs: ModelNeed(30979, 768, 31747, "q8"),
    )
    monkeypatch.setattr("fast_aggregation.cluster.fit.read_gguf_metadata", lambda _path: {"expert_count": 128})
    monkeypatch.setattr("fast_aggregation.cluster.fit.read_expert_layers", lambda _path: {index: 765.0 for index in range(24)})
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.preview_plan = lambda **kwargs: PlacementPlan(devices=[
        PlannedDevice(item.node_id, item.node_name, item.host, item.rpc_port, item.http_port, item.device_index, item.backend, item.name, item.kind, item.memory_mb, item.share, item.weight)
        for item in devices
    ])
    service._coordinator_ram_mb = lambda: 19634
    model = tmp_path / "Qwen3-30B-A3B-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    service.phase = "running"
    service.plan = PlacementPlan(devices=list(devices))
    service._launch = {"model_path": str(model)}
    service._running_gpu_mb = 28000
    row = service.describe_model(str(model), ctx=8192, allow_cpu=False, reserve_mb=512, moe=True, place="auto")
    assert row["running"] is True
    assert row["fits"] is True
    assert "18360" not in (row["error"] or "")
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    assert 'item.running ? "запущена"' in page
    refresh = page[page.index("async function refresh"): page.index("async function refresh") + 1800]
    assert "/api/integration" in refresh


def test_integration_names_the_machines(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service.plan = PlacementPlan(devices=[
        PlannedDevice("uuid-1", "DESKTOP-AKTF4DT", "10.32.237.25", 50160, 18090, 0, "cuda", "5060", "gpu", 800, 0.5, 1),
        PlannedDevice("uuid-2", "DOD-VC", "10.32.237.73", 50052, 47000, 0, "cuda", "5060", "gpu", 900, 0.5, 1),
    ])
    service._launch = {"model_path": "Qwen3.gguf", "ctx_size": 8192}
    view = service.integration_view()
    assert view["llm"]["node_name"] == "DESKTOP-AKTF4DT, DOD-VC"
    assert "uuid" not in view["llm"]["node_name"]
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    assert "запускается…" in page
    assert "role.node_id" not in page
