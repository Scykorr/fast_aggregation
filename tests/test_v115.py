"""1.1.5: перезапуск не гасит модель, профиль MoE, обновление узла и чат."""

from __future__ import annotations

from pathlib import Path

import pytest

from fast_aggregation.api.compat import _cap_predict
from fast_aggregation.cluster.launch_extras import median_mbps
from fast_aggregation.coordinator.client import HttpNodeClient
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.errors import FastAggError

ROOT = Path(__file__).resolve().parents[1]


def test_restart_preflight_keeps_the_running_model(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    model = tmp_path / "Qwen3-30B-A3B-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    service.phase = "running"
    service.engine = type("E", (), {"running": lambda self: True, "args": [], "tail": lambda self, n=80: [], "pid": lambda self: 3})()
    service._persisted_llm = {"model_path": str(model), "moe": True, "ctx_size": 8192}
    service._launch = dict(service._persisted_llm)
    service.active_model = lambda: {"path": str(model), "name": model.name, "running": True}

    def boom(*_args, **_kwargs):
        raise FastAggError("Нужно около 31747 МиБ (веса 30979 + KV 768), в плане свободно 28787 МиБ")

    service._project_fit = boom
    with pytest.raises(FastAggError, match="работающая модель на месте"):
        service.start_cluster(
            model_path=str(model),
            hf_repo=None,
            ctx_size=8192,
            parallel=1,
            allow_cpu=False,
            reserve_mb=512,
            restart=True,
            moe=None,
        )
    assert service.phase == "running"
    assert service.engine.running() is True
    assert service._moe_flag(None, str(model)) is True


def test_post_to_a_node_retries_the_other_scheme(tmp_path: Path):
    del tmp_path
    client = HttpNodeClient(scheme="https")
    seen = []

    def call(scheme, host, port, method, path, timeout, json=None):
        del host, port, method, path, timeout, json
        seen.append(scheme)
        if scheme == "http":
            raise FastAggError("Нет связи с узлом http://10.32.237.25:18090/v1/aux/start: Server disconnected")
        return {"ok": True}

    client._call = call
    assert client._request_path("POST", "10.32.237.25", 18090, "/v1/aux/start", 1, json={"role": "embedding"})["ok"] is True
    assert seen[0] == "https" or "https" in seen


def test_predict_is_capped_and_median_is_stable():
    assert _cap_predict(4096, 4096, "а" * 4000) < 4096
    assert median_mbps([829, 123, 437]) == 437


def test_ui_promises_for_115():
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    assert "function trimMessages" in page
    assert "enable_thinking" in page
    assert "ответ оборван: не хватило контекста" in page
    assert "id=\"think\"" in page
    assert "id=\"monitor\"" in page
    assert "id=\"goto-password\"" in page
    assert "node_name" in page
    assert "if (own && own.fit_text) return \"\";" in page
    assert "/api/profile" in page
    assert "Сначала одна машина, если не влезает — разрез по всем узлам" in page
