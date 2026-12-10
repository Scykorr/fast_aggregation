"""1.1.8: форма запуска переживает перезагрузку, автозапуск ждёт узлы разреза."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from tests.helpers import gpu, machine

ROOT = Path(__file__).resolve().parents[1]


def test_profile_survives_restart_and_stop_keeps_moe(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.set_profile(
        {
            "model_path": r"C:\models\Qwen3-30B-A3B-Q8_0.gguf",
            "ctx_size": 8192,
            "cache_type": "q8_0",
            "placement": "split",
            "moe": True,
            "lora_path": "lora.gguf",
        }
    )
    service._persisted_llm = {
        "model_path": r"C:\models\Qwen3-30B-A3B-Q8_0.gguf",
        "ctx_size": 8192,
        "cache_type": "q8_0",
        "placement": "split",
        "moe": True,
        "nodes": ["DESKTOP-AKTF4DT", "DOD-VC"],
    }
    service._roles = {
        "embedding": {"role": "embedding", "node_id": "dod", "node_label": "DOD-VC", "model_path": "bge.gguf", "status": "up"}
    }
    service._save_persisted()
    service.stop_cluster()
    assert service.profile_view()["moe"] is True
    assert service.profile_view()["placement"] == "split"
    assert service._autostart is False

    again = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    again._load_persisted_roles()
    view = again.profile_view()
    assert view["ctx_size"] == 8192
    assert view["cache_type"] == "q8_0"
    assert view["placement"] == "split"
    assert view["moe"] is True
    assert again._roles["embedding"]["node_label"] == "DOD-VC"
    assert again._autostart is False


def test_autostart_waits_for_the_saved_split_and_does_not_use_defaults(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "coord",
        name="DESKTOP-AKTF4DT",
        host="10.32.237.25",
        http_port=18090,
        resources=machine(gpus=[gpu(free=14000, total=16384)], ram=8192),
    )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service._persisted_llm = {
        "model_path": "Qwen3-30B-A3B-Q8_0.gguf",
        "ctx_size": 8192,
        "cache_type": "q8_0",
        "placement": "split",
        "moe": True,
        "nodes": ["DESKTOP-AKTF4DT", "DOD-VC"],
    }
    service._autostart = True
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise AssertionError("старт не должен начаться без DOD-VC")

    service.start_cluster = fail
    service.phase = "idle"
    service.restore_once()
    assert calls == []
    assert "DOD-VC" in service._llm_restore_error
    assert service.phase == "idle"
    view = service.integration_view()
    assert view["llm"]["state"] == "assigned"
    assert "DOD-VC" in (view["llm"]["error"] or "")
    assert view["llm"]["state"] != "starting"

    registry.upsert_details(
        "dod",
        name="DOD-VC",
        host="10.32.237.73",
        http_port=47000,
        resources=machine(gpus=[gpu(free=15000, total=16384)], ram=27000),
    )
    seen = []

    def capture(**kwargs):
        seen.append(kwargs)
        service.phase = "running"
        return {"phase": "running"}

    service.start_cluster = capture
    service._llm_restore_error = None
    service.restore_once()
    assert seen[0]["placement"] == "split"
    assert seen[0]["moe"] is True
    assert seen[0]["ctx_size"] == 8192
    assert seen[0]["cache_type"] == "q8_0"


def test_form_and_docker_env_are_in_the_page():
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in page
    assert "https://" not in page
    assert "function applyProfile" in page
    assert "copy-env-docker" in page
    assert "host.docker.internal" in page
    assert "Копировать env для Docker" in page
    assert 'cache=${encodeURIComponent(cache)}' in page
    refresh = page[page.index("async function refresh"): page.index("async function refresh") + 2200]
    assert "applyProfile(state.profile)" in refresh
    assert 'if (banner) banner.textContent = ""' in page
