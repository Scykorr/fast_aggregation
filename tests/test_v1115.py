"""1.1.15: сэмплинг Balanced/override, PID-изоляция, порты, AMD GTT, idle/watchdog, RAG, stop-all, локальный TTL."""

from __future__ import annotations

import time
from pathlib import Path

from fast_aggregation.cluster.livemonitor import LiveMonitor, vram_by_role
from fast_aggregation.cluster.linux_service import build_exec_start, unit_text, write_user_service
from fast_aggregation.cluster.pidregistry import matches_owned, register_process, stop_owned
from fast_aggregation.cluster.pidregistry import current_uid
from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.cluster.rag_profile import estimate_profile_vram_mb, fits_quota, save_profile
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.sampling import (
    apply_sampling,
    delete_custom_preset,
    load_custom_presets,
    preset_values,
    save_custom_preset,
    sampling_payload,
)
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import PlacementError
from fast_aggregation.resources.parsers import read_linux_drm_gpus, _unified_memory_mb
from fast_aggregation.runtime.portcheck import PortSpec, busy_message, check_ports, pick_free_port
from fast_aggregation.runtime.llamabin import ensure_executable, resolve_binary
from tests.helpers import gpu, machine


def test_balanced_preset_and_override_and_advanced_keys(tmp_path: Path):
    values = preset_values("balanced")
    assert values["temperature"] == 0.5
    assert values["top_p"] == 0.9
    assert values["min_p"] == 0.05
    assert values["top_k"] == 40
    assert values["repeat_penalty"] == 1.04
    assert values["repeat_last_n"] == 64
    client_wins = apply_sampling({"temperature": 0.9, "seed": 7}, values, override=False)
    assert client_wins["temperature"] == 0.9
    assert client_wins["seed"] == 7
    assert client_wins["repeat_penalty"] == 1.04
    forced = apply_sampling({"temperature": 0.9}, values, override=True)
    assert forced["temperature"] == 0.5
    payload = sampling_payload({"presence_penalty": 0.1, "dry_multiplier": 0.2, "frequency_penalty": 0.15})
    assert payload == {"presence_penalty": 0.1, "dry_multiplier": 0.2, "frequency_penalty": 0.15}
    save_custom_preset(tmp_path, "мой", {"temperature": 0.2, "top_p": 0.7})
    assert "мой" in load_custom_presets(tmp_path)
    delete_custom_preset(tmp_path, "мой")
    assert "мой" not in load_custom_presets(tmp_path)


def test_pid_isolation_never_kills_foreign_process(tmp_path: Path):
    me = current_uid() if current_uid() is not None else 1000
    other = me + 1
    register_process(tmp_path, pid=111, role="llm", port=18080, cmdline="llama-server --port 18080", uid=me)
    register_process(tmp_path, pid=222, role="llm", port=8081, cmdline="llama-server --port 8081", uid=me)

    def inspect(pid: int):
        if pid == 111:
            return {"pid": 111, "uid": me, "name": "llama-server", "exe": "/ours/llama-server", "cmdline": "llama-server --port 18080", "ports": [18080]}
        if pid == 222:
            # другой uid — чужой
            return {"pid": 222, "uid": other, "name": "llama-server", "exe": "/other/llama-server", "cmdline": "llama-server --port 8081", "ports": [8081]}
        return None

    killed: list[int] = []

    def kill(pid: int) -> None:
        killed.append(pid)

    report = stop_owned(
        tmp_path,
        kill=kill,
        inspect=inspect,
        alive=lambda pid: pid not in killed and pid in {111, 222},
    )
    assert 111 in killed
    assert 222 not in killed
    assert report["stopped_count"] == 1
    assert report["skipped_count"] == 1
    assert not matches_owned(
        {"pid": 222, "uid": me, "port": 8081, "cmdline": "llama-server --port 8081"},
        {"pid": 222, "uid": other, "name": "llama-server", "cmdline": "llama-server --port 8081", "ports": [8081]},
    )


def test_port_busy_message_is_russian_and_mentions_flag():
    text = busy_message("llm", 18080)
    assert "18080" in text
    assert "--llm-port" in text
    assert "занят" in text
    free = pick_free_port(39999, host="127.0.0.1", span=5)
    assert 39999 <= free <= 40004
    result = check_ports([PortSpec(kind="api", port=free, host="127.0.0.1", auto=False)])
    assert result["ports"]["api"] == free


def test_amd_sysfs_uses_gtt_for_unified_memory(tmp_path: Path):
    device = tmp_path / "card0" / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x1002\n", encoding="utf-8")
    (device / "product_name").write_text("Radeon Graphics\n", encoding="utf-8")
    (device / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
    (device / "mem_info_vram_used").write_text("0", encoding="utf-8")
    (device / "mem_info_gtt_total").write_text(str(96 * 1024 ** 3), encoding="utf-8")
    (device / "mem_info_gtt_used").write_text(str(8 * 1024 ** 3), encoding="utf-8")
    gpus = read_linux_drm_gpus(tmp_path)
    assert gpus[0].vendor == "amd"
    assert gpus[0].source == "sysfs-gtt"
    assert gpus[0].vram_total_mb == 96 * 1024
    assert gpus[0].vram_free_mb == 88 * 1024
    big = _unified_memory_mb(
        vram_total=96 * 1024 ** 3,
        vram_used=1 * 1024 ** 3,
        gtt_total=0,
        gtt_used=0,
        vendor="amd",
    )
    assert big[2] == "sysfs"
    assert big[0] == 96 * 1024


def test_llama_bin_dir_resolves_and_checks_executable(tmp_path: Path):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho llama version\n", encoding="utf-8")
    binary.chmod(0o755)
    found = resolve_binary(tmp_path, role="server")
    assert found == binary.resolve()
    assert ensure_executable(found) == binary.resolve()


def test_linux_user_service_generates_unit_and_scripts(tmp_path: Path):
    unit_path = tmp_path / "user" / "fastagg-coordinator.service"
    result = write_user_service(
        tmp_path / "data",
        bind="127.0.0.1",
        ui_port=18090,
        api_port=11435,
        llm_port=18080,
        llama_bin_dir=str(tmp_path / "llama"),
        unit_path=unit_path,
    )
    text = unit_path.read_text(encoding="utf-8")
    assert "fast_aggregation" in text
    assert "--ui-port" in text
    assert "WantedBy=default.target" in text
    assert (tmp_path / "data" / "bin" / "start_fastagg.sh").is_file()
    argv = build_exec_start(data_dir=tmp_path / "data", bind="127.0.0.1", ui_port=18090)
    assert "coordinator" in argv
    assert "Description=fast_aggregation coordinator" in unit_text(argv, data_dir=tmp_path / "data")


def test_live_monitor_and_rag_profile_quota(tmp_path: Path):
    monitor = LiveMonitor()
    token = monitor.begin(route="/v1/chat/completions", role="llm", queued_at=time.time() - 0.5)
    monitor.end(token, tokens=40)
    snap = monitor.snapshot(vram={"used_mb": 100}, queue={"waiting": 1})
    assert snap["completed"] == 1
    assert snap["queue_wait_avg_sec"] >= 0
    profile = save_profile(
        tmp_path,
        "rag1",
        {
            "llm": {"model_path": "a.gguf", "vram_mb": 4000},
            "embedding": {"model_path": "e.gguf", "vram_mb": 500},
            "rerank": {"model_path": "r.gguf", "vram_mb": 700},
            "ctx_size": 4096,
        },
    )
    estimate = estimate_profile_vram_mb(profile, lambda role, path, ctx, cache: float(profile[role]["vram_mb"]))
    assert estimate["total_mb"] == 5200
    assert fits_quota(5200, 6000)
    assert not fits_quota(5200, 4000)


def test_local_node_stale_last_seen_is_refreshed_before_plan(tmp_path: Path):
    """Симуляция выхода из сна: last_seen протух, локальный узел снова в плане."""

    registry = NodeRegistry(ttl=5)
    resources = machine(gpus=[gpu(free=8000, total=8000)])
    registry.upsert_details(
        "local",
        name="ноутбук",
        host="127.0.0.1",
        http_port=18090,
        rpc_port=50052,
        resources=resources,
        preferred_backend="cpu",
        seen=True,
        now=time.time() - 3600,
    )
    stale = registry.cluster_nodes()
    assert stale[0].online is False
    try:
        plan_placement(stale, allow_cpu=True, reserve_mb=0)
        assert False, "ожидали PlacementError"
    except PlacementError as exc:
        assert "не в сети" in str(exc)

    class _Settings:
        node_id = "local"
        name = "ноутбук"
        advertise_host = "127.0.0.1"
        http_port = 18090
        rpc_port = 50052
        preferred_backend = "cpu"
        max_vram_mb = None

    class FakeNode:
        settings = _Settings()

        def __init__(self, res):
            self.resources = res

        def describe(self):
            return {
                "node_id": "local",
                "name": "ноутбук",
                "advertise_host": "127.0.0.1",
                "http_port": 18090,
                "rpc_port": 50052,
                "preferred_backend": "cpu",
                "resources": self.resources.to_dict(),
                "rpc": {"running": False},
            }

    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=FakeNode(resources), background=False)
    service.refresh_local_node()
    fresh = registry.cluster_nodes()
    assert fresh[0].online is True
    plan = service.preview_plan(allow_cpu=True, reserve_mb=0)
    assert plan.devices
    assert not any("не в сети" in item for item in plan.warnings)
    rows = service.listed_nodes()
    local = next(item for item in rows if item["node_id"] == "local")
    assert local["online"] is True


def test_stop_cluster_report_and_watchdog_vram_guard(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._launch = {"model_path": "m.gguf", "ctx_size": 4096, "cache_type": "f16"}
    service._running_gpu_mb = 90000
    service.effective_cluster_vram_mb = lambda: 1024  # type: ignore[method-assign]
    service._remote_vram_free = lambda: 512  # type: ignore[method-assign]
    assert service._watchdog_vram_ok() is False
    service._running_gpu_mb = 256
    service.effective_cluster_vram_mb = lambda: 8192  # type: ignore[method-assign]
    service._remote_vram_free = lambda: 8192  # type: ignore[method-assign]
    assert service._watchdog_vram_ok() is True
    report = service.stop_cluster(reason="тест", actor="тест")
    assert "stop_report" in report
    assert "Остановлено процессов" in report["stop_report"]["detail"]


def test_idle_ttl_from_profile_unloads_model(tmp_path: Path):
    from fast_aggregation.cluster.v11 import tick_idle

    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service._launch = {"model_path": "m.gguf"}
    service._profile = {"idle_ttl_minutes": 1}
    service._last_request = time.time() - 120
    reason = tick_idle(service, now=time.time())
    assert "Простой" in reason
    assert service._idle_hold is not None


def test_version_is_1_1_15():
    from fast_aggregation import __version__

    assert __version__ == "1.1.15"
