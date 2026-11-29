import time
from pathlib import Path

import pytest

from fast_aggregation.cluster.health import shed_reasons
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.models import PlannedDevice, PlacementPlan
from fast_aggregation.recovery import (
    DEFER_RUNTIME,
    classify_link,
    internet_open,
    legacy_extract_dirs,
    link_failure_kind,
    parse_nvidia_apps,
    plan_repairs,
    remove_legacy_extract_dirs,
    should_reissue_cert,
    solo_mode,
    split_gpu_holders,
    vram_hint,
)
from fast_aggregation.update import pull_and_install
from tests.helpers import gpu, machine


def test_link_without_adapters_is_solo_and_does_not_reissue():
    assert classify_link([]) == "offline"
    assert classify_link(["127.0.0.1"]) == "loopback"
    assert classify_link(["192.168.1.16", "127.0.0.1"]) == "lan"
    assert solo_mode("offline") and solo_mode("loopback")
    assert should_reissue_cert("loopback", 0) is False
    assert should_reissue_cert("offline", 0) is False
    assert should_reissue_cert("lan", 0) is True
    assert should_reissue_cert("lan", 1) is False


def test_repairs_skip_network_when_offline_and_stop_after_three():
    offline = plan_repairs({"runtime_missing": True, "cert_failed": True, "solo": True, "cert_attempts": 0})
    kinds = [item["kind"] for item in offline]
    assert "fetch_runtime" not in kinds
    assert "refresh_trust" not in kinds
    assert "defer_fetch" in kinds
    assert DEFER_RUNTIME in offline[0]["hint"] or any(DEFER_RUNTIME in (item.get("hint") or "") for item in offline)
    stopped = plan_repairs({"engine_down": True, "engine_attempts": 3, "rpc_down": True, "rpc_attempts": 3})
    assert stopped == []


def test_unreachable_client_is_unavailable_not_broken():
    assert link_failure_kind("Нет связи с узлом https://192.168.1.20:47000: timed out") == "unavailable"
    assert link_failure_kind("ggml-rpc-server не открыл порт") == "error"
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "bee",
        name="bee",
        host="192.168.1.20",
        http_port=47000,
        resources=machine(),
        now=time.time() - 100,
    )
    registry.mark_unavailable("bee", "недоступен")
    view = registry.public_nodes()[0]
    assert view["availability"] == "unavailable"
    assert view["last_error"].startswith("недоступен")
    device = PlannedDevice("bee", "bee", "192.168.1.20", 50052, 47000, 0, "cuda", "gpu", "gpu", 8000, 1.0)
    reasons = shed_reasons(PlacementPlan([device]), registry.cluster_nodes())
    assert reasons and "недоступен" in reasons[0][1]
    assert "сломан" not in reasons[0][1]


def test_solo_poll_does_not_call_the_network(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details("bee", name="bee", host="192.168.1.20", http_port=47000, resources=machine(gpus=[gpu()]))

    class Client:
        def fetch(self, host, port):
            raise AssertionError((host, port))

    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, client=Client(), background=False)
    service._link_addresses = []
    service._poll_once()
    assert registry.public_nodes()[0]["availability"] == "unavailable"
    assert service.recovery_view() == [] or service.link_mode() == "offline"


def test_foreign_vram_names_the_other_process_and_legacy_zip_dir_is_removed(tmp_path: Path):
    rows = parse_nvidia_apps("pid, process_name, used_gpu_memory\n9, chrome.exe, 1400 MiB\n4, llama-server.exe, 3000 MiB\n")
    ours, foreign = split_gpu_holders(rows, {4})
    assert [item["pid"] for item in ours] == [4]
    assert "chrome.exe" in vram_hint(foreign)
    assert "q8_0" in vram_hint(foreign)
    folder = tmp_path / "runtimes" / "b12359" / "llama-b12359-bin-win-cuda-12.4-x64.zip"
    folder.mkdir(parents=True)
    (folder / "ggml-rpc-server.exe").write_text("old", encoding="utf-8")
    assert legacy_extract_dirs(tmp_path / "runtimes") == [folder]
    assert remove_legacy_extract_dirs(tmp_path / "runtimes") == [str(folder)]
    assert not folder.exists()


def test_update_is_refused_offline_or_dirty_and_internet_probe_is_injected():
    def fail(host, port, timeout):
        raise OSError("network down")

    assert internet_open(connect=fail, timeout=0.1) is False

    def runner(args):
        if "status" in args:
            return 0, " M src/app.py\n", ""
        if "rev-parse" in args and "--is-inside-work-tree" in args:
            return 0, "true\n", ""
        return 1, "", "no"
    with pytest.raises(FastAggError, match="отложено"):
        pull_and_install(Path("."), "python", runner, online=False)
    with pytest.raises(FastAggError, match="локальные изменения"):
        pull_and_install(Path("."), "python", runner, online=True)


def test_coordinator_update_does_not_pull_when_told_offline(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, background=False)
    with pytest.raises(FastAggError, match="отложено"):
        service.begin_update(online=False, run=lambda args: (_ for _ in ()).throw(AssertionError(args)))
