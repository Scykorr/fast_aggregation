from pathlib import Path

from fast_aggregation.cluster.fit import ModelNeed, assert_fits
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.replicas import note_replica_link, pick_replica, should_copy
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError, PlacementError
from fast_aggregation.models import PlannedDevice, PlacementPlan
from fast_aggregation.recovery import credit_gpu_free
from fast_aggregation.runtime.processes import reap_orphaned_servers
from tests.helpers import gpu, machine


def test_copy_skips_when_size_and_hash_match():
    assert should_copy(10, "abc", 10, "abc") is False
    assert should_copy(10, "abc", 10, "abd") is True
    assert should_copy(10, "abc", None, None) is True


def test_requests_go_to_the_least_loaded_replica_and_skip_unavailable():
    replicas = [
        {"node_id": "a", "name": "a", "state": "available", "inflight": 2},
        {"node_id": "b", "name": "b", "state": "available", "inflight": 0},
        {"node_id": "c", "name": "c", "state": "unavailable", "inflight": 0, "error": "недоступен"},
    ]
    assert pick_replica(replicas, {"a", "b", "c"})["node_id"] == "b"
    note_replica_link(replicas, "b", False)
    assert replicas[1]["state"] == "unavailable"
    assert pick_replica(replicas, {"a", "b", "c"})["node_id"] == "a"
    note_replica_link(replicas, "b", True)
    assert replicas[1]["state"] == "available"
    assert replicas[1]["error"] is None


def test_restart_counts_the_running_model_vram_as_free():
    resources = machine(gpus=[gpu(free=0, total=8000)])
    credit_gpu_free(resources, 4000)
    assert resources.gpus[0].vram_free_mb == 4000
    plan = PlacementPlan(
        [PlannedDevice("n", "n", "127.0.0.1", 1, 2, 0, "cuda", "gpu", "gpu", 0, 1.0)]
    )
    need = ModelNeed(4000, 0, 4000, "веса")
    with __import__("pytest").raises(PlacementError):
        assert_fits(plan, need)
    assert assert_fits(plan, need, credit_mb=4000) == "веса"


def test_replica_deploy_copies_once_and_reports_status(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    for node_id, host in (("a", "192.168.1.16"), ("b", "192.168.1.20")):
        registry.upsert_details(
            node_id,
            name=node_id,
            host=host,
            http_port=47000,
            rpc_port=50052,
            resources=machine(gpus=[gpu(free=8000, total=8000)]),
            preferred_backend="cuda",
        )
    uploads: list[str] = []
    starts: list[tuple] = []

    class Client:
        def model_status(self, host, port, payload):
            if host == "192.168.1.20":
                return {"present": True, "path": "D:/models/model.gguf", "size": payload["size"], "sha256": payload["sha256"]}
            return {"present": False, "path": "D:/models/model.gguf", "size": 0, "sha256": ""}

        def upload_model(self, host, port, path, sha256, on_progress=None):
            uploads.append(host)
            if on_progress:
                on_progress(path.stat().st_size, path.stat().st_size)
            return {"path": "D:/models/model.gguf", "size": path.stat().st_size, "sha256": sha256}

        def start_replica(self, host, port, payload):
            starts.append((host, payload["port"], payload["model_path"]))
            return {"running": True}

    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF-model-body")
    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        node=None,
        client=Client(),
        background=False,
        health_check=lambda: True,
    )
    state = service.start_cluster(
        model_path=str(model),
        hf_repo=None,
        ctx_size=2048,
        parallel=1,
        allow_cpu=False,
        reserve_mb=0,
        placement="replica",
    )
    assert state["phase"] == "running"
    assert uploads == ["192.168.1.16"]
    assert len(starts) == 2
    view = {item["node_id"]: item for item in state["replicas"]}
    assert view["a"]["state"] == "available"
    assert view["b"]["copied"] is True
    service._sync_replica_link("b", False)
    assert service.replicas_view()[1]["state"] == "unavailable" or any(
        item["state"] == "unavailable" and item["node_id"] == "b" for item in service.replicas_view()
    )
    first = service.acquire_replica()
    assert first["node_id"] == "a"
    service.fail_replica("a", "недоступен")
    assert service.acquire_replica() is None


def test_second_deploy_offers_restart_instead_of_zero_vram(tmp_path: Path, monkeypatch):
    from fast_aggregation.cluster.fit import ModelNeed

    monkeypatch.setattr(
        "fast_aggregation.coordinator.service.estimate_need",
        lambda *args, **kwargs: ModelNeed(4000, 0, 4000, "веса"),
    )
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "desk",
        name="desk",
        host="192.168.1.16",
        http_port=47000,
        rpc_port=50052,
        resources=machine(gpus=[gpu(free=0, total=8000)]),
        preferred_backend="cuda",
    )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False, health_check=lambda: True)
    service.phase = "running"
    service._launch = {"model_path": str(model), "placement": "auto"}
    try:
        service.start_cluster(
            model_path=str(model),
            hf_repo=None,
            ctx_size=2048,
            parallel=1,
            allow_cpu=False,
            reserve_mb=0,
            restart=False,
        )
        raise AssertionError("ожидалась ошибка уже запущена")
    except FastAggError as exc:
        assert "уже запущена" in str(exc)
        assert "0" not in str(exc) or "Перезапустить" in str(exc)


def test_orphan_inside_legacy_zip_folder_is_killed(tmp_path: Path):
    root = tmp_path / "runtimes"
    exe = root / "b12359" / "llama-old.zip" / "llama-server.exe"
    killed: list[int] = []
    stopped = reap_orphaned_servers(root, listing=lambda: [(9, str(exe)), (10, str(tmp_path / "other" / "llama-server.exe"))], kill=killed.append)
    assert stopped == [9]
    assert killed == [9]
