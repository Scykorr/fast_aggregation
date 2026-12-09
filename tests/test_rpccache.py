"""Папка кэша RPC: выбор диска, переменная окружения, перенос и проверка места."""

from pathlib import Path

from fastapi.testclient import TestClient

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.rpccache import (
    clear_rpc_cache,
    move_rpc_cache,
    resolve_cache,
    split_cache_error,
)
from fast_aggregation.coordinator.app import create_coordinator_app
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.node.service import NodeService, NodeSettings
from tests.helpers import gpu, machine


def _drives():
    return [
        {"letter": "C", "free_mb": 4 * 1024, "fixed": True},
        {"letter": "D", "free_mb": 400 * 1024, "fixed": True},
    ]


def test_low_system_drive_moves_cache_to_the_roomiest_fixed_drive():
    chosen = resolve_cache(None, "", _drives(), "Windows")
    assert chosen["path"] == r"D:\fastagg\rpc-cache"
    assert chosen["source"] == "auto"


def test_env_wins_over_auto_and_saved_user_wins_over_env():
    env = resolve_cache(None, r"E:\keep\rpc-cache", _drives(), "Windows")
    assert env["path"] == r"E:\keep\rpc-cache"
    assert env["source"] == "env"
    user = resolve_cache(
        {"path": r"F:\fastagg\rpc-cache", "enabled": False, "source": "user"},
        r"E:\keep\rpc-cache",
        _drives(),
        "Windows",
    )
    assert user["path"] == r"F:\fastagg\rpc-cache"
    assert user["enabled"] is False


def test_move_and_clear_report_sizes(tmp_path: Path):
    source = tmp_path / "Local" / "llama.cpp" / "rpc"
    source.mkdir(parents=True)
    (source / "tensor.bin").write_bytes(b"x" * 1000)
    folder = tmp_path / "fastagg" / "rpc-cache"
    moved = move_rpc_cache(source, str(folder))
    assert (folder / "rpc" / "tensor.bin").read_bytes() == b"x" * 1000
    assert moved["target_bytes"] == 1000
    assert not source.exists() or not any(source.iterdir())
    cleared = clear_rpc_cache(str(folder))
    assert cleared["cleared_bytes"] == 1000
    assert cleared["path"].endswith("rpc")
    assert not (folder / "rpc" / "tensor.bin").exists()


def test_split_without_room_names_the_node_and_the_switch():
    text = split_cache_error(
        [
            {"name": "DOD-TC1", "path": r"C:\fastagg\rpc-cache", "enabled": True, "free_mb": 500},
            {"name": "DOD-VC", "path": r"D:\fastagg\rpc-cache", "enabled": True, "free_mb": 20000},
        ],
        30000,
    )
    assert "DOD-TC1" in text
    assert "выключите кэш" in text
    assert "DOD-VC" not in text
    assert split_cache_error(
        [
            {"name": "DOD-TC1", "enabled": False, "free_mb": 1, "path": r"C:\x"},
            {"name": "DOD-VC", "enabled": True, "free_mb": 20000, "path": r"D:\x"},
        ],
        30000,
    ) == ""


def test_node_passes_llama_cache_persists_and_restarts(tmp_path: Path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "ggml-rpc-server.exe").write_text("rpc", encoding="utf-8")
    seen = []

    class Proc:
        def __init__(self, args, cwd, log_path):
            self.args = args
            self.env = None
            self._running = False
            seen.append(self)

        def start(self):
            self._running = True

        def running(self):
            return self._running

        def stop(self, timeout=8):
            del timeout
            self._running = False

        def tail(self, limit=80):
            del limit
            return ["rpc ready"]

        def exit_code(self):
            return None

        def pid(self):
            return 7

    service = NodeService(
        NodeSettings(
            node_id="local-1",
            name="DOD-TC1",
            http_port=47000,
            rpc_port=50052,
            advertise_host="10.32.237.50",
            data_dir=tmp_path,
            preferred_backend="cuda",
        ),
        prober=lambda: machine(os_name="Windows", gpus=[gpu()]),
        runtime_fetcher=lambda _release, _backend: binaries,
        process_factory=lambda argv, cwd, log_path: Proc(argv, cwd, log_path),
        port_ready=lambda _port: True,
    )
    service.start_rpc("b12359", "cuda")
    assert seen[-1].env["LLAMA_CACHE"]
    assert "--cache" in seen[-1].args
    folder = tmp_path / "moved-cache"
    saved = service.apply_rpc_cache(str(folder), True)
    assert saved["path"] == str(folder)
    assert saved["enabled"] is True
    assert seen[-1].env["LLAMA_CACHE"] == str(folder)
    assert "--cache" in seen[-1].args
    assert (tmp_path / "rpc-cache.json").is_file()
    again = NodeService(
        NodeSettings(
            node_id="local-1",
            name="DOD-TC1",
            http_port=47000,
            rpc_port=50052,
            advertise_host="10.32.237.50",
            data_dir=tmp_path,
            preferred_backend="cuda",
        ),
        prober=lambda: machine(os_name="Windows", gpus=[gpu()]),
        runtime_fetcher=lambda _release, _backend: binaries,
        process_factory=lambda argv, cwd, log_path: Proc(argv, cwd, log_path),
        port_ready=lambda _port: True,
    )
    assert again.rpc_cache_public()["path"] == str(folder)
    off = service.apply_rpc_cache(str(folder), False)
    assert off["enabled"] is False
    assert "--cache" not in seen[-1].args


def test_dashboard_saves_cache_by_node_name(tmp_path: Path):
    resources = machine(os_name="Windows", gpus=[gpu()])
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "ggml-rpc-server.exe").write_text("rpc", encoding="utf-8")

    class Proc:
        def __init__(self, args, cwd, log_path):
            self.args = args
            self.env = None
            self._running = False

        def start(self):
            self._running = True

        def running(self):
            return self._running

        def stop(self, timeout=8):
            del timeout
            self._running = False

        def tail(self, limit=80):
            del limit
            return []

        def exit_code(self):
            return None

        def pid(self):
            return 3

    node = NodeService(
        NodeSettings(
            node_id="local-1",
            name="DOD-TC1",
            http_port=47000,
            rpc_port=50052,
            advertise_host="10.32.237.50",
            data_dir=tmp_path / "node",
            preferred_backend="cuda",
        ),
        prober=lambda: resources,
        runtime_fetcher=lambda _release, _backend: binaries,
        process_factory=lambda argv, cwd, log_path: Proc(argv, cwd, log_path),
        port_ready=lambda _port: True,
    )
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=node, background=False)
    service.publish_local()
    app = create_coordinator_app(service)
    with TestClient(app) as client:
        saved = client.post("/api/nodes/rpc-cache", json={"name": "DOD-TC1", "path": r"D:\fastagg\rpc-cache", "enabled": True})
        assert saved.status_code == 200, saved.text
        assert saved.json()["path"] == r"D:\fastagg\rpc-cache"
        page = client.get("/").text
        assert "Папка кэша RPC" in page
        assert "Сохранить" in page
