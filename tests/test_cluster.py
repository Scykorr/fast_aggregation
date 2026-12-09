from pathlib import Path

import pytest

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError, RuntimeError_
from fast_aggregation.node.service import NodeService, NodeSettings
from tests.helpers import gpu, machine
from tests.test_api import _factory, _node


class _Proc:
    def __init__(self, args: list[str], cwd: Path | None, log_path: Path) -> None:
        self.args = list(args)
        self.cwd = cwd
        self.log_path = log_path
        self.started = False
        self._running = False

    def start(self) -> None:
        self.started = True
        self._running = True

    def running(self) -> bool:
        return self._running

    def stop(self, timeout: float = 8) -> None:
        del timeout
        self._running = False

    def tail(self, limit: int = 80) -> list[str]:
        del limit
        return ["health ok"]

    def exit_code(self) -> int | None:
        return None

    def pid(self) -> int | None:
        return 42


def _seed(registry: NodeRegistry) -> None:
    specs = [
        ("b", "bee", "192.168.1.20", 8192),
        ("a", "ant", "192.168.1.10", 24576),
    ]
    for node_id, name, host, memory in specs:
        registry.upsert_details(
            node_id,
            name=name,
            host=host,
            http_port=47000,
            rpc_port=50052,
            resources=machine(gpus=[gpu(name=name, free=memory, total=memory)]),
            preferred_backend="cuda",
        )


def test_start_launches_workers_then_engine_with_rpc_first(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    _seed(registry)
    calls: list[tuple] = []

    class Client:
        def fetch(self, host: str, port: int) -> dict:
            raise AssertionError((host, port))

        def start_rpc(self, host: str, port: int, payload: dict) -> dict:
            calls.append(("start", host, port, payload["backend"], payload["release"]))
            return {"running": True, "backend": payload["backend"]}

        def stop_rpc(self, host: str, port: int) -> dict:
            calls.append(("stop", host, port))
            return {"running": False}

    spawned: list[_Proc] = []

    def factory(argv: list[str], cwd: Path | None, log_path: Path) -> _Proc:
        process = _Proc(argv, cwd, log_path)
        spawned.append(process)
        return process

    def fetcher(release: str, system: str, arch: str, backend: str) -> Path:
        assert release == "b12359"
        assert backend == "cpu"
        folder = tmp_path / "engine"
        folder.mkdir(exist_ok=True)
        name = "llama-server.exe" if system.lower() == "windows" else "llama-server"
        (folder / name).write_text("srv", encoding="utf-8")
        return folder

    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        release="b12359",
        node=None,
        client=Client(),
        background=False,
        process_factory=factory,  # type: ignore[arg-type]
        health_check=lambda: True,
        runtime_fetcher=fetcher,
    )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    state = service.start_cluster(
        model_path=str(model),
        hf_repo=None,
        ctx_size=2048,
        parallel=1,
        allow_cpu=False,
        reserve_mb=0,
        placement="split",
    )
    assert state["phase"] == "running"
    assert [call[1] for call in calls] == ["192.168.1.10", "192.168.1.20"]
    assert {call[3] for call in calls} == {"cuda"}
    argv = spawned[0].args
    rpc_at = argv.index("--rpc")
    assert rpc_at < argv.index("--device")
    assert argv[rpc_at + 1] == "192.168.1.10:50052,192.168.1.20:50052"
    assert argv[argv.index("--tensor-split") + 1] == "24576,8192"
    service.stop_cluster()
    assert service.phase == "idle"
    assert ("stop", "192.168.1.20", 47000) in calls
    assert ("stop", "192.168.1.10", 47000) in calls


def test_missing_model_does_not_start_workers(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    _seed(registry)
    started: list[str] = []

    class Client:
        def fetch(self, host: str, port: int) -> dict:
            del host, port
            return {}

        def start_rpc(self, host: str, port: int, payload: dict) -> dict:
            del port, payload
            started.append(host)
            return {"running": True}

        def stop_rpc(self, host: str, port: int) -> dict:
            del host, port
            return {"running": False}

    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        node=None,
        client=Client(),
        background=False,
        health_check=lambda: True,
    )
    with pytest.raises(FastAggError):
        service.start_cluster(
            model_path=str(tmp_path / "missing.gguf"),
            hf_repo=None,
            ctx_size=None,
            parallel=1,
            allow_cpu=False,
            reserve_mb=512,
        )
    assert started == []
    assert service.phase == "error"


def test_participating_coordinator_uses_local_rpc_and_loopback(tmp_path: Path):
    resources = machine(os_name="Windows", gpus=[gpu(free=4096, total=4096)])
    node = _node(tmp_path, resources)
    remote_calls: list[str] = []

    class Client:
        def fetch(self, host: str, port: int) -> dict:
            del host, port
            return {}

        def start_rpc(self, host: str, port: int, payload: dict) -> dict:
            del port, payload
            remote_calls.append(host)
            return {"running": True}

        def stop_rpc(self, host: str, port: int) -> dict:
            del host, port
            return {"running": False}

    spawned: list[_Proc] = []

    def factory(argv: list[str], cwd: Path | None, log_path: Path) -> _Proc:
        process = _Proc(argv, cwd, log_path)
        spawned.append(process)
        return process

    def fetcher(release: str, system: str, arch: str, backend: str) -> Path:
        del release, arch
        assert backend == "cpu"
        folder = tmp_path / "engine"
        folder.mkdir(exist_ok=True)
        name = "llama-server.exe" if system.lower() == "windows" else "llama-server"
        (folder / name).write_text("srv", encoding="utf-8")
        return folder

    service = CoordinatorService(
        registry=NodeRegistry(ttl=60),
        data_dir=tmp_path,
        release="b12359",
        node=node,
        client=Client(),
        background=False,
        process_factory=factory,  # type: ignore[arg-type]
        health_check=lambda: True,
        runtime_fetcher=fetcher,
    )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    state = service.start_cluster(
        model_path=str(model),
        hf_repo=None,
        ctx_size=None,
        parallel=1,
        allow_cpu=False,
        reserve_mb=0,
    )
    assert state["phase"] == "running"
    assert remote_calls == []
    assert node.describe()["rpc"]["running"] is True
    argv = spawned[0].args
    assert argv[argv.index("--rpc") + 1] == "127.0.0.1:50052"
    service.stop_cluster()


def test_cuda_build_is_passed_to_downloader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, str | None] = {}

    def fake_ensure(tag, system, arch, backend, cache, role="rpc", cuda_build=None, downloader=None, **_extra):
        del tag, system, arch, backend, cache, role, downloader
        captured["cuda_build"] = cuda_build
        folder = tmp_path / "rt"
        folder.mkdir()
        (folder / "ggml-rpc-server.exe").write_text("rpc", encoding="utf-8")
        return folder

    monkeypatch.setattr("fast_aggregation.node.service.ensure_runtime", fake_ensure)
    resources = machine(os_name="Windows", gpus=[gpu()])
    service = NodeService(
        NodeSettings(
            node_id="n",
            name="n",
            http_port=1,
            rpc_port=50052,
            advertise_host="127.0.0.1",
            data_dir=tmp_path,
            cuda_build="13.5",
        ),
        prober=lambda: resources,
        process_factory=_factory,
        port_ready=lambda _port: True,
    )
    service.start_rpc("b12359", "cuda")
    assert captured["cuda_build"] == "13.5"
    service.stop_rpc()


def test_coordinator_startup_reaps_orphans_from_its_runtimes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seen: list[Path] = []

    def fake_reap(path: Path, **kwargs) -> list[int]:
        seen.append(path)
        return []

    monkeypatch.setattr("fast_aggregation.coordinator.service.reap_orphaned_servers", fake_reap)
    CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    assert seen == [tmp_path / "runtimes"]


def test_failed_deploy_stops_engine_local_rpc_remote_rpc_and_aux(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "remote",
        name="remote",
        host="192.168.1.20",
        http_port=47000,
        rpc_port=50052,
        resources=machine(gpus=[gpu(name="remote", free=8192, total=8192)]),
        preferred_backend="cuda",
    )
    node_dir = tmp_path / "node"
    node_dir.mkdir()
    node = _node(node_dir, machine(gpus=[gpu(free=4096, total=4096)]))
    calls: list[tuple] = []

    class Client:
        def fetch(self, host: str, port: int) -> dict:
            del host, port
            return {}

        def start_rpc(self, host: str, port: int, payload: dict) -> dict:
            del payload
            calls.append(("start", host, port))
            return {"running": True}

        def stop_rpc(self, host: str, port: int) -> dict:
            calls.append(("stop", host, port))
            return {"running": False}

        def start_aux(self, host: str, port: int, payload: dict) -> dict:
            calls.append(("aux-start", host, port, payload["role"]))
            return {"running": True}

        def stop_aux(self, host: str, port: int, payload: dict) -> dict:
            calls.append(("aux-stop", host, port, payload["role"]))
            return {"running": False}

    spawned: list[_Proc] = []

    def factory(argv: list[str], cwd: Path | None, log_path: Path) -> _Proc:
        process = _Proc(argv, cwd, log_path)
        process.killed = False

        def kill() -> None:
            process.killed = True
            process._running = False

        process.kill = kill  # type: ignore[method-assign]
        spawned.append(process)
        return process

    def fetcher(release: str, system: str, arch: str, backend: str) -> Path:
        del release, arch
        assert backend == "cpu"
        folder = tmp_path / "engine"
        folder.mkdir(exist_ok=True)
        name = "llama-server.exe" if system.lower() == "windows" else "llama-server"
        (folder / name).write_text("srv", encoding="utf-8")
        return folder

    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        release="b12359",
        node=node,
        client=Client(),
        background=False,
        process_factory=factory,  # type: ignore[arg-type]
        health_check=lambda: False,
        runtime_fetcher=fetcher,
    )
    service._launch_aux(
        "192.168.1.20",
        47000,
        {"role": "embedding", "model_path": "embed.gguf", "port": 18081, "argv": []},
    )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(FastAggError):
        service.start_cluster(
            model_path=str(model),
            hf_repo=None,
            ctx_size=2048,
            parallel=1,
            allow_cpu=False,
            reserve_mb=0,
            placement="split",
        )
    assert service.phase == "error"
    assert service.active_model() is None
    assert service.state()["active_model"] is None
    assert service.failed_model()["path"] == str(model)
    assert spawned and spawned[0].killed
    assert node.describe()["rpc"]["running"] is True
    assert ("stop", "192.168.1.20", 47000) in calls
    assert ("aux-stop", "192.168.1.20", 47000, "embedding") in calls


def test_remote_rpc_is_stopped_when_its_start_fails(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    _seed(registry)
    calls: list[tuple] = []

    class Client:
        def fetch(self, host: str, port: int) -> dict:
            del host, port
            return {}

        def start_rpc(self, host: str, port: int, payload: dict) -> dict:
            del payload
            calls.append(("start", host, port))
            raise FastAggError("RPC-порт не открылся")

        def stop_rpc(self, host: str, port: int) -> dict:
            calls.append(("stop", host, port))
            return {"running": False}

    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        node=None,
        client=Client(),
        background=False,
        health_check=lambda: True,
    )
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    with pytest.raises(FastAggError):
        service.start_cluster(
            model_path=str(model),
            hf_repo=None,
            ctx_size=2048,
            parallel=1,
            allow_cpu=False,
            reserve_mb=0,
            placement="split",
        )
    started = [call for call in calls if call[0] == "start"]
    assert started
    assert ("stop", started[0][1], started[0][2]) in calls
    assert service.phase == "error"
    assert service.active_model() is None


def test_missing_runtime_lists_cpu_cuda_cudart_and_the_folder(tmp_path: Path):
    node = NodeService(
        NodeSettings(
            node_id="local",
            name="laptop",
            http_port=47000,
            rpc_port=50052,
            advertise_host="127.0.0.1",
            data_dir=tmp_path,
            preferred_backend="cuda",
            cuda_build="12.4",
            release="b12359",
            include_server_runtime=True,
        ),
        prober=lambda: machine(gpus=[gpu(free=3300, total=4096)]),
        port_ready=lambda _port: True,
    )
    with pytest.raises(RuntimeError_) as caught:
        node._fetch_runtime("b12359", "cuda", "12.4")
    text = str(caught.value)
    folder = tmp_path / "runtimes" / "b12359"
    assert str(folder) in text
    assert "llama-b12359-bin-win-cpu-x64.zip" in text
    assert "llama-b12359-bin-win-cuda-12.4-x64.zip" in text
    assert "cudart-llama-bin-win-cuda-12.4-x64.zip" in text
    assert node.describe()["rpc"]["running"] is False
