"""Снимок ресурсов узла, русский nvidia-smi и автозапуск RPC."""

import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.client import HttpNodeClient
from fast_aggregation.errors import RuntimeError_
from fast_aggregation.models import Announce
from fast_aggregation.node.app import create_node_app
from fast_aggregation.node.service import NodeService, NodeSettings
from fast_aggregation.resources.command import SubprocessRunner, decode_output, resolve_tool
from fast_aggregation.resources.parsers import parse_nvidia_smi
from tests.helpers import gpu, machine


RUSSIAN_NVIDIA = "NVIDIA GeForce RTX 5060 Ti; 16 311 МиБ; 15 612 МиБ; 616,92; 45; 2\n"


def test_russian_nvidia_smi_uses_semicolon_and_mib():
    devices = parse_nvidia_smi(RUSSIAN_NVIDIA)
    assert len(devices) == 1
    assert devices[0].name == "NVIDIA GeForce RTX 5060 Ti"
    assert devices[0].vram_total_mb == 16311
    assert devices[0].vram_free_mb == 15612
    assert devices[0].driver == "616,92"
    assert devices[0].source == "nvidia-smi"


def test_cp866_console_text_decodes():
    raw = "Видеокарта МиБ".encode("cp866")
    assert decode_output(raw) == "Видеокарта МиБ"


def test_nvidia_smi_falls_back_to_system32():
    path = r"C:\Windows\System32\nvidia-smi.exe"
    assert resolve_tool("nvidia-smi", None, r"C:\Windows", {path}) == path
    assert resolve_tool("nvidia-smi", r"D:\tools\nvidia-smi.exe", r"C:\Windows", set()) == r"D:\tools\nvidia-smi.exe"
    powershell = r"C:\Windows\System32\powershell.exe"
    assert resolve_tool("powershell.exe", None, r"C:\Windows", {powershell}) == powershell


def test_runner_drops_stdin_and_decodes_oem(monkeypatch: pytest.MonkeyPatch):
    class Completed:
        returncode = 0
        stdout = "МиБ".encode("cp866")
        stderr = b""

    seen: dict = {}

    def fake_run(args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return Completed()

    monkeypatch.setattr("fast_aggregation.resources.command.subprocess.run", fake_run)
    monkeypatch.setattr("fast_aggregation.resources.command.shutil.which", lambda _name: None)
    result = SubprocessRunner().run(["nvidia-smi", "--query-gpu=name"], timeout=3)
    assert result.stdout == "МиБ"
    assert seen["kwargs"]["stdin"] is subprocess.DEVNULL
    assert "text" not in seen["kwargs"]


def test_announce_snapshot_reaches_the_registry():
    resources = machine(gpus=[gpu(name="RTX 5060 Ti", free=15612, total=16311)], cpu_model="Intel")
    announce = Announce(
        node_id="dod-tc1",
        name="DOD-TC1",
        advertise_host="10.32.237.50",
        http_port=47000,
        rpc_port=50052,
        os_name="Windows",
        arch="x64",
        resources=resources.to_dict(),
        resource_error="",
        rpc_running=True,
        rpc_error="",
        rpc_pid=14136,
    )
    registry = NodeRegistry(ttl=30)
    registry.upsert_announce(announce)
    node = registry.cluster_nodes()[0]
    assert node.resources is not None
    assert node.resources.gpus[0].vram_free_mb == 15612
    assert node.resources.cpu_model == "Intel"
    public = registry.public_nodes()[0]
    assert public["rpc"]["running"] is True
    assert public["rpc"]["pid"] == 14136
    assert public["rpc"]["port"] == 50052


def test_ssl_wrong_version_falls_back_to_http_and_is_remembered(monkeypatch: pytest.MonkeyPatch):
    import ssl

    calls: list[str] = []

    def fake(method, url, **kwargs):
        del method, kwargs
        calls.append(url)
        if url.startswith("https"):
            raise ssl.SSLError("[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1010)")
        return httpx.Response(200, json={"node_id": "dod-vc", "resources": {"gpus": []}, "ok": True})

    monkeypatch.setattr(httpx, "request", fake)
    client = HttpNodeClient(token="t", scheme="https", verify=True)
    client._schemes[("10.32.237.73", 47000)] = "https"
    body = client.fetch("10.32.237.73", 47000)
    assert body["node_id"] == "dod-vc"
    assert any(url.startswith("https://10.32.237.73:47000/") for url in calls)
    assert any(url.startswith("http://10.32.237.73:47000/") for url in calls)
    assert client._schemes[("10.32.237.73", 47000)] == "http"
    calls.clear()
    client.fetch("10.32.237.73", 47000)
    assert calls
    assert all(url.startswith("http://") for url in calls)


def _service(tmp_path: Path, resources, fetcher) -> NodeService:
    class Proc:
        def __init__(self, args, cwd, log_path):
            self.args = args
            self._running = False

        def start(self) -> None:
            self._running = True

        def running(self) -> bool:
            return self._running

        def stop(self, timeout: float = 8) -> None:
            del timeout
            self._running = False

        def tail(self, limit: int = 80) -> list[str]:
            del limit
            return ["rpc ready"]

        def exit_code(self) -> int | None:
            return None

        def pid(self) -> int | None:
            return 14136

    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name in ("ggml-rpc-server", "ggml-rpc-server.exe", "llama-server", "llama-server.exe"):
        (binaries / name).write_text("bin", encoding="utf-8")

    def default_fetch(_release: str, _backend: str) -> Path:
        return binaries

    return NodeService(
        NodeSettings(
            node_id="dod-tc1",
            name="DOD-TC1",
            http_port=47000,
            rpc_port=50052,
            advertise_host="10.32.237.50",
            data_dir=tmp_path,
            bind_host="10.32.237.50",
            release="b12359",
        ),
        prober=lambda: resources,
        runtime_fetcher=fetcher or default_fetch,
        process_factory=lambda argv, cwd, log_path: Proc(argv, cwd, log_path),  # type: ignore[arg-type, return-value]
        port_ready=lambda _port, host="": True,
    )


def test_health_is_plain_json_with_resources_and_rpc(tmp_path: Path):
    service = _service(tmp_path, machine(gpus=[gpu(name="RTX 5060 Ti", free=15612, total=16311)], cpu_model="Ryzen"), None)
    app = create_node_app(service)
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["name"] == "DOD-TC1"
        assert body["resources"]["gpus"][0]["vram_total_mb"] == 16311
        assert body["resources"]["cpu_model"] == "Ryzen"
        assert body["rpc"]["port"] == 50052
        assert "running" in body["rpc"]


def test_rpc_starts_from_the_local_runtime_while_offline(tmp_path: Path):
    service = _service(tmp_path, machine(gpus=[gpu()]), None)
    service.ensure_rpc_once(online=False)
    rpc = service.describe()["rpc"]
    assert rpc["running"] is True
    assert rpc["pid"] == 14136
    assert rpc["error"] in {None, ""}
    assert service._process is not None
    assert service._process.args[1:5] == ["--host", "10.32.237.50", "--port", "50052"]


def test_missing_runtime_offline_names_the_reason(tmp_path: Path):
    def fetch(_release: str, _backend: str) -> Path:
        raise RuntimeError_("Для этой машины нужны архивы llama.cpp")

    service = _service(tmp_path, machine(gpus=[gpu()]), fetch)
    service.ensure_rpc_once(online=False)
    assert service.rpc_error is not None
    assert "сеть недоступна" in service.rpc_error
    assert "b12359" in service.rpc_error
    assert service.describe()["rpc"]["running"] is False


def test_no_gpu_does_not_start_rpc(tmp_path: Path):
    service = _service(tmp_path, machine(gpus=[], cuda=False), None)
    service.ensure_rpc_once(online=True)
    assert service.rpc_error is not None
    assert "GPU не найден" in service.rpc_error
