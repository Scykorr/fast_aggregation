"""Три узла как в поле: HTTP, ошибка SSL на HTTPS, план на три RTX 5060 Ti."""

import socket
import ssl
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from fast_aggregation.cluster.fit import ModelNeed, assert_fits
from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.client import HttpNodeClient
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.models import Announce
from fast_aggregation.node.app import create_node_app
from fast_aggregation.node.service import NodeService, NodeSettings
from fast_aggregation.runtime.commands import llama_server_argv
from tests.helpers import gpu, machine

NEED = ModelNeed(weight_mb=17769, kv_mb=384, total_mb=18153, note="qwen3-coder-30b")


def _announce_resources(free: int, cpu: str) -> dict:
    """Снимок из UDP, как его шлёт b23: видеокарта есть, списка бэкендов нет."""

    return {
        "os_name": "Windows",
        "arch": "x64",
        "cpu_model": cpu,
        "cpu_physical": 20,
        "cpu_logical": 28,
        "ram_total_mb": 32768,
        "ram_available_mb": 20000,
        "gpus": [
            {
                "name": "NVIDIA GeForce RTX 5060 Ti",
                "vendor": "nvidia",
                "vram_total_mb": 16311,
                "vram_free_mb": free,
                "driver": "616.92",
                "source": "nvidia-smi",
            }
        ],
    }


def _health(node_id: str, name: str, host: str, free: int, cpu: str, pid: int) -> dict:
    body = {
        "status": "ok",
        "node_id": node_id,
        "name": name,
        "hostname": name,
        "version": "0.6.0+23",
        "advertise_host": host,
        "http_port": 47000,
        "rpc_port": 50052,
        "preferred_backend": "auto",
        "paired": True,
        "resources": _announce_resources(free, cpu),
        "rpc": {
            "running": True,
            "backend": "cuda",
            "port": 50052,
            "pid": pid,
            "cuda_build": "13.5",
            "error": None,
            "log_tail": ["Accepted client connection"],
        },
    }
    body["resources"]["backends"] = [
        {"name": "cpu", "available": True, "detail": "cpu"},
        {"name": "cuda", "available": True, "detail": "nvidia-smi ответил"},
    ]
    return body


NODES = [
    ("desktop", "DESKTOP-AKTF4DT", "10.32.237.25", 13398, "Intel", 1000),
    ("tc1", "DOD-TC1", "10.32.237.50", 15374, "Intel", 12036),
    ("vc", "DOD-VC", "10.32.237.73", 15433, "Intel Core i7-14700F", 13364),
]


def _registry() -> NodeRegistry:
    registry = NodeRegistry(ttl=60)
    for node_id, name, host, free, cpu, pid in NODES:
        registry.upsert_announce(
            Announce(
                node_id=node_id,
                name=name,
                advertise_host=host,
                http_port=47000,
                rpc_port=50052,
                os_name="Windows",
                arch="x64",
                preferred_backend="auto",
                version="0.6.0+23",
                resources=_announce_resources(free, cpu),
                rpc_running=True,
                rpc_error="",
                rpc_pid=pid,
                http_scheme="http",
            )
        )
        registry.mark_error(
            node_id,
            f"Нет связи с узлом https://{host}:47000/v1/node: [SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1010)",
        )
    return registry


def test_announce_without_backends_still_plans_nvidia_vram():
    registry = _registry()
    plan = plan_placement(registry.cluster_nodes(), allow_cpu=False, reserve_mb=512, need_mb=NEED.total_mb)
    assert [device.name for device in plan.devices] == ["NVIDIA GeForce RTX 5060 Ti"] * 3
    assert all(device.backend == "cuda" for device in plan.devices)
    assert not any("только CPU" in item for item in plan.warnings)
    assert_fits(plan, NEED)
    assert sum(device.memory_mb for device in plan.devices) > NEED.total_mb


def test_poll_clears_ssl_error_and_rpc_list_covers_both_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    payloads = {
        host: _health(node_id, name, host, free, cpu, pid)
        for node_id, name, host, free, cpu, pid in NODES
    }

    def fake(method, url, **kwargs):
        del method, kwargs
        calls.append(url)
        if url.startswith("https"):
            raise ssl.SSLError("[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1010)")
        host = url.split("//", 1)[1].split(":", 1)[0]
        return httpx.Response(200, json=payloads[host])

    monkeypatch.setattr(httpx, "request", fake)
    registry = _registry()
    client = HttpNodeClient(token="t", scheme="https", verify=True)
    for _node_id, _name, host, _free, _cpu, _pid in NODES:
        client._schemes[(host, 47000)] = "https"
    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        client=client,
        background=False,
        token="t",
    )
    service._link_addresses = ["10.32.237.25"]
    service._recover_not_before = time.monotonic() + 3600
    service._poll_once()

    for node in registry.public_nodes():
        assert node["last_error"] in {None, ""}
        assert node["resources"]["gpus"][0]["name"] == "NVIDIA GeForce RTX 5060 Ti"
        assert node["rpc"]["running"] is True
        assert client._schemes[(node["host"], 47000)] == "http"
    assert any("WRONG_VERSION_NUMBER" in url or url.startswith("https://") for url in calls)
    assert any(url.startswith("http://10.32.237.50:47000/") for url in calls)
    assert any(url.startswith("http://10.32.237.73:47000/") for url in calls)

    plan = service.preview_plan(allow_cpu=False, reserve_mb=512, need_mb=NEED.total_mb)
    assert_fits(plan, NEED)
    assert len(plan.devices) == 3
    assert plan.rpc_endpoints == [
        "10.32.237.25:50052",
        "10.32.237.50:50052",
        "10.32.237.73:50052",
    ]
    argv = llama_server_argv(
        Path("llama-server.exe"),
        plan,
        model_path="Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        hf_repo=None,
        port=18080,
        local_node_id="desktop",
        local_rpc_host="127.0.0.1",
    )
    rpc = argv[argv.index("--rpc") + 1]
    assert "127.0.0.1:50052" in rpc
    assert "10.32.237.50:50052" in rpc
    assert "10.32.237.73:50052" in rpc
    split = [int(part) for part in argv[argv.index("--tensor-split") + 1].split(",")]
    assert split == [device.memory_mb for device in plan.devices]
    assert split[2] > split[1] > split[0]


def test_real_http_node_answers_a_coordinator_that_tries_https_first(tmp_path: Path):
    host = "127.0.0.2"
    probe = socket.socket()
    try:
        probe.bind((host, 0))
    except OSError:
        host = "127.0.0.1"
        probe.bind((host, 0))
    port = probe.getsockname()[1]
    probe.close()

    resources = machine(
        gpus=[gpu(name="NVIDIA GeForce RTX 5060 Ti", free=15433, total=16311)],
        cpu_model="Intel Core i7-14700F",
    )
    node = NodeService(
        NodeSettings(
            node_id="vc",
            name="DOD-VC",
            http_port=port,
            rpc_port=50052,
            advertise_host=host,
            data_dir=tmp_path,
            bind_host=host,
        ),
        prober=lambda: resources,
    )
    app = create_node_app(node, token="cluster")
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                httpx.get(f"http://{host}:{port}/health", timeout=0.5, trust_env=False)
                break
            except httpx.HTTPError:
                time.sleep(0.05)
        else:
            pytest.fail("узел не открыл HTTP")
        client = HttpNodeClient(token="cluster", scheme="https", verify=True)
        client._schemes[(host, port)] = "https"
        body = client.fetch(host, port)
        assert body["resources"]["gpus"][0]["vram_free_mb"] == 15433
        assert client._schemes[(host, port)] == "http"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
