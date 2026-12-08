import json
from pathlib import Path

from fastapi.testclient import TestClient

from fast_aggregation.api.bridge import ServiceBridge
from fast_aggregation.api.compat import create_compat_app
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.node.service import NodeService, NodeSettings
from fast_aggregation.security.certs import (
    certificate_names,
    ensure_cert,
    local_names,
    refresh_trust_bundle,
)
from tests.helpers import gpu, machine


def test_certificate_lists_every_address_and_reissues_when_ip_changes(tmp_path: Path):
    names = local_names("192.168.1.16", addresses=["192.168.1.16", "10.8.0.5"], hostname="laptop")
    cert, key, first = ensure_cert(tmp_path, names)
    covered = certificate_names(cert)
    assert {"192.168.1.16", "10.8.0.5", "127.0.0.1", "laptop", "localhost"} <= covered
    key_bytes = key.read_bytes()
    again, _key, same = ensure_cert(tmp_path, names)
    assert again == cert
    assert same == first
    assert key.read_bytes() == key_bytes

    moved = local_names("192.168.1.20", addresses=["192.168.1.20"], hostname="laptop")
    renewed, _key, second = ensure_cert(tmp_path, moved)
    assert second != first
    assert "192.168.1.20" in certificate_names(renewed)
    assert "127.0.0.1" in certificate_names(renewed)

    bundle = tmp_path / "trusted-bundle.pem"
    bundle.write_text("OLD CERT\n", encoding="utf-8")
    pinned = tmp_path / "trusted"
    pinned.mkdir()
    (pinned / "other.pem").write_text("PEER CERT", encoding="utf-8")
    refresh_trust_bundle(bundle, renewed, pinned)
    text = bundle.read_text(encoding="utf-8")
    assert renewed.read_text(encoding="utf-8").strip() in text
    assert "OLD CERT" not in text
    assert "PEER CERT" in text


def _local_node(tmp_path: Path) -> NodeService:
    return NodeService(
        NodeSettings(
            node_id="local-1",
            name="laptop",
            http_port=47080,
            rpc_port=50052,
            advertise_host="192.168.1.16",
            data_dir=tmp_path,
        ),
        prober=lambda: machine(gpus=[gpu(free=8000, total=8000)]),
    )


def _registry() -> NodeRegistry:
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "local-1",
        name="laptop",
        host="192.168.1.16",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(free=8000, total=8000)]),
        preferred_backend="cuda",
    )
    return registry


def test_own_node_aux_uses_loopback_and_cert_failure_is_failed(tmp_path: Path):
    calls: list[tuple] = []

    def starter(host, port, payload):
        calls.append((host, port, payload["role"]))
        if len(calls) == 1:
            return
        raise FastAggError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: IP address mismatch")

    service = CoordinatorService(
        registry=_registry(),
        data_dir=tmp_path,
        node=_local_node(tmp_path / "node"),
        background=False,
    )
    service.aux_starter = starter
    model = tmp_path / "bge-m3-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    service.assign_role("embedding", "local-1", str(model))
    service.reconcile_aux()
    assert calls == [("127.0.0.1", 47080, "embedding")]
    assert service.integration_view()["embedding"]["state"] == "available"

    service._roles["embedding"]["status"] = "assigned"
    service.reconcile_aux()
    view = service.integration_view()["embedding"]
    assert view["state"] == "failed"
    assert "CERTIFICATE_VERIFY_FAILED" in view["error"]
    assert view["model"] == "bge-m3-Q8_0.gguf"
    assert view["node"] == "local-1"
    calls.clear()
    service.reconcile_aux()
    assert calls == []


def test_aux_http_400_marks_failed_and_stops_retries(tmp_path: Path):
    calls: list[tuple] = []

    def starter(host, port, payload):
        calls.append((host, port, payload["role"], payload.get("model_path")))
        raise FastAggError(
            "Узел https://127.0.0.1:47080/v1/aux/start ответил 400: Неизвестный бэкенд «auto»"
        )

    service = CoordinatorService(
        registry=_registry(),
        data_dir=tmp_path,
        node=_local_node(tmp_path / "node"),
        background=False,
    )
    service.aux_starter = starter
    model = tmp_path / "bge-m3-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    service.assign_role("embedding", "local-1", str(model))
    service.reconcile_aux()
    view = service.integration_view()["embedding"]
    assert view["state"] == "failed"
    assert "400" in (view["error"] or "")
    assert "Неизвестный бэкенд" in (view["error"] or "")
    assert len(calls) == 1
    service.reconcile_aux()
    service.reconcile_aux()
    assert len(calls) == 1


def test_start_aux_fetches_cpu_when_preferred_backend_is_auto(tmp_path: Path):
    fetched: list[tuple] = []
    folder = tmp_path / "cpu-runtime"
    folder.mkdir()
    (folder / "llama-server.exe").write_text("srv", encoding="utf-8")
    (folder / "llama-server").write_text("srv", encoding="utf-8")

    class _Proc:
        def __init__(self, args, cwd, log_path):
            self.args = args
            self._running = True

        def start(self):
            self._running = True

        def running(self):
            return self._running

        def stop(self, timeout=8):
            self._running = False

        def kill(self):
            self._running = False

        def tail(self, limit=80):
            return []

        def exit_code(self):
            return None

        def pid(self):
            return 42

    node = NodeService(
        NodeSettings(
            node_id="local-1",
            name="laptop",
            http_port=47080,
            rpc_port=50052,
            advertise_host="192.168.1.16",
            data_dir=tmp_path / "node",
            preferred_backend="auto",
            release="b12359",
        ),
        prober=lambda: machine(gpus=[gpu(free=8000, total=8000)]),
        runtime_fetcher=lambda release, backend: fetched.append((release, backend)) or folder,
        process_factory=lambda argv, cwd, log_path: _Proc(argv, cwd, log_path),
        port_ready=lambda port, host="127.0.0.1": True,
    )
    model = tmp_path / "bge-m3-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    result = node.start_aux("embedding", str(model), 18081, ["--embedding", "--pooling", "mean"])
    assert result["running"] is True
    assert fetched == [("b12359", "cpu")]
    started = node._aux["embedding"]["process"]
    assert "-ngl" in started.args and "0" in started.args
    assert "--embedding" in started.args


def test_roles_survive_restart_and_wait_for_a_node(tmp_path: Path):
    model = tmp_path / "qwen3-4b-Q4_K_M.gguf"
    model.write_bytes(b"GGUF")
    folder = tmp_path / "engine"
    folder.mkdir()
    (folder / "llama-server").write_text("srv", encoding="utf-8")
    (folder / "llama-server.exe").write_text("srv", encoding="utf-8")

    class _Proc:
        def __init__(self, args, cwd, log_path):
            self.args = args
            self._running = False

        def start(self):
            self._running = True

        def running(self):
            return self._running

        def stop(self, timeout=8):
            self._running = False

        def kill(self):
            self._running = False

        def tail(self, limit=80):
            return ["ok"]

        def exit_code(self):
            return None

        def pid(self):
            return 1

    class Client:
        def fetch(self, host, port):
            return {}

        def start_rpc(self, host, port, payload):
            return {"running": True}

        def stop_rpc(self, host, port):
            return {"running": False}

        def start_aux(self, host, port, payload):
            return {"running": True, "role": payload.get("role")}

        def stop_aux(self, host, port, payload):
            return {"running": False}

    service = CoordinatorService(
        registry=_registry(),
        data_dir=tmp_path,
        node=None,
        client=Client(),
        background=False,
        process_factory=lambda argv, cwd, log_path: _Proc(argv, cwd, log_path),
        health_check=lambda: True,
        runtime_fetcher=lambda *_args: folder,
    )
    service.start_cluster(
        model_path=str(model),
        hf_repo=None,
        ctx_size=4096,
        parallel=1,
        allow_cpu=False,
        reserve_mb=0,
    )
    service.assign_role("rerank", "local-1", "bge-reranker-v2-m3-Q8_0.gguf")
    saved = json.loads((tmp_path / "roles.json").read_text(encoding="utf-8"))
    assert saved["llm"]["model_path"].endswith("qwen3-4b-Q4_K_M.gguf")
    assert saved["rerank"]["node_id"] == "local-1"

    waiting = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    waiting._load_persisted_roles()
    waiting.restore_once()
    llm = waiting.integration_view()["llm"]
    assert waiting.phase == "idle"
    assert llm["state"] == "assigned"
    assert llm["model"] == "qwen3-4b-Q4_K_M.gguf"
    assert "узл" in (llm["error"] or "")

    restored = CoordinatorService(
        registry=_registry(),
        data_dir=tmp_path,
        node=None,
        client=Client(),
        background=False,
        process_factory=lambda argv, cwd, log_path: _Proc(argv, cwd, log_path),
        health_check=lambda: True,
        runtime_fetcher=lambda *_args: folder,
    )
    restored._load_persisted_roles()
    assert restored.integration_view()["reranker"]["state"] == "assigned"
    restored.restore_once()
    assert restored.phase == "running"
    body = create_compat_app(ServiceBridge(restored))
    with TestClient(body) as client:
        health = client.get("/fastagg/health").json()
    for name in ("llm", "embedding", "reranker"):
        role = health["roles"][name]
        assert role["state"] in {"assigned", "starting", "available", "failed"}
        assert "error" in role and "model" in role and "node" in role
    assert health["roles"]["llm"]["state"] == "available"
    assert health["roles"]["llm"]["model"] == "qwen3-4b-Q4_K_M.gguf"
    assert health["roles"]["reranker"]["state"] == "available"
    assert health["roles"]["reranker"]["model"] == "bge-reranker-v2-m3-Q8_0.gguf"
    assert health["roles"]["reranker"]["node"] == "local-1"
