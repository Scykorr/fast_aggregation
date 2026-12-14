"""Выпуск 1.1 на смеси 16 ГиБ, 4 ГиБ, CPU и телефона."""

import json
import tarfile
from pathlib import Path

from fastapi.testclient import TestClient

from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.rollout import run_rollout
from fast_aggregation.cluster.v11 import (
    choose_cache_reuse,
    choose_parallel,
    cuda_for_node,
    detect_moe,
    in_night,
    install_linux_bundle,
    link_advice,
    moe_override,
    ocr_text,
    schema_to_gbnf,
    tick_idle,
    tune_split,
)
from fast_aggregation.coordinator.app import create_coordinator_app
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.models import ClusterNode, PlacementPlan, PlannedDevice
from fast_aggregation.runtime.commands import llama_server_argv
from tests.helpers import gpu, machine


def _device(name, memory, kind="gpu", node="n"):
    return PlannedDevice(node, node, "10.0.0.2", 50052, 47000, 0, "cuda", name, kind, memory, 0, memory)


def test_moe_and_split_follow_the_weaker_card():
    assert detect_moe("mixtral-8x7b.gguf", {}) is False
    assert detect_moe("qwen.gguf", {"expert_count": 8}) is True
    assert detect_moe("qwen.gguf", {}) is False
    plan = PlacementPlan(devices=[_device("RTX 5060 Ti", 16000, node="strong"), _device("RTX 3050", 3500, node="laptop")])
    rules = moe_override(plan, True, True, ["CPU", "RPC0[10.0.0.2:50052]"])
    assert rules and rules[0].endswith("=CPU")
    assert moe_override(plan, False, True, ["CPU", "RPC0[10.0.0.2:50052]"]) == []
    tuned = tune_split(
        [
            {"name": "RTX 5060 Ti", "node_name": "strong-pc", "memory_mb": 16000, "kind": "gpu"},
            {"name": "RTX 3050", "node_name": "laptop", "memory_mb": 3500, "kind": "gpu"},
            {"name": "CPU", "node_name": "cpu-box", "memory_mb": 8000, "kind": "cpu"},
        ]
    )
    assert tuned["weights"][0] > tuned["weights"][1]
    assert any("слабая карта" in note for note in tuned["notes"])
    argv = llama_server_argv("llama-server", plan, model_path="mixtral.gguf", hf_repo=None, port=1, override_tensors=rules)
    assert "-ot" in argv
    assert choose_parallel(3500, 8192)["parallel"] == 1
    assert choose_parallel(16000, 8192)["parallel"] == 2
    assert choose_parallel(16000, 8192)["ctx"] == 8192
    assert choose_cache_reuse(3500) == 64
    assert "12.8" == cuda_for_node("Linux", "x64", "550.00", "RTX 3050")["build"]
    assert "13.5" == cuda_for_node("Windows", "x64", "581.15", "RTX 5060 Ti")["build"]


def test_linux_unit_smoke_and_night(tmp_path):
    script = Path("packaging/linux/install-node.sh").read_text(encoding="utf-8")
    assert "systemctl" in script and "fastagg node" in script
    archive = tmp_path / "node.tar.gz"
    payload = tmp_path / "stage"
    payload.mkdir()
    (payload / "fastagg").write_text("bin", encoding="utf-8")
    with tarfile.open(archive, "w:gz") as packed:
        packed.add(payload / "fastagg", arcname="fastagg")
    called = []
    installed = install_linux_bundle(archive, tmp_path / "opt", tmp_path / "data", runner=called.append)
    assert (tmp_path / "opt" / "fastagg-node.service").is_file()
    assert called and called[0][0] == "systemctl"
    assert "systemd" in installed["detail"]
    rows = [{"role": "node", "name": "laptop", "host": "10.0.0.3", "version": "1.0.0"}]
    result = run_rollout(
        rows=rows,
        target="1.1.0",
        backup=lambda name: None,
        install_remote=lambda row: None,
        wait_remote=lambda row: True,
        rollback_remote=lambda row: None,
        install_local=lambda: None,
        smoke=lambda row: False,
    )
    assert result[0]["result"] == "rolled_back"
    assert "откатан" in result[0]["detail"]
    moment = time_struct(23, 30)
    assert in_night(moment, "23:00", "07:00") is True
    assert link_advice(40, split=True).startswith("Канал")
    assert "слишком медленный" in link_advice(40, split=True)


def time_struct(hour, minute):
    import time

    return time.struct_time((2026, 12, 7, hour, minute, 0, 0, 341, 0))


def test_collections_ocr_idle_swap_and_apis(tmp_path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False, health_check=lambda: True)
    strong = machine(gpus=[gpu(name="5060", free=16000, total=16000)])
    weak = machine(gpus=[gpu(name="3050", free=3500, total=4096)])
    phone = machine(os_name="Android", gpus=[], cuda=False, ram=2000)
    phone.device_class = "phone"
    service.registry.upsert_details("s", name="strong-pc", host="10.0.0.2", http_port=47000, rpc_port=50052, resources=strong, version="1.1.0")
    service.registry.upsert_details("w", name="laptop", host="10.0.0.3", http_port=47000, rpc_port=50052, resources=weak, version="1.1.0")
    service.registry.upsert_details("p", name="pixel", host="10.0.0.5", http_port=47000, rpc_port=50052, resources=phone, version="1.1.0")
    service._embedder = lambda texts: [[1.0, 0.0] for _ in texts]
    service._ocr = lambda image, lang: "скан " + lang
    saved = service.add_collection_file("заметки", "scan.png", b"png")
    assert saved["files"] == 1
    again = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    again._embedder = service._embedder
    context = again.document_context("скан", collection="заметки")
    assert context["chunks"]
    assert ocr_text(b"img", runner=lambda image, lang: "строка") == "строка"
    grammar = schema_to_gbnf({"type": "object", "properties": {"answer": {"type": "string"}}})
    assert "answer" in grammar
    service._launch = {"model_path": str(tmp_path / "m.gguf"), "parallel": 1, "ctx_size": 1024, "allow_cpu": False, "reserve_mb": 512}
    service.phase = "running"
    (tmp_path / "m.gguf").write_bytes(b"x")
    service._last_request = 0
    from fast_aggregation.cluster.v11 import save_power_settings

    save_power_settings(tmp_path, {"idle_minutes": 1, "night_from": "", "night_to": ""})
    assert "выгружена" in tick_idle(service, now=120)
    assert service._idle_hold
    nodes = [
        ClusterNode("s", "strong-pc", "10.0.0.2", 1, 2, True, strong),
        ClusterNode("w", "laptop", "10.0.0.3", 1, 2, True, weak),
    ]
    placement = plan_placement(nodes, reserve_mb=512)
    assert max(device.memory_mb for device in placement.devices) > min(device.memory_mb for device in placement.devices)
    service.phase = "running"
    app = create_coordinator_app(service)
    with TestClient(app) as client:
        tags = client.get("/api/tags")
        assert tags.status_code == 200
        service._ollama_chunks = lambda payload: [{"model": "local", "response": "ok", "done": True}]
        generated = client.post("/api/generate", json={"model": "local", "prompt": "hi"})
        assert b"ok" in generated.content
        filled = client.post("/api/infill", json={"prefix": "def ", "suffix": ":", "model": "coder"})
        assert filled.status_code == 503
        service._infill = lambda prefix, suffix, model: {"content": prefix + "add" + suffix, "model": model}
        assert client.post("/v1/infill", json={"prefix": "def ", "suffix": ":"}).json()["content"].startswith("def ")
        shown = client.post("/api/grammar", json={"schema": {"type": "object", "properties": {"answer": {"type": "string"}}}})
        assert "answer" in shown.json()["grammar"]
        audit = client.get("/api/admin/audit")
        assert audit.status_code == 200
    weak_only = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path / "poor", node=None, background=False)
    weak_only.registry.upsert_details("p", name="pixel", host="10.0.0.5", http_port=1, rpc_port=2, resources=phone, version="1.1.0")
    poor = create_coordinator_app(weak_only)
    with TestClient(poor) as client:
        refused = client.post("/api/infill", json={"prefix": "a", "suffix": "b"})
        assert refused.status_code == 400
        assert "Кластер" in refused.json()["detail"] or "памят" in refused.json()["detail"] or "модел" in refused.json()["detail"]


def test_phone_session_token_and_swap(tmp_path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False, health_check=lambda: True)

    class Proc:
        def __init__(self, argv, cwd, log_path):
            self.argv = argv
            self.args = argv
        def start(self):
            self.running_flag = True
        def stop(self, timeout=8):
            self.running_flag = False
        def running(self):
            return True
        def pid(self):
            return 1
        def tail(self, limit=20):
            return []
        def exit_code(self):
            return None

    service._process_factory = lambda argv, cwd, log: Proc(argv, cwd, log)
    service._ensure_engine_binary = lambda: Path("llama-server")
    service.phase = "running"
    service.plan = PlacementPlan(devices=[_device("RTX 5060 Ti", 16000)])
    service._launch = {"model_path": "old.gguf", "parallel": 1, "ctx_size": 1024}
    service.engine = Proc(["old"], None, tmp_path / "old.log")
    model = tmp_path / "new.gguf"
    model.write_bytes(b"gguf")
    switched = service.switch_model(str(model))
    assert switched["phase"] == "running"
    assert service.engine_port != 18080 or service._traffic_port
    app = create_coordinator_app(service)
    with TestClient(app, client=("10.32.237.25", 50000)) as client:
        login = client.post("/api/login", json={"name": "admin", "password": "admin"})
        token = login.json()["token"]
        client.cookies.clear()
        state = client.get("/api/state", headers={"Authorization": "Bearer " + token})
        assert state.status_code == 200
        locale = client.post("/api/locale", headers={"Authorization": "Bearer " + token}, json={"lang": "en", "name": "admin"})
        assert locale.json()["lang"] == "en"
        rows = client.get("/api/admin/audit?kind=login", headers={"Authorization": "Bearer " + token})
        assert any(row["kind"] == "login" for row in rows.json()["rows"])
