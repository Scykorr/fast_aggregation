"""1.1.2: -ot только на реальные буферы llama-server, без мигания сторожа."""

from pathlib import Path

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.v11 import detect_moe, moe_override, ot_argument_error, parse_buffer_types
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.runtime.commands import filter_argv_by_help, llama_server_argv, plan_rpc_endpoints
from tests.helpers import gpu, machine

ANTON = (
    'error while handling argument "-ot": unknown buffer type CUDA0. '
    "Available buffer types: CPU RPC0[10.32.237.73:50052] RPC1[127.0.0.1:50160]"
)


def test_anton_buffer_list_never_uses_cuda_or_bare_rpc():
    buffers = parse_buffer_types(ANTON)
    assert buffers == ["CPU", "RPC0[10.32.237.73:50052]", "RPC1[127.0.0.1:50160]"]
    assert ot_argument_error(ANTON)
    assert detect_moe("mixtral-8x7b.gguf", {}) is False
    assert detect_moe("qwen.gguf", {"expert_count": 64}) is True
    rules = moe_override(None, True, True, buffers)
    assert rules == [rules[0]]
    assert rules[0].endswith("=CPU")
    assert "CUDA" not in rules[0]
    assert "RPC0" not in rules[0].split("=", 1)[-1]
    assert moe_override(None, True, False, buffers) == []
    assert moe_override(None, False, True, buffers) == []


def test_launch_retries_without_ot_after_the_anton_error(tmp_path, monkeypatch):
    monkeypatch.setattr("fast_aggregation.cluster.v11.detect_moe", lambda name, metadata=None: True)
    registry = NodeRegistry(ttl=60)
    for node_id, name, host, port in (
        ("vc", "DOD-VC", "10.32.237.73", 50052),
        ("desk", "DESKTOP-AKTF4DT", "10.32.237.25", 50160),
    ):
        registry.upsert_details(
            node_id,
            name=name,
            host=host,
            http_port=47000,
            rpc_port=port,
            resources=machine(gpus=[gpu(name="5060 Ti", free=16000, total=16000)]),
            preferred_backend="cuda",
        )
    spawned = []
    health = {"n": 0}

    class Proc:
        def __init__(self, argv, cwd, log_path):
            self.args = list(argv)
            self.argv = list(argv)
            spawned.append(self)

        def start(self):
            self.running_flag = True

        def stop(self, timeout=8):
            self.running_flag = False

        def running(self):
            return True

        def tail(self, limit=40):
            return [ANTON]

        def exit_code(self):
            return 1

        def pid(self):
            return 7

    class Client:
        def start_rpc(self, host, port, payload):
            return {"running": True}

        def stop_rpc(self, host, port):
            return {"running": False}

    def fetcher(release, system, arch, backend):
        folder = tmp_path / "engine"
        folder.mkdir(exist_ok=True)
        binary = folder / ("llama-server.exe" if "win" in system.lower() else "llama-server")
        binary.write_text("srv", encoding="utf-8")
        return folder

    def healthy():
        health["n"] += 1
        return health["n"] > 1

    service = CoordinatorService(
        registry=registry,
        data_dir=tmp_path,
        release="b12359",
        node=None,
        client=Client(),
        background=False,
        process_factory=lambda argv, cwd, log: Proc(argv, cwd, log),
        health_check=healthy,
        runtime_fetcher=fetcher,
    )
    model = tmp_path / "moe.gguf"
    model.write_bytes(b"GGUF")
    state = service.start_cluster(
        model_path=str(model),
        hf_repo=None,
        ctx_size=512,
        parallel=1,
        allow_cpu=False,
        reserve_mb=0,
        placement="split",
        moe=True,
    )
    assert state["phase"] == "running"
    assert "-ot" in spawned[0].args
    target = spawned[0].args[spawned[0].args.index("-ot") + 1]
    assert target.endswith("=CPU")
    assert "CUDA" not in target
    assert "-ot" not in spawned[1].args
    assert "без выгрузки экспертов" in (state["deploy"].get("label") or "")
    endpoints = plan_rpc_endpoints(service.plan)
    assert endpoints
    assert all(":" in item and not item.startswith("RPC") for item in endpoints)
    service.phase = "running"
    service.engine = spawned[1]
    service.engine.running = lambda: False
    service.error = ANTON
    service._watch_attempts = 3
    service._watch_not_before = 0
    service._watchdog()
    banner = service.watchdog_view()["banner"]
    assert "Лимит повторов исчерпан" in banner
    assert ":" in banner
    assert service.watchdog_view()["stopped"] is True
    before = len(spawned)
    service._watchdog()
    assert len(spawned) == before


def test_help_filter_drops_flags_the_binary_does_not_have():
    help_text = "--model --port --ctx-size --parallel --gpu-layers --cache-reuse --slot-save-path --lora --mmproj --jinja --override-tensor"
    argv = llama_server_argv(
        "llama-server",
        __import__("fast_aggregation.models", fromlist=["PlacementPlan"]).PlacementPlan(devices=[]),
        model_path="m.gguf",
        hf_repo=None,
        port=1,
        cache_reuse=256,
        enable_jinja=True,
        override_tensors=[r"blk.0.ffn_gate_exps.weight=CPU"],
    )
    kept = filter_argv_by_help(argv, help_text)
    assert "--jinja" in kept
    assert "-ot" in kept
    stripped = filter_argv_by_help(argv, "--model --port")
    assert "--jinja" not in stripped
    assert "-ot" not in stripped
    assert "--cache-reuse" not in stripped
