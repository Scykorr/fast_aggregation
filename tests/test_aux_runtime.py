import struct
from pathlib import Path

from fast_aggregation.cluster.aux_runtime import (
    apply_placement,
    aux_context,
    aux_server_args,
    choose_aux_placement,
    context_of_file,
)
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.roles import SUGGESTED_ROLES, reserve_mb
from fast_aggregation.coordinator.service import CoordinatorService
from tests.helpers import gpu, machine


def _gguf_with_context(path: Path, ctx: int) -> None:
    key = b"bert.context_length"
    blob = b"GGUF"
    blob += struct.pack("<I", 3)
    blob += struct.pack("<Q", 0)
    blob += struct.pack("<Q", 1)
    blob += struct.pack("<Q", len(key)) + key
    blob += struct.pack("<I", 4)
    blob += struct.pack("<I", ctx)
    path.write_bytes(blob)


def test_context_comes_from_gguf_and_args_use_it(tmp_path: Path):
    model = tmp_path / "bge-m3-Q8_0.gguf"
    _gguf_with_context(model, 8192)
    assert context_of_file(str(model)) == 8192
    assert aux_context({}) == 2048
    assert aux_context({"context_length": 100000}) == 8192
    argv = aux_server_args(["--embedding", "--pooling", "mean", "-ngl", "0"], 8192, 99)
    assert argv[argv.index("-c") + 1] == "8192"
    assert argv[argv.index("-b") + 1] == "512"
    assert argv[argv.index("-ub") + 1] == "512"
    assert argv[argv.index("-ngl") + 1] == "99"
    assert argv.count("-ngl") == 1


def test_gpu_when_vram_fits_cpu_when_it_does_not():
    fits = choose_aux_placement(
        ctx=8192, weight_mb=600, kv_mb=100, scratch=50, nvidia_free_mb=3800, reserve_mb=512, other_roles_mb=0
    )
    assert fits.device == "gpu" and fits.ngl == 99
    assert "хватает" in fits.reason
    tight = choose_aux_placement(
        ctx=8192, weight_mb=3000, kv_mb=400, scratch=200, nvidia_free_mb=1200, reserve_mb=512, other_roles_mb=0
    )
    assert tight.device == "cpu" and tight.ngl == 0
    spec = {"argv": ["--embedding", "-ngl", "0"]}
    apply_placement(spec, fits)
    assert spec["n_ctx"] == 8192
    assert spec["n_batch"] == spec["n_ubatch"] == 512
    assert spec["device"] == "gpu" and spec["placement"] == "cuda"
    assert reserve_mb({"embedding": spec | {"node_id": "n", "status": "starting", "need_mb": fits.need_mb}})["n"] == fits.need_mb


def test_gpu_start_falls_back_to_cpu_without_touching_llm(tmp_path: Path):
    model = tmp_path / "bge-m3-Q8_0.gguf"
    _gguf_with_context(model, 8192)
    model.write_bytes(model.read_bytes() + b"\0" * 600_000)
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "laptop",
        name="laptop",
        host="192.168.1.16",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(free=3800, total=4096)], ram=16000),
        preferred_backend="cuda",
    )
    calls: list[list[str]] = []

    def starter(_host, _port, payload):
        calls.append(list(payload["extra_args"]))
        if calls[-1][calls[-1].index("-ngl") + 1] != "0":
            raise __import__("fast_aggregation.errors", fromlist=["FastAggError"]).FastAggError("CUDA out of memory")

    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service.client.model_exists = lambda *_args: {"present": True}
    service.aux_starter = starter
    service.phase = "running"
    service._launch = {"model_path": str(tmp_path / "qwen.gguf")}
    assigned = service.assign_role("embedding", "laptop", str(model))
    assert assigned["device"] == "gpu"
    assert assigned["n_ctx"] == 8192
    service.reconcile_aux()
    view = service.integration_view()["embedding"]
    assert view["state"] == "available"
    assert view["device"] == "cpu"
    assert view["n_ctx"] == 8192
    assert view["n_batch"] == 512
    assert view["n_ubatch"] == 512
    assert "GPU не поднялся" in (view["error"] or "")
    assert service.phase == "running"
    assert any(row["event"] == "роль на GPU" and row["result"] == "failed" for row in service.recovery_view())
    saved = (tmp_path / "roles.json").read_text(encoding="utf-8")
    assert '"device": "cpu"' in saved or '"device":"cpu"' in saved.replace(" ", "")
    assert SUGGESTED_ROLES["embedding"]["port"] == 18081


def test_restart_rechecks_vram_and_keeps_cpu_when_gpu_no_longer_fits(tmp_path: Path):
    model = tmp_path / "bge-m3-Q8_0.gguf"
    _gguf_with_context(model, 8192)
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "laptop",
        name="laptop",
        host="127.0.0.1",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(free=700, total=4096)], ram=16000),
        preferred_backend="cuda",
    )
    seen: list[str] = []

    def starter(_host, _port, payload):
        args = payload["extra_args"]
        seen.append(args[args.index("-ngl") + 1])

    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service.client.model_exists = lambda *_args: {"present": True}
    service.aux_starter = starter
    spec = dict(SUGGESTED_ROLES["embedding"])
    spec.update(
        {
            "node_id": "laptop",
            "host": "127.0.0.1",
            "status": "assigned",
            "state": "assigned",
            "model_path": str(model),
            "device": "gpu",
            "placement": "cuda",
            "n_ctx": 8192,
            "argv": ["--embedding", "-ngl", "99", "-c", "8192", "-b", "8192", "-ub", "8192"],
        }
    )
    service._roles = {"embedding": spec}
    service.reconcile_aux()
    assert seen == ["0"]
    assert service._roles["embedding"]["device"] == "cpu"
    assert service._roles["embedding"]["placement_reason"]
