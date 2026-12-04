from pathlib import Path

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.roles import SUGGESTED_ROLES
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.cluster.fit import ModelNeed
from tests.helpers import gpu, machine


def test_qwen_fits_on_4gb_when_embedding_role_stays_on_cpu(tmp_path: Path, monkeypatch):
    def estimate(path, ctx_size, parallel, cache="f16"):
        name = Path(path).name
        if name.startswith("qwen3-4b"):
            return ModelNeed(2382, 576, 2958, "qwen")
        if name.startswith("bge-m3"):
            return ModelNeed(989, 0, 989, "bge")
        return ModelNeed(1, 0, 1, "")

    monkeypatch.setattr("fast_aggregation.coordinator.service.estimate_need", estimate)
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "laptop",
        name="laptop",
        host="192.168.1.16",
        http_port=47080,
        rpc_port=50052,
        resources=machine(gpus=[gpu(free=4096 - 163, total=4096)], ram=16000),
        preferred_backend="cuda",
    )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    role = dict(SUGGESTED_ROLES["embedding"])
    role.update({"node_id": "laptop", "status": "assigned", "state": "assigned", "model_path": "bge-m3-Q8_0.gguf"})
    service._roles = {"embedding": role}

    qwen = tmp_path / "qwen3-4b-Q4_K_M.gguf"
    bge = tmp_path / "bge-m3-Q8_0.gguf"
    qwen.write_bytes(b"GGUF")
    bge.write_bytes(b"GGUF")
    llm = service.describe_model(str(qwen), ctx=4096, allow_cpu=False, reserve_mb=512)
    embed = service.describe_model(str(bge), ctx=512, allow_cpu=False, reserve_mb=512)
    assert llm["fits"] is True, llm["error"]
    assert embed["fits"] is True, embed["error"]
    assert "ОЗУ" in (embed.get("note") or embed.get("plan", {}).get("devices", [{}])[0].get("name", "")) or embed["plan"]["devices"][0]["kind"] == "cpu"

    huge = tmp_path / "qwen3-70b.gguf"
    huge.write_bytes(b"GGUF")

    def estimate_huge(path, ctx_size, parallel, cache="f16"):
        if Path(path).name.startswith("qwen3-70b"):
            return ModelNeed(20000, 1000, 21000, "huge")
        return estimate(path, ctx_size, parallel, cache)

    monkeypatch.setattr("fast_aggregation.coordinator.service.estimate_need", estimate_huge)
    refused = service.describe_model(str(huge), ctx=4096, allow_cpu=False, reserve_mb=512)
    assert refused["fits"] is False
    assert "3933" in refused["error"]
    assert "резерв 512" in refused["error"]
    assert "ничего не зарезервировано" in refused["error"]
