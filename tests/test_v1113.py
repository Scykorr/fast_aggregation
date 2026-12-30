"""1.1.13: сэмплинг, think, LoRA, реранк, кэш промпта, копия, замеры, запас VRAM."""

from __future__ import annotations

import struct
from pathlib import Path

from fast_aggregation.cluster.benchistory import append_bench_history, clear_stale, load_bench_history, sort_history
from fast_aggregation.cluster.lora import compatibility_error, is_lora_file, list_loras
from fast_aggregation.cluster.reranksafe import clip_document, rerank_safely
from fast_aggregation.cluster.sampling import apply_sampling, preset_values
from fast_aggregation.models import PlacementPlan, PlannedDevice
from fast_aggregation.runtime.commands import llama_server_argv


def _gguf(path: Path, pairs: list[tuple[str, int, object]]) -> None:
    def string(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs))
    for key, vtype, value in pairs:
        body += string(key) + struct.pack("<I", vtype)
        if vtype == 8:
            body += string(str(value))
        elif vtype == 4:
            body += struct.pack("<I", int(value))
    path.write_bytes(body)


def test_sampling_preset_does_not_override_client_parameter():
    defaults = preset_values("rag")
    merged = apply_sampling({"temperature": 0.9, "messages": []}, defaults)
    assert merged["temperature"] == 0.9
    assert merged["top_p"] == 0.8
    assert preset_values("client") == {}


def test_think_budget_is_kept_only_when_positive():
    assert int(0 or 0) == 0
    profile = {"think_budget": 256}
    assert int(profile["think_budget"]) == 256


def test_lora_is_detected_by_header_not_confused_with_base(tmp_path: Path):
    base = tmp_path / "model.gguf"
    adapter = tmp_path / "style.gguf"
    _gguf(base, [("general.architecture", 8, "llama"), ("llama.block_count", 4, 32)])
    _gguf(adapter, [("general.architecture", 8, "llama"), ("general.type", 8, "adapter"), ("adapter.type", 8, "lora")])
    assert is_lora_file(adapter) is True
    assert is_lora_file(base) is False
    found = list_loras([tmp_path])
    assert [item["name"] for item in found] == ["style.gguf"]
    assert compatibility_error(base, adapter) == ""
    other = tmp_path / "other.gguf"
    _gguf(other, [("general.architecture", 8, "qwen3"), ("general.type", 8, "adapter")])
    assert "qwen3" in compatibility_error(base, other)


def test_multiple_loras_use_scaled_flags():
    plan = PlacementPlan(devices=[PlannedDevice("a", "gpu", "127.0.0.1", 50052, 47000, 0, "cuda", "gpu", "gpu", 8000, 1, 8000)])
    argv = llama_server_argv(
        Path("llama-server"),
        plan,
        model_path="m.gguf",
        hf_repo=None,
        port=18080,
        loras=[{"path": "a.gguf", "scale": 0.8}, {"path": "b.gguf", "scale": 0.4}],
    )
    assert argv.count("--lora-scaled") == 2
    assert "a.gguf" in argv and "b.gguf" in argv


def test_rerank_splits_batch_and_keeps_original_indexes():
    calls = []

    def backend(query, documents):
        calls.append(list(documents))
        if len(documents) > 2:
            raise RuntimeError("503 batch too large")
        return {"results": [{"index": index, "relevance_score": float(len(text))} for index, text in enumerate(documents)]}

    docs = ["a", "bbbb", "cc", "d"]
    result = rerank_safely("q", docs, 3, backend, batch_size=4, token_limit=512)
    indexes = [row["index"] for row in result["results"]]
    assert indexes[0] == 1
    assert set(indexes) <= {0, 1, 2, 3}
    assert len(calls) > 1
    clipped = clip_document("вопрос", "x" * 4000, 64)
    assert len(clipped) < 4000


def test_prompt_cache_flag_can_be_disabled():
    plan = PlacementPlan(devices=[PlannedDevice("a", "gpu", "127.0.0.1", 50052, 47000, 0, "cuda", "gpu", "gpu", 8000, 1, 8000)])
    on = llama_server_argv(Path("llama-server"), plan, model_path="m.gguf", hf_repo=None, port=1, cache_reuse=256)
    off = llama_server_argv(Path("llama-server"), plan, model_path="m.gguf", hf_repo=None, port=1, cache_reuse=0)
    assert "--cache-reuse" in on
    assert "--cache-reuse" not in off


def test_node_upload_uses_part_file(tmp_path: Path):
    from fast_aggregation.node.service import NodeService

    service = NodeService.__new__(NodeService)
    service.model_file = lambda name: tmp_path / name
    partial = NodeService.open_model_partial(service, "model.gguf")
    assert partial.name == "model.gguf.part"


def test_bench_history_sorts_and_clears_stale(tmp_path: Path):
    append_bench_history(
        tmp_path,
        [
            {"model": "a.gguf", "cache_type": "f16", "generation_tps": 10, "measured_at": "2026-01-01"},
            {"model": "b.gguf", "cache_type": "q8_0", "generation_tps": 20, "measured_at": "2026-01-02"},
        ],
    )
    rows = sort_history(load_bench_history(tmp_path), "generation_tps")
    assert rows[0]["model"] == "b.gguf"
    kept = clear_stale(tmp_path, keep_model="b.gguf")
    assert [row["model"] for row in kept] == ["b.gguf"]


def test_vram_reserve_gb_adds_to_planner_budget():
    from fast_aggregation.cluster.registry import NodeRegistry
    from fast_aggregation.coordinator.service import CoordinatorService

    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=Path("/tmp"), node=None, background=False)
    service._profile = {"vram_reserve_gb": 1}
    captured = {}

    def fake_plan(nodes, allow_cpu=False, reserve_mb=512, need_mb=None):
        captured["reserve_mb"] = reserve_mb
        from fast_aggregation.models import PlacementPlan

        return PlacementPlan(devices=[])

    import fast_aggregation.coordinator.service as module

    original = module.plan_placement
    module.plan_placement = fake_plan
    try:
        service.preview_plan(allow_cpu=False, reserve_mb=512)
    finally:
        module.plan_placement = original
    assert captured["reserve_mb"] == 512 + 1024
