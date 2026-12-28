"""1.1.14: квота VRAM и правки автоподбора моделей."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.advisor import (
    is_generative_llm,
    offline_rows,
    rank_key,
    score_candidate,
    verdict,
)
from fast_aggregation.cluster.catalog import Capacity, kv_mib, recommend
from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.cluster.vramquota import effective_vram_mb, gb_to_mb, rpc_mem_mb
from fast_aggregation.models import ClusterNode, NodeLimits
from fast_aggregation.node.service import NodeService, NodeSettings
from fast_aggregation.runtime.commands import rpc_server_argv, rpc_supports_mem
from tests.helpers import gpu, machine


def test_effective_vram_is_min_of_local_coordinator_and_free():
    assert effective_vram_mb(96 * 1024, local_cap_mb=25 * 1024, coordinator_cap_mb=30 * 1024) == 25 * 1024
    assert effective_vram_mb(20 * 1024, local_cap_mb=25 * 1024, coordinator_cap_mb=30 * 1024) == 20 * 1024
    assert effective_vram_mb(96 * 1024, local_cap_mb=None, coordinator_cap_mb=0) == 96 * 1024
    assert rpc_mem_mb(90 * 1024, local_cap_mb=None, coordinator_cap_mb=None) is None
    assert rpc_mem_mb(90 * 1024, local_cap_mb=25 * 1024, coordinator_cap_mb=40 * 1024) == 25 * 1024
    assert gb_to_mb(25) == 25600


def test_planner_applies_local_and_coordinator_vram_quota():
    resources = machine(gpus=[gpu(free=96_000, total=96_000)])
    node = ClusterNode(
        node_id="shared",
        name="shared",
        host="10.0.0.8",
        http_port=47000,
        rpc_port=50052,
        online=True,
        resources=resources,
        preferred_backend="cuda",
        limits=NodeLimits(memory_cap_mb=30 * 1024),
        max_vram_mb=25 * 1024,
    )
    plan = plan_placement([node], reserve_mb=0)
    assert plan.devices[0].memory_mb == 25 * 1024


def test_rpc_server_argv_passes_mem_when_supported():
    argv = rpc_server_argv(Path("ggml-rpc-server"), port=50052, mem_mb=20480, cache=True)
    assert argv[argv.index("--mem") + 1] == "20480"
    assert rpc_supports_mem("--host --port --mem --cache")
    assert not rpc_supports_mem("--host --port --cache")


def test_node_persists_local_vram_quota(tmp_path: Path):
    settings = NodeSettings(
        node_id="n1",
        name="n1",
        http_port=47000,
        rpc_port=50052,
        advertise_host="127.0.0.1",
        data_dir=tmp_path,
        preferred_backend="cpu",
    )
    service = NodeService(settings, prober=lambda: machine(gpus=[gpu(free=8000, total=8000)]))
    saved = service.set_max_vram_mb(gb_to_mb(12))
    assert saved["max_vram_mb"] == 12 * 1024
    assert service.settings.max_vram_mb == 12 * 1024
    assert service.describe()["max_vram_mb"] == 12 * 1024
    assert service.announce().max_vram_mb == 12 * 1024
    again = NodeService(settings, prober=lambda: machine(gpus=[gpu(free=8000, total=8000)]))
    assert again.settings.max_vram_mb == 12 * 1024


def test_advisor_filters_embed_and_rerank_models():
    assert is_generative_llm({"architecture": "bert"}, "bge-m3.gguf") is False
    assert is_generative_llm({"architecture": "qwen3"}, "Qwen3-14B-Q5_K_M.gguf") is True
    row = score_candidate(
        name="bge-reranker-v2-m3-Q8_0.gguf",
        weight_mb=600,
        meta={"architecture": "xlm-roberta", "block_count": 12, "head_count": 12, "head_count_kv": 12, "embedding_length": 1024},
        free_mb=24000,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="любые",
    )
    assert row is None


def test_advisor_marks_short_native_context_and_ranks_below():
    short = score_candidate(
        name="tiny-Q4_K_M.gguf",
        weight_mb=1800,
        meta={
            "architecture": "qwen2",
            "block_count": 28,
            "head_count": 16,
            "head_count_kv": 8,
            "embedding_length": 1536,
            "context_length": 4096,
        },
        free_mb=24000,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="любые",
    )
    full = score_candidate(
        name="mid-Q5_K_M.gguf",
        weight_mb=9000,
        meta={
            "architecture": "qwen3",
            "block_count": 40,
            "head_count": 40,
            "head_count_kv": 8,
            "embedding_length": 5120,
            "context_length": 32768,
        },
        free_mb=24000,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="любые",
    )
    assert short is not None and full is not None
    assert short["native_ctx_ok"] is False
    assert "родной контекст" in short["verdict"]
    assert full["native_ctx_ok"] is True
    assert "оптимально" in full["verdict"]
    assert rank_key(full) < rank_key(short)


def test_advisor_prefers_larger_fit_over_tiny_headroom():
    tiny = score_candidate(
        name="3B-Q4_K_M.gguf",
        weight_mb=2000,
        meta={
            "architecture": "qwen2",
            "block_count": 36,
            "head_count": 16,
            "head_count_kv": 2,
            "embedding_length": 2048,
            "context_length": 32768,
            "key_length": 128,
            "value_length": 128,
        },
        free_mb=20000,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="любые",
    )
    mid = score_candidate(
        name="14B-Q5_K_M.gguf",
        weight_mb=10000,
        meta={
            "architecture": "qwen3",
            "block_count": 40,
            "head_count": 40,
            "head_count_kv": 8,
            "embedding_length": 5120,
            "context_length": 32768,
            "key_length": 128,
            "value_length": 128,
        },
        free_mb=20000,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="любые",
    )
    assert tiny is not None and mid is not None
    assert mid["fits_gpu"] is True
    assert tiny["fits_gpu"] is True
    assert mid["headroom_ctx"] > 0
    assert rank_key(mid) < rank_key(tiny)
    rows = offline_rows(
        [
            {"name": tiny["name"], "size_mib": tiny["weight_mb"], "meta": {
                "architecture": "qwen2",
                "block_count": 36,
                "head_count": 16,
                "head_count_kv": 2,
                "embedding_length": 2048,
                "context_length": 32768,
                "key_length": 128,
                "value_length": 128,
            }},
            {"name": mid["name"], "size_mib": mid["weight_mb"], "meta": {
                "architecture": "qwen3",
                "block_count": 40,
                "head_count": 40,
                "head_count_kv": 8,
                "embedding_length": 5120,
                "context_length": 32768,
                "key_length": 128,
                "value_length": 128,
            }},
        ],
        free_mb=20000,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="любые",
    )
    assert rows[0]["name"].startswith("14B")


def test_catalog_recommend_uses_kv_cache_type():
    capacity = Capacity(
        raw_vram_mib=16000,
        raw_ram_mib=32000,
        usable_mib=12000,
        node_count=1,
        slowest_mbps=1000,
        compute_class=1.0,
        notes=(),
    )
    f16 = {row["id"]: row for row in recommend(capacity, ctx=16384, cache="f16")}
    q8 = {row["id"]: row for row in recommend(capacity, ctx=16384, cache="q8_0")}
    assert kv_mib(32, 4096, 32, 8, 16384, cache="q8_0") < kv_mib(32, 4096, 32, 8, 16384, cache="f16")
    assert q8["7b-q4"]["kv_mib"] < f16["7b-q4"]["kv_mib"]
    assert q8["7b-q4"]["max_context"] >= f16["7b-q4"]["max_context"]


def test_verdict_does_not_claim_optimal_when_native_context_is_short():
    text = verdict(fits_gpu=True, tight=False, cpu=False, profile="rag", ctx=16384, native_ctx_ok=False)
    assert "родной контекст" in text


def test_fit_budget_respects_node_vram_quota(tmp_path: Path):
    from fast_aggregation.cluster.registry import NodeRegistry
    from fast_aggregation.coordinator.service import CoordinatorService
    from fast_aggregation.models import resources_from_dict

    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    resources = machine(gpus=[gpu(free=96_000, total=96_000)])
    service.registry.upsert_details(
        "shared",
        name="shared",
        host="10.0.0.8",
        http_port=47000,
        rpc_port=50052,
        resources=resources,
        preferred_backend="cuda",
        limits=NodeLimits(memory_cap_mb=20 * 1024),
        max_vram_mb=25 * 1024,
        set_max_vram=True,
        seen=True,
    )
    free, _ram, _weight, _kv = service._fit_budget("", 4096, 0)
    assert free == 20 * 1024
