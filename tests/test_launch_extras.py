"""Прогресс разреза, прогрев, контекст, черновик, журналы и сторож."""

from pathlib import Path

from fast_aggregation.cluster.launch_extras import (
    cache_hit_from_log,
    draft_compatible,
    filter_log_lines,
    largest_context,
    node_transfer_rows,
    warmup_plan,
    watchdog_delay,
)
from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.models import ClusterNode
from fast_aggregation.runtime.commands import llama_server_argv
from tests.helpers import gpu, machine


def test_split_progress_shows_percent_and_cache_hit():
    rows = node_transfer_rows(
        12 * 1024 * 1024 * 1024,
        3 * 1024 * 1024 * 1024,
        [
            {"name": "DOD-VC", "share": 0.5, "cache_bytes": 0},
            {"name": "DESKTOP-AKTF4DT", "share": 0.5, "cache_bytes": 8 * 1024 * 1024 * 1024},
        ],
        elapsed_sec=10,
    )
    assert rows[0]["percent"] == 25
    assert rows[0]["cache_hit"] is False
    assert "МиБ" in rows[0]["status"]
    assert rows[1]["cache_hit"] is True
    assert rows[1]["status"] == "кэш"
    assert cache_hit_from_log("loaded from cache tensor 3")


def test_warmup_reports_free_space_and_existing_cache():
    rows = warmup_plan(
        [
            {"name": "DOD-VC", "share": 0.5, "weight_mb": 12000, "bandwidth_mbps": 100, "cache_mb": 0, "free_mb": 20000},
            {"name": "DOD-TC1", "share": 0.5, "weight_mb": 12000, "cache_mb": 100, "free_mb": 1000},
            {"name": "DESKTOP", "share": 1, "weight_mb": 1000, "cache_mb": 900, "free_mb": 100},
        ]
    )
    assert "нужно передать" in rows[0]["status"]
    assert rows[0]["eta_sec"] > 0
    assert rows[1]["status"].startswith("мало места")
    assert rows[2]["status"] == "кэш уже есть"


def test_largest_context_explains_the_room_left():
    hint = largest_context(usable_mib=10000, weight_mib=4000, bytes_per_token=1024, parallel=1)
    assert hint["ctx"] > 0
    assert hint["ctx"] % 256 == 0
    assert "свободно" in hint["explanation"]
    empty = largest_context(usable_mib=1000, weight_mib=2000, bytes_per_token=100)
    assert empty["ctx"] == 0


def test_draft_warns_on_a_different_family_and_is_passed_to_llama():
    assert draft_compatible("qwen2.5-7b-q4_k_m.gguf", "qwen2.5-1.5b-q8_0.gguf")["ok"] is True
    warning = draft_compatible("qwen2.5-7b-q4.gguf", "llama-3-8b-q4.gguf")
    assert warning["ok"] is False
    assert "токенизатор" in warning["warning"]
    nodes = [
        ClusterNode("a", "a", "10.0.0.2", 1, 2, True, machine(gpus=[gpu(free=8000, total=8000)]), "cuda"),
    ]
    plan = plan_placement(nodes, reserve_mb=0)
    argv = llama_server_argv(
        Path("llama-server"),
        plan,
        model_path="main.gguf",
        hf_repo=None,
        port=18080,
        draft_path="draft.gguf",
    )
    assert argv[argv.index("--model-draft") + 1] == "draft.gguf"
    assert "--draft-max" in argv


def test_log_filter_and_watchdog_backoff():
    lines = filter_log_lines(["ok", "ERROR: boom", "тихо"], errors_only=True)
    assert lines == ["ERROR: boom"]
    assert watchdog_delay(1) == 5
    assert watchdog_delay(2) == 15
    assert watchdog_delay(3) == 45
