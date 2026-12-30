"""b64: лестница KV, порты, прогон и слабое железо."""

from __future__ import annotations

import time
from pathlib import Path

from fast_aggregation.cluster.ladder import choose_parallel, walk_ladder
from fast_aggregation.cluster.registry import NodeRegistry, peer_ttl_sec
from fast_aggregation.constants import PEER_TTL_SEC
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.models import PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine


def test_ladder_degrades_instead_of_failing_on_a_4gb_card():
    form = walk_ladder(weight_mb=3500, kv_f16_mb=1800, base_ctx=8192, ctx=8192, cache="f16", free_mb=3800, min_ctx=4096, ram_mb=16000)
    assert form["fits"] is True
    assert form["cache_type"] in {"q8_0", "q4_0"} or form["ctx_size"] <= 8192
    assert form["ctx_size"] >= 4096
    assert form["confirm"] is None
    assert form["steps"]


def test_min_ctx_from_the_client_is_kept_or_asks_confirmation():
    blocked = walk_ladder(weight_mb=9000, kv_f16_mb=4000, base_ctx=8192, ctx=8192, cache="q4_0", free_mb=1500, min_ctx=8192, cpu_layers=True, ram_mb=2000)
    assert blocked["fits"] is False
    assert blocked["confirm"] is not None
    assert blocked["ctx_size"] >= 8192


def test_parallel_never_cuts_the_client_context():
    wide = choose_parallel(16000, 8192, min_ctx=4096)
    assert wide["parallel"] == 1
    assert wide["ctx"] == 8192
    tight = choose_parallel(3500, 8192, min_ctx=8192)
    assert tight["parallel"] == 1
    assert tight["ctx"] == 8192


def test_busy_run_defers_kv_change(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._run_until = time.time() + 600
    service._fit_budget = lambda *_args, **_kwargs: (3800, 16000, 9000, 2000)
    fitted = service._fit_before_launch(str(tmp_path / "Qwen3-14B-Q5_K_M.gguf"), "f16", 8192, False, 512)
    assert fitted["deferred"] is True
    assert "Отложено" in fitted["reason"]


def test_taken_engine_port_is_replaced_and_published(tmp_path: Path, monkeypatch):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.engine_port = 18080

    def probe(port, host, *_extra):
        del host, _extra
        return port != 18080

    monkeypatch.setattr("fast_aggregation.bindpick._bindable", probe)
    assert service._claim_engine_port() != 18080
    assert service.ports_view()["engine"] == service.engine_port


def test_adding_a_node_during_a_run_does_not_move_roles(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service.begin_run(600)
    service.registry.upsert_details("desk", name="laptop", host="127.0.0.1", http_port=18090, rpc_port=50052, resources=machine(gpus=[gpu(total=4096, free=2000)]), now=time.time())
    service._roles = {
        "embedding": {
            "role": "embedding",
            "status": "up",
            "node_id": "desk",
            "host": "127.0.0.1",
            "model_path": "bge.gguf",
            "port": 18081,
            "pin": False,
        }
    }
    service.reconcile_aux()
    service.registry.upsert_details("extra", name="third", host="10.1.1.8", http_port=47080, rpc_port=50052, resources=machine(gpus=[gpu(total=16384, free=15000)]), now=time.time())
    service.reconcile_aux()
    assert service._roles["embedding"]["node_id"] == "desk"


def test_peer_ttl_defaults_and_reads_the_environment(monkeypatch):
    assert peer_ttl_sec() == PEER_TTL_SEC
    monkeypatch.setenv("FASTAGG_PEER_TTL", "30")
    assert peer_ttl_sec() == 30
    assert NodeRegistry().ttl == 30


def test_hardware_profiles_pick_a_working_form():
    profiles = {
        "3050-4gb": dict(free_mb=3800, ram_mb=16000),
        "5060-16gb": dict(free_mb=15000, ram_mb=32000),
        "cpu": dict(free_mb=0, ram_mb=16000),
        "cluster-3": dict(free_mb=15000 * 3, ram_mb=32000 * 3),
    }
    models = {
        "Qwen3-14B-Q5_K_M": (9000, 1800),
        "small-4b": (2800, 700),
        "bge-m3-Q8_0": (1200, 200),
        "bge-reranker-v2-m3-Q8_0": (1100, 180),
    }
    for name, box in profiles.items():
        for model, (weight, kv) in models.items():
            free = box["free_mb"] or box["ram_mb"] * 0.25
            form = walk_ladder(weight_mb=weight, kv_f16_mb=kv, base_ctx=8192, ctx=8192, cache="f16", free_mb=free, min_ctx=4096, ram_mb=box["ram_mb"])
            assert form["fits"] or form["confirm"], (name, model)
            if form["fits"]:
                assert form["ctx_size"] >= 4096
                assert form["cache_type"] in {"f16", "q8_0", "q4_0"}


def test_split_plan_stays_running_when_only_the_heartbeat_is_stale(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service._launch = {"model_path": "Qwen3-14B-Q5_K_M.gguf", "ctx_size": 8192}
    service.plan = PlacementPlan([PlannedDevice("desk", "DESKTOP", "127.0.0.1", 50052, 18090, 0, "cuda", "5060", "gpu", 8000, 1, 8000)])
    assert service._degrade_pending() is False
