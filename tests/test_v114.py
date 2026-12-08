"""1.1.4: эксперты MoE в ОЗУ, галочка только пересчитывает таблицу."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.fit import ModelNeed, apply_moe_fit, expert_offload_pattern, plan_expert_offload
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.v11 import moe_override, rpc_buffer_names, sanitize_override_tensors
from fast_aggregation.coordinator.service import CoordinatorService
from tests.helpers import gpu, machine

ROOT = Path(__file__).resolve().parents[1]


def test_partial_expert_offload_fits_two_5060_and_checks_ram():
    layers = {0: 5500.0, 1: 5500.0, 2: 5500.0, 3: 5500.0}
    # 30979 + 384 = 31363, в двух картах 25782. Хватает, если увести два последних слоя.
    decision = plan_expert_offload(
        layers,
        weight_mb=30979,
        kv_mb=384,
        have_vram_mb=25782,
        ram_free_mb=65536,
    )
    assert decision["fits"] is True
    assert decision["off_layers"] == [2, 3]
    assert decision["fit_text"] == "влезет (эксперты в ОЗУ 10.7 ГиБ)"
    pattern = expert_offload_pattern(decision["off_layers"], [0, 1, 2, 3])
    assert pattern == r"blk\.(2|3)\.ffn_(gate|up|down)_exps\.weight"
    assert "=CPU" not in pattern
    tight = plan_expert_offload(
        layers,
        weight_mb=30979,
        kv_mb=384,
        have_vram_mb=25782,
        ram_free_mb=3000,
    )
    assert tight["fits"] is False
    assert "ОЗУ координатора" in tight["error"]


def test_apply_moe_fit_targets_cpu_and_both_rpc0_names(tmp_path: Path):
    model = tmp_path / "Qwen3-30B-A3B-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    need = ModelNeed(30979, 384, 31363, "q8")

    def layers(_path):
        return {0: 5500.0, 1: 5500.0, 2: 5500.0, 3: 5500.0}

    def meta(_path):
        return {"expert_count": 128}

    import fast_aggregation.cluster.fit as fit

    monkeypatch = __import__("pytest").MonkeyPatch()
    monkeypatch.setattr(fit, "read_expert_layers", layers)
    monkeypatch.setattr(fit, "read_gguf_metadata", meta)
    try:
        same, idle = apply_moe_fit(str(model), need, enabled=False, have_vram_mb=25782, ram_free_mb=65536)
        assert idle["active"] is False
        assert same.total_mb == 31363
        reduced, info = apply_moe_fit(str(model), need, enabled=True, have_vram_mb=25782, ram_free_mb=65536)
    finally:
        monkeypatch.undo()
    assert info["active"] is True
    assert info["fit_text"].startswith("влезет (эксперты в ОЗУ ")
    assert reduced.total_mb < 25782
    buffers = rpc_buffer_names(["10.32.237.73:50052", "127.0.0.1:50160"])
    assert buffers == ["CPU", "RPC0[10.32.237.73:50052]", "RPC0[127.0.0.1:50160]"]
    rules = moe_override(None, True, True, buffers, offload_pattern=info["pattern"])
    assert rules == [info["pattern"] + "=CPU"]
    assert sanitize_override_tensors(
        [r"blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight=RPC0", rules[0]],
        buffers,
    ) == rules


def test_models_row_fits_with_experts_in_ram_and_toggle_does_not_start(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "fast_aggregation.coordinator.service.estimate_need",
        lambda *args, **kwargs: ModelNeed(30979, 384, 31363, "q8"),
    )
    monkeypatch.setattr(
        "fast_aggregation.cluster.fit.read_gguf_metadata",
        lambda _path: {"expert_count": 128},
    )
    monkeypatch.setattr(
        "fast_aggregation.cluster.fit.read_expert_layers",
        lambda _path: {0: 5500.0, 1: 5500.0, 2: 5500.0, 3: 5500.0},
    )
    registry = NodeRegistry(ttl=60)
    card = gpu(free=13403, total=16384)
    for node_id, host in (("coord", "10.32.237.25"), ("dod", "10.32.237.73")):
        registry.upsert_details(
            node_id,
            name=node_id,
            host=host,
            http_port=18090,
            rpc_port=50052,
            resources=machine(gpus=[card], ram=65536),
            preferred_backend="cuda",
        )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service._coordinator_ram_mb = lambda: 65536
    model = tmp_path / "Qwen3-30B-A3B-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    blocked = service.describe_model(str(model), ctx=16384, allow_cpu=False, reserve_mb=512, moe=False)
    assert blocked["fits"] is False
    opened = service.describe_model(str(model), ctx=16384, allow_cpu=False, reserve_mb=512, moe=True)
    assert opened["fits"] is True
    assert opened["fit_text"] == "влезет (эксперты в ОЗУ 10.7 ГиБ)"
    assert service.phase != "running"
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    toggle = page[page.index("function bindMoeToggle") : page.index("function showFetchError")]
    assert "fastagg-moe" in toggle
    assert "refresh()" in toggle
    assert "/api/cluster/start" not in toggle
    assert "moe=${moe}" in page
    assert "data-start=" in page
    assert "item.fits ? \"disabled\"" not in page
