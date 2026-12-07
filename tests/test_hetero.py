"""Смешанный кластер: 16 ГиБ, 4 ГиБ, только CPU и телефон."""

from fast_aggregation.cluster.hetero import assign_models, explain_weak, heavy_gate
from tests.helpers import gpu, machine


def _mix():
    strong = {"name": "strong-pc", "os_name": "Windows", "gpus": [gpu(name="5060", free=16000, total=16000).to_dict()], "ram_mb": 32000}
    weak = {"name": "laptop", "os_name": "Windows", "gpus": [gpu(name="3050", free=3500, total=4096).to_dict()], "ram_mb": 16000}
    cpu = {"name": "cpu-box", "os_name": "Windows", "gpus": [], "ram_mb": 16000}
    phone = {"name": "pixel", "os_name": "Android", "device_class": "phone", "gpus": [], "ram_mb": 6000}
    return [strong, weak, cpu, phone]


def test_big_model_lands_on_the_strong_card_only():
    mix = _mix()
    plan = assign_models(
        [{"name": "big.gguf", "need_mib": 12000}, {"name": "tiny.gguf", "need_mib": 2000}],
        mix,
    )
    by_name = {item["name"]: item for item in plan["placed"]}
    assert by_name["big.gguf"]["node"] == "strong-pc"
    assert by_name["tiny.gguf"]["node"] == "laptop"
    assert any("только CPU" in note for note in plan["notes"])
    assert any("телефон" in note for note in plan["notes"])
    assert "слабая карта" in explain_weak(mix[1])


def test_heavy_features_refuse_without_a_card_and_do_not_raise():
    mix = _mix()
    assert heavy_gate("multimodal", mix)["ok"] is True
    assert heavy_gate("whisper", mix)["ok"] is True
    poor = [{"name": "phone", "os_name": "Android", "device_class": "phone", "gpus": [], "ram_mb": 2000}]
    refused = heavy_gate("whisper", poor)
    assert refused["ok"] is False
    assert "Кластер" in refused["detail"] or "памяти" in refused["detail"]
    # Планировщик по-прежнему строит разрез по реальной памяти и не требует равных узлов.
    from fast_aggregation.cluster.planner import plan_placement
    from fast_aggregation.models import ClusterNode

    nodes = [
        ClusterNode("s", "strong-pc", "10.0.0.2", 1, 2, True, machine(gpus=[gpu(name="5060", free=16000, total=16000)])),
        ClusterNode("w", "laptop", "10.0.0.3", 1, 2, True, machine(gpus=[gpu(name="3050", free=3500, total=4096)])),
        ClusterNode("c", "cpu-box", "10.0.0.4", 1, 2, True, machine(gpus=[], cuda=False)),
    ]
    plan = plan_placement(nodes, reserve_mb=512)
    assert plan.devices
    assert max(device.memory_mb for device in plan.devices) > min(device.memory_mb for device in plan.devices)
    assert any("только CPU" in item for item in plan.warnings)
