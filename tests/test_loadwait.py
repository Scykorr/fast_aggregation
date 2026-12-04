"""Медленная передача весов не обрывается на 180 с, тишина — обрывается."""

from fast_aggregation.cluster.loadwait import LoadPolicy, hard_cap_sec, slow_link_text, watch_load
from fast_aggregation.models import PlacementPlan, PlannedDevice


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay


def _device(node_id: str, name: str, host: str, share: float, memory: int) -> PlannedDevice:
    return PlannedDevice(
        node_id=node_id,
        node_name=name,
        host=host,
        rpc_port=50052,
        http_port=47000,
        device_index=0,
        backend="cuda",
        name="RTX 5060 Ti",
        kind="gpu",
        memory_mb=memory,
        share=share,
        weight=memory,
    )


def test_slow_progress_survives_past_the_old_180s_deadline():
    clock = Clock()
    policy = LoadPolicy(stall_sec=300, min_cap_sec=3600, poll_sec=5)

    def sample() -> dict:
        sent = int(clock.now * 2_000_000)
        return {"log_lines": 4, "io_bytes": sent, "net_sent": sent, "vram_free_mb": 16000}

    outcome = watch_load(
        alive=lambda: True,
        exit_code=lambda: None,
        healthy=lambda: clock.now >= 200,
        sample=sample,
        clock=clock,
        sleep=clock.sleep,
        policy=policy,
        weight_bytes=12 * 1024**3,
        mbps=100,
    )
    assert outcome.status == "ready"
    assert clock.now >= 200


def test_no_progress_times_out_as_a_stall():
    clock = Clock()
    policy = LoadPolicy(stall_sec=300, min_cap_sec=3600, poll_sec=30)
    outcome = watch_load(
        alive=lambda: True,
        exit_code=lambda: None,
        healthy=lambda: False,
        sample=lambda: {"log_lines": 2, "io_bytes": 1000, "net_sent": 1000, "vram_free_mb": 15000},
        clock=clock,
        sleep=clock.sleep,
        policy=policy,
        weight_bytes=12 * 1024**3,
        mbps=100,
    )
    assert outcome.status == "stall"
    assert "нет движения" in outcome.reason
    assert clock.now >= 300


def test_exit_code_is_part_of_the_reason():
    outcome = watch_load(
        alive=lambda: False,
        exit_code=lambda: 1,
        healthy=lambda: False,
        sample=lambda: {},
        clock=lambda: 0.0,
        sleep=lambda _delay: None,
        policy=LoadPolicy(poll_sec=1),
        weight_bytes=0,
        mbps=None,
    )
    assert outcome.status == "exited"
    assert "код выхода 1" in outcome.reason


def test_hundred_megabit_cap_covers_a_twelve_gib_transfer():
    cap = hard_cap_sec(12 * 1024**3, 100)
    assert cap >= 17 * 60
    assert hard_cap_sec(12 * 1024**3, 2500) == 600


def test_slow_link_warns_before_deploy():
    plan = PlacementPlan(
        devices=[
            _device("desk", "DESKTOP", "10.32.237.25", 0.34, 12000),
            _device("vc", "DOD-VC", "10.32.237.73", 0.66, 15000),
        ]
    )
    text = slow_link_text(plan, 17769, "desk", {"desk": 2500, "vc": 100})
    assert "DOD-VC" in text
    assert "100 Мбит/с" in text
    assert "мин" in text
    assert "DESKTOP" not in text
