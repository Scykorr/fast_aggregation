"""1.1.6: сумма VRAM узлов, свои процессы, автозапуск и SHA256 по редиректу."""

from __future__ import annotations

import os
from pathlib import Path

from fast_aggregation.cluster.fit import ModelNeed, choose_fit_plan
from fast_aggregation.cluster.program_update import github_latest
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import PlacementError
from fast_aggregation.models import PlacementPlan, PlannedDevice
from fast_aggregation.runtime.processes import KILL_ON_JOB_CLOSE, ensure_kill_job, install_close_handler, reap_orphaned_servers
from tests.helpers import gpu, machine

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {index: 765.0 for index in range(24)}


def _cards() -> list[dict]:
    return [
        {"node_id": "coord", "name": "DESKTOP-AKTF4DT", "memory_mb": 13751},
        {"node_id": "dod", "name": "DOD-VC", "memory_mb": 15625},
    ]


def test_live_numbers_split_keeps_a_few_gib_of_experts_in_ram():
    one = choose_fit_plan(
        _cards()[:1],
        weight_mb=30979,
        kv_mb=768,
        layers=LAYERS,
        ram_free_mb=19634,
        mode="split",
        moe=True,
    )
    assert one["fits"] is False
    assert "18360" in one["error"]
    assert "19634" in one["error"]

    both = choose_fit_plan(
        _cards(),
        weight_mb=30979,
        kv_mb=768,
        layers=LAYERS,
        ram_free_mb=19634,
        mode="split",
        moe=True,
    )
    assert both["fits"] is True
    assert both["mode"] == "split"
    assert both["have_vram_mb"] == 13751 + 15625
    assert set(both["node_ids"]) == {"coord", "dod"}
    assert 2000 < both["off_mb"] < 6000
    assert "влезет (эксперты в ОЗУ" in both["fit_text"]

    auto = choose_fit_plan(
        _cards(),
        weight_mb=30979,
        kv_mb=768,
        layers=LAYERS,
        ram_free_mb=19634,
        mode="auto",
        moe=True,
    )
    assert auto["mode"] == "split"
    assert auto["fits"] is True
    assert auto["off_mb"] == both["off_mb"]
    assert "На одну машину модель не влезает" in auto["note"]


def test_auto_stays_on_one_machine_when_the_model_fits():
    choice = choose_fit_plan(
        [{"node_id": "only", "memory_mb": 20000}, {"node_id": "other", "memory_mb": 8000}],
        weight_mb=4000,
        kv_mb=200,
        layers={0: 500.0},
        ram_free_mb=8000,
        mode="auto",
        moe=True,
    )
    assert choice["mode"] == "single"
    assert choice["node_ids"] == ["only"]
    assert choice["off_mb"] == 0


def test_model_row_uses_the_same_split(tmp_path: Path, monkeypatch):
    devices = [
        PlannedDevice("coord", "DESKTOP-AKTF4DT", "10.32.237.25", 50160, 18090, 0, "cuda", "5060", "gpu", 13751, 0.5, 13751),
        PlannedDevice("dod", "DOD-VC", "10.32.237.73", 50052, 47000, 0, "cuda", "5060", "gpu", 15625, 0.5, 15625),
    ]
    monkeypatch.setattr(
        "fast_aggregation.coordinator.service.estimate_need",
        lambda *args, **kwargs: ModelNeed(30979, 768, 31747, "q8"),
    )
    monkeypatch.setattr("fast_aggregation.cluster.fit.read_gguf_metadata", lambda _path: {"expert_count": 128})
    monkeypatch.setattr("fast_aggregation.cluster.fit.read_expert_layers", lambda _path: dict(LAYERS))
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.preview_plan = lambda **kwargs: PlacementPlan(devices=list(devices))
    service._coordinator_ram_mb = lambda: 19634
    model = tmp_path / "Qwen3-30B-A3B-Q8_0.gguf"
    model.write_bytes(b"GGUF")
    row = service.describe_model(str(model), ctx=8192, allow_cpu=False, reserve_mb=512, moe=True, place="auto")
    assert row["fits"] is True
    assert "18360" not in (row["error"] or "")
    assert "На одну машину модель не влезает" in (row["placement_note"] or "")
    assert {item["node_id"] for item in row["plan"]["devices"]} == {"coord", "dod"}


def test_identical_autostart_stops_after_two_failures(tmp_path: Path):
    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "coord",
        name="DESKTOP-AKTF4DT",
        host="10.32.237.25",
        http_port=18090,
        resources=machine(gpus=[gpu(free=14263, total=16384)], ram=19634),
    )
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    calls = []

    def fail(**kwargs):
        calls.append(kwargs.get("placement"))
        raise PlacementError("Эксперты не помещаются в ОЗУ координатора: нужно около 18360 МиБ")

    service.start_cluster = fail
    service._persisted_llm = {"model_path": "Qwen3-30B-A3B-Q8_0.gguf", "placement": "split", "moe": True}
    service.phase = "idle"
    service.restore_once()
    assert getattr(service, "_llm_restore_give_up", False) is False
    assert "Повтор запуска" in service._watch_banner
    service._restore_not_before = 0
    service.restore_once()
    assert service._llm_restore_give_up is True
    assert "Одинаковая ошибка два раза" in service._watch_banner
    assert "Измените контекст" in service._watch_banner
    service.restore_once()
    assert calls == ["split", "split"]


def test_sha256_follows_github_redirect(monkeypatch):
    seen = {}

    class Response:
        def __init__(self, payload=None, text=""):
            self._payload = payload
            self.text = text
            self.status_code = 200

        def json(self):
            return self._payload

    def fake_get(url, **kwargs):
        if str(url).endswith("/releases"):
            return Response(
                [
                    {
                        "tag_name": "v1.1.6",
                        "draft": False,
                        "prerelease": False,
                        "assets": [
                            {"name": "fastagg-setup-1.1.6-b51.exe", "browser_download_url": "https://example.test/exe"},
                            {"name": "fastagg-setup-1.1.6-b51.exe.sha256", "browser_download_url": "https://example.test/sha"},
                        ],
                    }
                ]
            )
        seen.update(kwargs)
        return Response(text="abc123  fastagg-setup-1.1.6-b51.exe\n")

    monkeypatch.setattr("httpx.get", fake_get)
    result = github_latest()
    assert seen.get("follow_redirects") is True
    assert result["sha256"] == "abc123"


def test_reap_ignores_someone_elses_llama_server(tmp_path: Path):
    root = tmp_path / "runtimes"
    root.mkdir()
    ours = root / "llama-server.exe"
    ours.write_bytes(b"ours")
    foreign_dir = tmp_path / "other"
    foreign_dir.mkdir()
    foreign = foreign_dir / "llama-server.exe"
    foreign.write_bytes(b"theirs")
    role = root / "role-server.exe"
    role.write_bytes(b"role")
    pid_file = tmp_path / "servers.pids"
    pid_file.write_text("7\n")
    killed = []
    stopped = reap_orphaned_servers(
        root,
        listing=lambda: [(4, str(ours)), (5, str(foreign)), (7, str(role))],
        kill=lambda pid: killed.append(pid),
        pid_file=pid_file,
    )
    assert stopped == [4, 7]
    assert 5 not in killed


def test_close_handler_is_a_windows_job():
    assert KILL_ON_JOB_CLOSE == 0x2000
    if os.name == "nt":
        assert ensure_kill_job()
        assert install_close_handler(lambda: None) is True
    else:
        assert ensure_kill_job() is None
        assert install_close_handler(lambda: None) is False


def test_release_stops_our_server_and_sees_freed_vram(tmp_path: Path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)

    class Engine:
        def __init__(self):
            self.on = True

        def running(self):
            return self.on

        def stop(self, timeout=8):
            self.on = False

        def pid(self):
            return 42

    class Node:
        def __init__(self):
            self.settings = type("S", (), {"node_id": "coord"})()
            self.resources = machine(gpus=[gpu(free=1500, total=16384)])
            self._process = None
            self.stopped = False

        def describe(self):
            return {"node_id": "coord", "advertise_host": "127.0.0.1", "name": "coord"}

        def stop_rpc(self, force=False):
            self.stopped = True

        def refresh_resources(self):
            self.resources = machine(gpus=[gpu(free=14263, total=16384)])
            return self.resources

    service.engine = Engine()
    service.node = Node()
    service.publish_local = lambda: None
    service._release_own_servers()
    assert service.engine is None
    assert service.node.stopped is True
    assert service._local_nvidia_free() == 14263


def test_power_buttons_and_labels():
    page = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in page
    assert "https://" not in page
    assert 'id="stop-all"' in page
    assert 'id="power-off"' in page
    assert "Остановить всё" in page
    assert "Остановить модель и роли на всех узлах? Видеокарты освободятся, координатор останется." in page
    assert "Выключить координатор? Модель и роли остановятся, окно программы закроется." in page
    assert "Сначала одна машина, если не влезает — разрез по всем узлам" in page
    assert "одной машине без выгрузки экспертов" not in page
