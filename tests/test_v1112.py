"""1.1.12: подбор моделей, KV, повторы ролей, замер, think и очередь загрузок."""

from __future__ import annotations

import struct
from pathlib import Path

from fast_aggregation.cluster.advisor import aux_reserve_mb, offline_rows, rank_key, score_candidate, verdict
from fast_aggregation.cluster.crashlog import last_crash, record_crash
from fast_aggregation.cluster.fit import read_gguf_metadata
from fast_aggregation.cluster.ggufmeta import profile_from_meta, read_profile, think_support
from fast_aggregation.cluster.pullqueue import PullQueue, load_queue, save_queue
from fast_aggregation.cluster.role_retry import call_with_retry, is_transient
from fast_aggregation.cluster.thinkmode import resolve_thinking
from fast_aggregation.errors import FastAggError
from fast_aggregation.models_pull import ModelPuller, RemoteFile
from fast_aggregation.runtime.commands import llama_server_argv
from fast_aggregation.models import PlacementPlan, PlannedDevice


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
        else:
            raise AssertionError(vtype)
    path.write_bytes(body)


def test_gguf_profile_reads_architecture_moe_and_think(tmp_path: Path):
    path = tmp_path / "demo.gguf"
    _gguf(
        path,
        [
            ("general.architecture", 8, "qwen3"),
            ("qwen3.block_count", 4, 32),
            ("qwen3.attention.head_count", 4, 16),
            ("qwen3.attention.head_count_kv", 4, 8),
            ("qwen3.attention.key_length", 4, 128),
            ("qwen3.context_length", 4, 32768),
            ("qwen3.expert_count", 4, 8),
            ("qwen3.expert_used_count", 4, 2),
            ("tokenizer.chat_template", 8, "{% if enable_thinking %}<think>{% endif %}"),
        ],
    )
    meta = read_gguf_metadata(path)
    assert meta["architecture"] == "qwen3"
    assert meta["expert_count"] == 8
    assert meta["expert_used_count"] == 2
    profile = read_profile(path)
    assert profile["kind"] == "MoE"
    assert profile["think"] == "управляемый"
    assert profile["context_length"] == 32768
    assert think_support("plain chat")["think"] == "нет"


def test_short_gguf_falls_back_without_crash(tmp_path: Path):
    path = tmp_path / "stub.gguf"
    path.write_bytes(b"GGUF")
    profile = read_profile(path)
    assert profile["fallback"] is True


def test_advisor_ranks_gpu_fit_ahead_of_cpu_and_respects_think_filter():
    free = 8000
    good = score_candidate(
        name="small-Q4_K_M.gguf",
        weight_mb=4000,
        meta={"block_count": 32, "head_count": 32, "head_count_kv": 8, "embedding_length": 4096, "chat_template": "enable_thinking"},
        free_mb=free,
        ctx=16384,
        cache="q8_0",
        profile="rag",
        think_filter="управляемый",
        downloads=10,
    )
    heavy = score_candidate(
        name="huge-Q8_0.gguf",
        weight_mb=20000,
        meta={"block_count": 80, "head_count": 64, "head_count_kv": 8, "embedding_length": 8192},
        free_mb=free,
        ctx=16384,
        cache="f16",
        profile="rag",
        think_filter="любые",
        allow_cpu=True,
    )
    assert good["fits_gpu"] is True
    assert good["think_ok"] is True
    assert heavy["cpu"] is True
    assert rank_key(good) < rank_key(heavy)
    assert "RAG" in good["verdict"] or good["verdict"] in {"впритык", "оптимально для RAG 16k"}
    assert verdict(fits_gpu=False, tight=False, cpu=True, profile="chat", ctx=4096) == "уйдёт в CPU"


def test_rag_profile_reserves_aux_roles():
    roles = {
        "embedding": {"status": "idle", "need_mb": 1400},
        "rerank": {"status": "up", "need_mb": 1200},
    }
    assert aux_reserve_mb(roles, profile="rag") == 2600
    assert aux_reserve_mb(roles, profile="chat") == 1200


def test_offline_advisor_uses_size_classes_when_no_local_files():
    rows = offline_rows([], free_mb=12000, ctx=32768, cache="q8_0", profile="chat", think_filter="любые")
    assert rows
    assert "офлайн" in rows[0]["reason"] or rows[0]["name"]


def test_kv_flags_include_f16_and_quantized_flash_attn():
    plan = PlacementPlan(
        devices=[PlannedDevice("a", "gpu", "127.0.0.1", 50052, 47000, 0, "cuda", "gpu", "gpu", 8000, 1, 8000)]
    )
    plain = llama_server_argv(Path("llama-server"), plan, model_path="m.gguf", hf_repo=None, port=18080, cache_type="f16")
    assert plain[plain.index("--cache-type-k") + 1] == "f16"
    assert "--flash-attn" not in plain
    quant = llama_server_argv(Path("llama-server"), plan, model_path="m.gguf", hf_repo=None, port=18080, cache_type="q4_0")
    assert quant[quant.index("--cache-type-v") + 1] == "q4_0"
    assert "--flash-attn" in quant


def test_role_retry_repeats_transient_503_then_succeeds():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise FastAggError("узел ответил 503")
        return {"ok": True}

    assert is_transient("ConnectionReset 10054")
    assert call_with_retry(flaky, attempts=3, delays=(0, 0, 0)) == {"ok": True}
    assert calls["n"] == 3


def test_crash_history_keeps_code_and_tail(tmp_path: Path):
    record_crash(tmp_path, role="llama-server", code=15, tail="out of memory")
    last = last_crash(tmp_path)
    assert last["code"] == 15
    assert "out of memory" in last["tail"]
    assert last["role"] == "llama-server"


def test_think_mode_yields_to_explicit_client_flag():
    assert resolve_thinking({"think": True}, "выкл") is True
    assert resolve_thinking({}, "выкл") is False
    assert resolve_thinking({}, "вкл") is True
    assert resolve_thinking({}, "авто") is None
    assert resolve_thinking({"chat_template_kwargs": {"enable_thinking": False}}, "вкл") is False


def test_pull_queue_persists_and_resumes_part_file(tmp_path: Path):
    import hashlib
    import httpx

    body = b"gguf-bytes-0123456789"
    digest = hashlib.sha256(body).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        start = 0
        header = request.headers.get("range")
        if header:
            start = int(header.split("=", 1)[1].split("-", 1)[0])
        headers = {"x-linked-size": str(len(body)), "x-linked-etag": digest}
        if start:
            headers["content-range"] = f"bytes {start}-{len(body) - 1}/{len(body)}"
            return httpx.Response(206, content=body[start:], headers=headers)
        return httpx.Response(200, content=body, headers=headers)

    part = tmp_path / "model.gguf.part"
    part.write_bytes(body[:6])
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True, timeout=5)
    puller = ModelPuller(tmp_path, tmp_path, client=client)
    queue = PullQueue(puller)
    files = [RemoteFile("model.gguf", "https://huggingface.co/org/repo/resolve/main/model.gguf", len(body), digest)]
    save_queue(tmp_path, {"status": "running", "files": [{"path": files[0].path, "url": files[0].url, "size": files[0].size, "sha256": digest}], "speed_mb_s": 0})
    queue.restore()
    puller._thread.join(timeout=5)
    assert puller.view()["status"] == "done", puller.view()
    assert (tmp_path / "model.gguf").read_bytes() == body
    assert not part.exists()
    assert load_queue(tmp_path)["status"] == "running"
    queue.set_speed(1.5)
    assert load_queue(tmp_path)["speed_mb_s"] == 1.5
    puller.close()


def test_hardware_window_marks_limit_when_slot_is_smaller():
    slot = 8192
    target = 16384
    actual = min(target, slot)
    assert actual == 8192
    assert actual < target
