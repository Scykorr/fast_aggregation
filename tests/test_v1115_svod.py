"""1.1.15: Svod-250M — slot_save_path, пустой стрим, малый n_ctx, авторазвёртывание."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.autodeploy import (
    default_sampling_for_ctx,
    empty_generation_error,
    is_compact_model,
    suggest_deploy,
    trim_messages_for_ctx,
)
from fast_aggregation.cluster.slotsave import resolve_slot_save_path
from fast_aggregation.cluster.streamguard import (
    chunk_signals,
    should_emit_empty_error,
    sse_error_bytes,
)
from fast_aggregation.models import PlannedDevice, PlacementPlan
from fast_aggregation.runtime.commands import llama_server_argv


def test_slot_save_path_always_follows_current_model(tmp_path: Path):
    data = tmp_path / "data"
    old = data / "kv" / "Qwen3.5-2B-Q4_K_M"
    old.mkdir(parents=True)
    new_model = "/models/Svod-250M-MoE-SFT-Q8_0.gguf"
    resolved = resolve_slot_save_path(data, new_model, str(old))
    assert resolved == str(data / "kv" / "Svod-250M-MoE-SFT-Q8_0")
    assert resolve_slot_save_path(data, new_model, None) == str(data / "kv" / "Svod-250M-MoE-SFT-Q8_0")
    assert resolve_slot_save_path(data, new_model, "") == str(data / "kv" / "Svod-250M-MoE-SFT-Q8_0")
    assert resolve_slot_save_path(data, new_model, "kv/Qwen3.5-2B-Q4_K_M") == str(
        data / "kv" / "Svod-250M-MoE-SFT-Q8_0"
    )
    custom = tmp_path / "custom-slots"
    assert resolve_slot_save_path(data, new_model, str(custom)) == str(custom)


def test_empty_or_aborted_stream_emits_error_and_message():
    assert "n_decoded" in empty_generation_error()
    empty = b""
    assert chunk_signals(empty) == (False, False)
    done_only = b"data: [DONE]\n\n"
    assert chunk_signals(done_only) == (False, True)
    token = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
    assert chunk_signals(token)[0] is True
    assert should_emit_empty_error(
        got_bytes=0,
        saw_content=False,
        saw_done=False,
        status_code=200,
        chat_path=True,
    )
    assert should_emit_empty_error(
        got_bytes=12,
        saw_content=False,
        saw_done=True,
        status_code=200,
        chat_path=True,
    )
    assert not should_emit_empty_error(
        got_bytes=20,
        saw_content=True,
        saw_done=False,
        status_code=200,
        chat_path=True,
    )
    payload = sse_error_bytes(empty_generation_error("rpc-server disconnect"))
    assert b"empty_response" in payload
    assert b"[DONE]" in payload
    assert b"rpc-server" in payload


def test_small_ctx_trims_heavy_system_and_uses_balanced():
    heavy = "x" * 900
    messages = [
        {"role": "system", "content": heavy},
        {"role": "user", "content": "привет"},
    ]
    trimmed = trim_messages_for_ctx(messages, 1024)
    assert all(item.get("role") != "system" for item in trimmed)
    assert trimmed[-1]["content"] == "привет"
    sampling = default_sampling_for_ctx(1024)
    assert sampling["temperature"] == 0.5
    assert sampling["top_p"] == 0.9
    assert sampling["repeat_penalty"] == 1.04
    assert default_sampling_for_ctx(8192) == {}


def test_autodeploy_svod_266mb_vs_14b():
    small = suggest_deploy(
        "Svod-250M-MoE-SFT-Q8_0.gguf",
        size_bytes=266 * 1024 * 1024,
        context_length=1024,
        architecture="svod-moe",
        available_vram_mb=0,
        ram_available_mb=16000,
    )
    assert is_compact_model("Svod-250M-MoE-SFT-Q8_0.gguf", size_bytes=266 * 1024 * 1024)
    assert small["mode"] == "local_cpu"
    assert small["use_rpc"] is False
    assert small["cache_type"] == "f16"
    assert small["flash_attn"] is False
    assert small["ctx_size"] == 1024
    assert small["sampling_preset"] == "balanced"
    assert "CPU без RPC" in small["status"]
    assert "1024" in small["status"]
    assert "Balanced" in small["status"]

    large = suggest_deploy(
        "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        size_bytes=9 * 1024 * 1024 * 1024,
        context_length=32768,
        architecture="qwen2",
        available_vram_mb=22000,
        max_vram_gb=20,
    )
    assert large["mode"] == "gpu_rpc"
    assert large["use_rpc"] is True
    assert large["ctx_size"] <= 32768
    assert large["cache_type"] in {"f16", "q8_0", "q4_0"}
    assert "GPU + RPC" in large["status"]
    assert str(large["ctx_size"]) in large["status"]


def test_llama_server_argv_local_cpu_skips_rpc_and_flash_attn():
    plan = PlacementPlan(
        devices=[
            PlannedDevice(
                node_id="local",
                node_name="local",
                host="127.0.0.1",
                rpc_port=50052,
                http_port=47000,
                device_index=0,
                backend="cpu",
                name="ОЗУ",
                kind="cpu",
                memory_mb=16000,
                share=1.0,
            )
        ]
    )
    argv = llama_server_argv(
        Path("llama-server"),
        plan,
        model_path="Svod-250M-MoE-SFT-Q8_0.gguf",
        hf_repo=None,
        port=18080,
        ctx_size=1024,
        cache_type="f16",
        use_rpc=False,
        flash_attn=False,
        gpu_layers="0",
        slot_save_path="/data/kv/Svod-250M-MoE-SFT-Q8_0",
    )
    assert "--rpc" not in argv
    assert "--device" not in argv
    assert "--flash-attn" not in argv
    assert argv[argv.index("--gpu-layers") + 1] == "0"
    assert argv[argv.index("--cache-type-k") + 1] == "f16"
    assert argv[argv.index("--slot-save-path") + 1].endswith("Svod-250M-MoE-SFT-Q8_0")
    assert argv[argv.index("--ctx-size") + 1] == "1024"
