"""Аргументы ggml-rpc-server и llama-server.

`--rpc` обязан идти раньше `--device`: иначе llama.cpp ещё не знает
имён RPC0, RPC1 и отвергает список устройств.
"""

from __future__ import annotations

import re
from pathlib import Path

from fast_aggregation.models import PlacementPlan


def rpc_server_argv(
    binary: Path,
    *,
    host: str = "0.0.0.0",
    port: int,
    threads: int | None = None,
    cache: bool = True,
    mem_mb: int | None = None,
) -> list[str]:
    argv = [str(binary), "--host", host, "--port", str(port)]
    if threads is not None and threads > 0:
        argv.extend(["--threads", str(threads)])
    if mem_mb is not None and int(mem_mb) > 0:
        argv.extend(["--mem", str(int(mem_mb))])
    if cache:
        argv.append("--cache")
    return argv


def rpc_supports_mem(help_text: str) -> bool:
    return "--mem" in flags_in_help(help_text)


def plan_rpc_endpoints(plan: PlacementPlan, *, local_node_id: str | None = None, local_rpc_host: str = "127.0.0.1") -> list[str]:
    endpoints: list[str] = []
    for device in plan.devices:
        host_for_device = device.host
        if local_node_id and device.node_id == local_node_id:
            host_for_device = local_rpc_host or "127.0.0.1"
        endpoint = f"{host_for_device}:{device.rpc_port}"
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    return endpoints


def flags_in_help(text: str) -> set[str]:
    return set(re.findall(r"--[a-z0-9][a-z0-9-]*", text or ""))


def filter_argv_by_help(argv: list[str], help_text: str) -> list[str]:
    """Убирает флаги, которых нет в `llama-server --help` этой сборки."""

    known = flags_in_help(help_text)
    if not known:
        return list(argv)
    aliases = {"-ot": "--override-tensor", "--override-tensor": "--override-tensor"}
    cleaned: list[str] = []
    index = 1 if argv else 0
    if argv:
        cleaned.append(argv[0])
    while index < len(argv):
        token = argv[index]
        if token.startswith("-"):
            long = aliases.get(token, token if token.startswith("--") else "")
            if token == "-ot" and "-ot" in (help_text or ""):
                long = "-ot"
            if long and long not in known and token not in known:
                if index + 1 < len(argv) and not argv[index + 1].startswith("-"):
                    index += 2
                    continue
                index += 1
                continue
        cleaned.append(token)
        index += 1
    return cleaned


def llama_server_argv(
    binary: Path,
    plan: PlacementPlan,
    *,
    model_path: str | None,
    hf_repo: str | None,
    host: str = "127.0.0.1",
    port: int,
    ctx_size: int | None = None,
    parallel: int = 1,
    gpu_layers: str = "all",
    local_node_id: str | None = None,
    local_rpc_host: str = "127.0.0.1",
    cache_type: str = "f16",
    cache_reuse: int = 256,
    slot_save_path: str | None = None,
    draft_path: str | None = None,
    draft_max: int = 8,
    lora_path: str | None = None,
    lora_scale: float | None = None,
    loras: list | None = None,
    mmproj_path: str | None = None,
    enable_jinja: bool = False,
    override_tensors: list[str] | None = None,
    use_rpc: bool = True,
    flash_attn: bool | None = None,
) -> list[str]:
    if not model_path and not hf_repo:
        raise ValueError("Нужен путь к GGUF или репозиторий Hugging Face")
    endpoints = plan_rpc_endpoints(plan, local_node_id=local_node_id, local_rpc_host=local_rpc_host)
    argv = [
        str(binary),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if model_path:
        argv.extend(["--model", model_path])
    else:
        argv.extend(["--hf-repo", hf_repo or ""])
    if ctx_size and ctx_size > 0:
        argv.extend(["--ctx-size", str(ctx_size)])
    if parallel and parallel > 0:
        argv.extend(["--parallel", str(parallel)])
    if use_rpc and endpoints:
        argv.extend(
            [
                "--rpc",
                ",".join(endpoints),
                "--split-mode",
                "layer",
                "--gpu-layers",
                str(gpu_layers),
                "--device",
                ",".join(plan.device_flags),
                "--tensor-split",
                ",".join(str(value) for value in plan.tensor_split),
            ]
        )
    else:
        # Локальный CPU/GPU без RPC: мелкие модели не гоняем через rpc-server.
        argv.extend(["--gpu-layers", str(gpu_layers)])
    kind = (cache_type or "f16").strip().lower()
    if kind not in {"f16", "q8_0", "q4_0"}:
        kind = "f16"
    argv.extend(["--cache-type-k", kind, "--cache-type-v", kind])
    want_flash = flash_attn if flash_attn is not None else (kind in {"q8_0", "q4_0"} and bool(use_rpc and endpoints))
    if want_flash:
        argv.extend(["--flash-attn", "on"])
    if cache_reuse and cache_reuse > 0:
        argv.extend(["--cache-reuse", str(int(cache_reuse))])
    if slot_save_path:
        argv.extend(["--slot-save-path", slot_save_path])
    if draft_path:
        argv.extend(["--model-draft", draft_path, "--draft-max", str(max(1, int(draft_max or 8)))])
    chosen = list(loras or [])
    if lora_path and not chosen:
        chosen = [{"path": lora_path, "scale": 1 if lora_scale is None else lora_scale}]
    usable = [item for item in chosen if str((item or {}).get("path") or "")]
    if len(usable) == 1:
        path = str(usable[0].get("path"))
        argv.extend(["--lora", path])
        scale = usable[0].get("scale")
        if scale is not None:
            argv.extend(["--lora-scale", str(scale)])
    else:
        for item in usable:
            argv.extend(["--lora-scaled", str(item.get("path")), str(item.get("scale") if item.get("scale") is not None else 1)])
    if mmproj_path:
        argv.extend(["--mmproj", mmproj_path])
    if enable_jinja:
        argv.append("--jinja")
    for rule in override_tensors or []:
        if rule:
            argv.extend(["-ot", rule])
    return argv


def preview_command(argv: list[str]) -> str:
    return " ".join(_quote(part) for part in argv)


def _quote(part: str) -> str:
    if part == "":
        return '""'
    if any(char.isspace() for char in part) or '"' in part:
        return '"' + part.replace('"', '\\"') + '"'
    return part
