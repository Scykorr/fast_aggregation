"""Логика выпуска 1.0: каталог, диагностика, слоты, графики, инструменты, лимиты."""

from __future__ import annotations

import json
from pathlib import Path

CATALOG = (
    {"id": "qwen2.5-7b-q4", "kind": "chat", "name": "qwen2.5-7b-instruct-q4_k_m.gguf", "quant": "Q4_K_M", "size_mib": 4500, "repo": "Qwen/Qwen2.5-7B-Instruct-GGUF"},
    {"id": "qwen2.5-coder-7b-q5", "kind": "coding", "name": "qwen2.5-coder-7b-instruct-q5_k_m.gguf", "quant": "Q5_K_M", "size_mib": 5200, "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"},
    {"id": "bge-m3-q8", "kind": "embedding", "name": "bge-m3-Q8_0.gguf", "quant": "Q8_0", "size_mib": 700, "repo": "gpustack/bge-m3-GGUF"},
    {"id": "bge-reranker-q8", "kind": "rerank", "name": "bge-reranker-v2-m3-Q8_0.gguf", "quant": "Q8_0", "size_mib": 650, "repo": "gpustack/bge-reranker-v2-m3-GGUF"},
)


def catalog_with_fit(usable_mib: float, saved: list[dict] | None = None) -> list[dict]:
    rows = list(saved or CATALOG)
    result = []
    for item in rows:
        size = float(item.get("size_mib") or 0)
        result.append({**item, "fits": size <= usable_mib, "need_mib": size})
    return result


def load_catalog(path: Path) -> list[dict]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except (OSError, json.JSONDecodeError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(CATALOG), ensure_ascii=False, indent=2), encoding="utf-8")
    return list(CATALOG)


def diagnose_node(probe: dict) -> dict:
    """Сводит проверки в один русский вывод и команды для чужой машины."""

    problems = []
    fixes = []
    if probe.get("ping_ok") is False:
        problems.append("адрес не отвечает на ping")
    for port, label in ((probe.get("http_port") or 47000, "HTTP"), (probe.get("rpc_port") or 50052, "RPC"), (probe.get("discovery_port") or 45221, "объявления")):
        state = (probe.get("ports") or {}).get(str(port)) or (probe.get("ports") or {}).get(label)
        if state == "timeout":
            problems.append(f"порт {label} {port} молчит, похоже на брандмауэр")
            fixes.append(f'netsh advfirewall firewall add rule name=fastagg-{label} dir=in action=allow protocol=TCP localport={port}')
        elif state == "refused":
            problems.append(f"порт {label} {port} закрыт: программа не слушает")
    if probe.get("version_mismatch"):
        problems.append("версия программы отличается от координатора")
    if probe.get("link_mbps") is not None and float(probe["link_mbps"]) < 1000:
        problems.append(f"канал {probe['link_mbps']} Мбит/с, медленнее 1 Гбит/с")
    if probe.get("service_running") is False:
        problems.append("служба fastagg не запущена")
    verdict = "Узел в порядке." if not problems else " ".join(problems)
    return {"verdict": verdict, "ok": not problems, "fixes": fixes, "local_fix": bool(probe.get("local")) and bool(fixes)}


def slot_plan(models: list[dict], usable_mib: float) -> dict:
    used = 0.0
    rows = []
    for item in models:
        need = float(item.get("need_mib") or 0)
        used += need
        rows.append({"name": item.get("name"), "node": item.get("node") or "", "need_mib": need, "fits": used <= usable_mib})
    return {"rows": rows, "used_mib": used, "usable_mib": usable_mib, "fits": used <= usable_mib}


def downsample(samples: list[dict], *, limit: int = 288) -> list[dict]:
    if len(samples) <= limit:
        return list(samples)
    step = len(samples) / limit
    return [samples[int(i * step)] for i in range(limit)]


def tool_stream(name: str, arguments: str) -> list[str]:
    """Куски потока OpenAI с вызовом инструмента."""

    first = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": name, "arguments": ""}}]}}]}
    second = {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]}}]}
    return ["data: " + json.dumps(first, ensure_ascii=False), "data: " + json.dumps(second, ensure_ascii=False), "data: [DONE]"]


def find_mmproj(model_path: str, folders: list[str]) -> str:
    model = Path(model_path)
    stem = model.stem.lower()
    candidates = []
    for folder in folders:
        root = Path(folder)
        if not root.is_dir():
            continue
        for path in root.glob("*mmproj*.gguf"):
            candidates.append(path)
    if model.parent.is_dir():
        candidates.extend(model.parent.glob("*mmproj*.gguf"))
    for path in candidates:
        if stem.split("-")[0] and stem.split("-")[0] in path.name.lower():
            return str(path)
    return str(candidates[0]) if candidates else ""


def find_loras(folders: list[str]) -> list[str]:
    found = []
    for folder in folders:
        root = Path(folder)
        if not root.is_dir():
            continue
        found.extend(str(path) for path in root.glob("*.gguf") if "lora" in path.name.lower())
        found.extend(str(path) for path in root.glob("*.lora"))
    return found


def check_limit(usage: dict, limit: dict) -> str:
    if not limit:
        return ""
    if int(usage.get("requests") or 0) >= int(limit.get("requests_per_day") or 10**9):
        return "Дневной предел запросов исчерпан"
    if int(usage.get("tokens") or 0) >= int(limit.get("tokens_per_day") or 10**9):
        return "Дневной предел токенов исчерпан"
    return ""


def telegram_status(enabled: bool, online: bool, error: str = "") -> dict:
    if not enabled:
        return {"ok": True, "detail": "Бот выключен"}
    if not online:
        return {"ok": False, "detail": "Нет интернета, бот молчит"}
    if error:
        return {"ok": False, "detail": error}
    return {"ok": True, "detail": "Бот включён"}


def wizard_commands(host: str, http_port: int = 47000, rpc_port: int = 50052) -> list[str]:
    return [
        f"ping -n 1 {host}",
        f"powershell -Command \"Test-NetConnection {host} -Port {http_port}\"",
        f'netsh advfirewall firewall add rule name=fastagg-node dir=in action=allow protocol=TCP localport={http_port}',
        f'netsh advfirewall firewall add rule name=fastagg-rpc dir=in action=allow protocol=TCP localport={rpc_port}',
    ]
