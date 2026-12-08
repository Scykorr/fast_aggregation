"""Выпуск 1.1: MoE, разрез по памяти, коллекции, Ollama, речь картинок и режим ночи.

Слабый узел получает маленькую долю или отказ по-русски. Кластер из-за него не останавливается.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from fast_aggregation.errors import FastAggError


EXPERT_PATTERN = r"blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight"
_BUFFER_TOKEN = re.compile(r"CPU|CUDA\d+|RPC\d+\[[^\]]+\]")


def detect_moe(name: str, metadata: dict | None = None) -> bool:
    """Только заголовок GGUF. Имя файла само по себе MoE не включает."""

    meta = metadata or {}
    try:
        return int(meta.get("expert_count") or 0) > 0
    except (TypeError, ValueError):
        return False


def parse_buffer_types(text: str) -> list[str]:
    """Строка llama-server. В b12359 каждый RPC называется RPC0[адрес:порт], не RPC1."""

    match = re.search(r"Available buffer types:\s*(.+)", text or "", re.IGNORECASE)
    chunk = match.group(1) if match else ""
    found: list[str] = []
    for token in _BUFFER_TOKEN.findall(chunk):
        if token not in found:
            found.append(token)
    return found


_BARE_BUFFER = re.compile(r"^(?:RPC|CUDA)\d+$")
_FULL_BUFFER = re.compile(r"^(?:CPU|CUDA\d+|RPC\d+\[[^\]]+\])$")


def rpc_buffer_names(endpoints: list[str]) -> list[str]:
    """Имена как у llama b12359: у каждого адреса свой RPC0[адрес:порт]."""

    names = ["CPU"]
    for endpoint in endpoints:
        if not endpoint:
            continue
        token = f"RPC0[{endpoint}]"
        if token not in names:
            names.append(token)
    return names


def sanitize_override_tensors(rules: list[str] | None, buffers: list[str] | None = None) -> list[str]:
    """Убирает голое RPC0/CUDA0 и цели, которых нет среди буферов llama-server."""

    known = [item for item in (buffers or []) if item]
    kept: list[str] = []
    for rule in rules or []:
        text = str(rule or "").strip()
        if "=" not in text:
            continue
        pattern, target = text.rsplit("=", 1)
        target = target.strip()
        if not pattern.strip() or _BARE_BUFFER.match(target) or not _FULL_BUFFER.match(target):
            continue
        if known and target not in known:
            continue
        kept.append(f"{pattern.strip()}={target}")
    return kept


def moe_override(
    plan,
    enabled: bool,
    detected: bool,
    buffers: list[str] | None = None,
    offload_pattern: str | None = None,
) -> list[str]:
    """Цель -ot — CPU, реальное имя буфера. Пустой шаблон значит, что снимать нечего."""

    if not enabled or not detected:
        return []
    names = list(buffers or [])
    if not names and plan is not None:
        from fast_aggregation.runtime.commands import plan_rpc_endpoints

        names = rpc_buffer_names(plan_rpc_endpoints(plan))
    if "CPU" not in names:
        return []
    if offload_pattern is not None:
        if not offload_pattern:
            return []
        return [f"{offload_pattern}=CPU"]
    rpc = [item for item in names if item.startswith("RPC")]
    if not rpc:
        return []
    return [f"{EXPERT_PATTERN}=CPU"]


def ot_argument_error(text: str) -> bool:
    low = (text or "").lower()
    return "unknown buffer type" in low or 'argument "-ot"' in low or "argument '-ot'" in low or "error while handling argument \"-ot\"" in low


def restore_should_give_up(message: str, *, ot_retried: bool) -> bool:
    """Сдаваться только на повторной ошибке -ot и на отсутствующем файле модели."""

    text = message or ""
    low = text.lower()
    if ot_argument_error(text) and ot_retried:
        return True
    if "файл модели не найден" in low:
        return True
    if "укажите либо путь к gguf" in low:
        return True
    return False


def generation_factor(gpu_name: str) -> float:
    text = (gpu_name or "").lower()
    if any(token in text for token in ("5090", "5080", "5070", "5060")):
        return 1.0
    if any(token in text for token in ("4090", "4080", "4070", "4060")):
        return 0.85
    if any(token in text for token in ("3090", "3080", "3070", "3060", "3050")):
        return 0.62
    if any(token in text for token in ("2080", "2070", "2060", "1660")):
        return 0.45
    return 1.0


def tune_split(devices: list[dict], *, samples: list[dict] | None = None) -> dict:
    """Доли по свободной VRAM и поколению. Короткий замер может сдвинуть долю."""

    rows = []
    for device in devices:
        memory = int(device.get("memory_mb") or 0)
        if memory <= 0 or device.get("kind") == "cpu":
            continue
        factor = generation_factor(str(device.get("name") or ""))
        rows.append({**device, "weight": max(1, int(memory * factor))})
    if samples:
        by_name = {str(item.get("name") or ""): float(item.get("tps") or 0) for item in samples}
        for row in rows:
            speed = by_name.get(str(row.get("node_name") or row.get("name") or ""))
            if speed and speed > 0:
                row["weight"] = max(1, int(row["weight"] * min(1.4, max(0.4, speed / 20))))
    total = sum(row["weight"] for row in rows) or 1
    for row in rows:
        row["share"] = round(row["weight"] / total, 4)
    notes = []
    for row in rows:
        if int(row.get("memory_mb") or 0) < 6000:
            notes.append(
                f"{row.get('node_name') or row.get('name')}: слабая карта, доля разреза {row['share']:.0%}. Большая модель на неё целиком не ставится."
            )
    if not rows:
        notes.append("Видеокарт для разреза нет. Модель остаётся на CPU координатора, слабые узлы не держат слои.")
    return {"weights": [row["weight"] for row in rows], "rows": rows, "notes": notes}


def apply_tuned_weights(plan, samples: list[dict] | None = None) -> list[str]:
    devices = [
        {
            "name": device.name,
            "node_name": device.node_name,
            "memory_mb": device.memory_mb,
            "kind": device.kind,
        }
        for device in plan.devices
    ]
    tuned = tune_split(devices, samples=samples)
    weights = tuned["weights"]
    gpu_devices = [device for device in plan.devices if device.kind != "cpu" and device.memory_mb > 0]
    for device, weight in zip(gpu_devices, weights):
        device.weight = weight
        device.share = weight / (sum(weights) or 1)
    return tuned["notes"]


def moe_note(rules: list[str], detected: bool) -> str:
    if not detected:
        return ""
    if not rules:
        return "MoE найден, выгрузка экспертов выключена."
    where = rules[0].rsplit("=", 1)[-1]
    if where == "CPU":
        return "Эксперты MoE уходят на CPU, чтобы слабая карта не остановила кластер."
    return f"Эксперты MoE уходят на {where}. Внимание остаётся на более сильной карте."


def cuda_for_node(os_name: str, arch: str, driver: str | None, gpu_name: str = "") -> dict:
    system = (os_name or "").lower()
    machine = arch.lower()
    if machine in {"amd64", "x86_64"}:
        machine = "x64"
    if system.startswith("win"):
        from fast_aggregation.runtime.cuda_select import select_windows_cuda_build

        choice = select_windows_cuda_build("auto", driver)
        reason = choice.reason
        if any(token in (gpu_name or "") for token in ("5060", "5070", "5080", "5090")) and choice.build != "13.5":
            reason += " Карта поколения 50 хочет CUDA 13.5. Пока драйвер старше, узел берёт 12.4 и не блокирует остальные."
        return {"build": choice.build, "reason": reason}
    if "linux" in system:
        build = "13.5" if machine == "arm64" else "12.8"
        return {
            "build": build,
            "reason": f"Linux {machine}: в закреплённом релизе CUDA {build}. Сборка выбирается на этом узле отдельно от Windows.",
        }
    return {"build": "", "reason": "Для этой ОС отдельная CUDA-сборка llama.cpp не выбирается. Узел остаётся на CPU или Vulkan."}


def choose_parallel(free_mb: int, ctx: int, waiting: int = 0) -> dict:
    room = int(free_mb or 0)
    if room < 6000:
        slots, each = 1, min(int(ctx or 2048), 2048)
        detail = "На слабой карте один слот и короткий контекст, чтобы запрос не завис."
    elif room < 12000:
        slots, each = 2, min(int(ctx or 4096), 4096)
        detail = "Два слота: памяти хватает на пару диалогов."
    else:
        slots, each = 4, int(ctx or 8192)
        detail = "Четыре слота по свободной памяти сильной карты."
    if waiting > 2 and slots > 1:
        slots -= 1
        detail += " Очередь длинная, один слот убран."
    return {"parallel": slots, "ctx": each, "detail": detail}


def choose_cache_reuse(free_mb: int) -> int:
    if int(free_mb or 0) < 6000:
        return 64
    return 256


def can_overlap(devices: list, need_mb: float | None) -> bool:
    memories = sorted((int(getattr(device, "memory_mb", 0) or 0) for device in devices), reverse=True)
    need = float(need_mb or 0)
    if not memories or need <= 0:
        return False
    if memories[0] >= need * 2:
        return True
    return len(memories) > 1 and memories[0] >= need and memories[1] >= need


def schema_to_gbnf(schema: dict) -> str:
    """Полная JSON Schema в GBNF: вложенность, массивы, enum, anyOf/oneOf, null."""

    rules: list[str] = ['ws ::= [ \\t\\n]*']
    counter = {"n": 0}
    root = schema if isinstance(schema, dict) else {}

    def fresh(prefix: str) -> str:
        counter["n"] += 1
        return f"{prefix}{counter['n']}"

    def resolve(node: dict) -> dict:
        if not isinstance(node, dict):
            return {"type": "string"}
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            current: object = root
            for part in ref[2:].split("/"):
                if not isinstance(current, dict):
                    return {"type": "string"}
                current = current.get(part, {})
            return resolve(current if isinstance(current, dict) else {})
        return node

    def add(body: str) -> str:
        name = fresh("r")
        rules.append(f"{name} ::= {body}")
        return name

    def json_string(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    def value_rule(node: dict) -> str:
        node = resolve(node)
        if "anyOf" in node or "oneOf" in node:
            options = node.get("anyOf") or node.get("oneOf") or []
            alts = [value_rule(item if isinstance(item, dict) else {"type": "string"}) for item in options]
            return add(" | ".join(alts) or "null")
        if "enum" in node:
            parts = []
            for item in node.get("enum") or []:
                if isinstance(item, bool):
                    parts.append("true" if item else "false")
                elif item is None:
                    parts.append("null")
                elif isinstance(item, (int, float)):
                    parts.append(str(item))
                else:
                    parts.append(json_string(str(item)))
            return add(" | ".join(parts) or '""')
        types = node.get("type") or "string"
        if isinstance(types, list):
            alts = []
            for kind in types:
                if kind == "null":
                    alts.append(add("null"))
                else:
                    alts.append(value_rule({**{k: v for k, v in node.items() if k != "type"}, "type": kind}))
            return add(" | ".join(alts) or "null")
        if types == "object" or "properties" in node:
            return object_rule(node)
        if types == "array":
            item = value_rule(node.get("items") if isinstance(node.get("items"), dict) else {"type": "string"})
            return add(f'"[" ws "]" | "[" ws {item} (ws "," ws {item})* ws "]"')
        if types == "boolean":
            return add("true | false")
        if types == "integer":
            return add('"-"? [0-9]+')
        if types == "number":
            return add('"-"? [0-9]+ ("." [0-9]+)?')
        if types == "null":
            return add("null")
        return add('"\\"" [^"\\\\]* "\\""')

    def object_rule(node: dict) -> str:
        props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        required = {str(item) for item in (node.get("required") or [])}
        required_rules = []
        optional_rules = []
        for key, spec in props.items():
            value = value_rule(spec if isinstance(spec, dict) else {"type": "string"})
            pair = add(f'{json_string(str(key))} ws ":" ws {value}')
            if key in required or not required and not node.get("required"):
                # Пустой required значит поля необязательны, если ключ required задан и пуст.
                if node.get("required") is not None and key not in required:
                    optional_rules.append(pair)
                else:
                    required_rules.append(pair)
            else:
                optional_rules.append(pair)
        if not required_rules and not optional_rules:
            return add('"{" ws "}"')
        chunks = []
        if required_rules:
            chunks.append(" ws " + " (ws \",\" ws ".join(required_rules) + ") ")
            # fix join: first required then commas
            body = required_rules[0]
            for extra in required_rules[1:]:
                body += f' ws "," ws {extra}'
            chunks = [body]
        else:
            chunks = []
        name = fresh("obj")
        if chunks:
            sequence = chunks[0]
            for extra in optional_rules:
                sequence += f' (ws "," ws {extra})?'
            rules.append(f'{name} ::= "{{" ws {sequence} ws "}}"')
        else:
            sequence = optional_rules[0]
            for extra in optional_rules[1:]:
                sequence = f'{sequence} (ws "," ws {extra})?'
            rules.append(f'{name} ::= "{{" ws "}}" | "{{" ws {sequence} ws "}}"')
        return name

    if not root:
        rules.append('root ::= "{" ws "}"')
    else:
        top = value_rule(root)
        rules.append(f"root ::= {top}")
    return "\n".join(rules)


def prefix_key(messages: list) -> str:
    chunks = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") != "system":
            break
        chunks.append(str(message.get("content") or ""))
    return "\n".join(chunks)


def apply_prefix_cache(payload: dict, previous: str) -> tuple[dict, str]:
    messages = payload.get("messages") if isinstance(payload, dict) else None
    key = prefix_key(messages or [])
    if key and key == previous:
        payload = dict(payload)
        payload["cache_prompt"] = True
    return payload, key or previous


def link_advice(mbps: float | None, *, split: bool) -> str:
    if mbps is None:
        return "Скорость ещё не измерена."
    if mbps < 100:
        return f"Канал {mbps:.0f} Мбит/с слишком медленный для разреза. Оставьте модель на одной карте, этот узел не должен тормозить остальных."
    if split and mbps < 1000:
        return f"Канал {mbps:.0f} Мбит/с медленнее 1 Гбит/с. Разрез будет долгим, доля этого узла уже ограничена."
    return f"Канал {mbps:.0f} Мбит/с подходит для разреза."


def in_night(now: time.struct_time, start: str, end: str) -> bool:
    def minutes(text: str) -> int | None:
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", (text or "").strip())
        if not match:
            return None
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour > 23 or minute > 59:
            return None
        return hour * 60 + minute

    begin = minutes(start)
    finish = minutes(end)
    if begin is None or finish is None or begin == finish:
        return False
    current = now.tm_hour * 60 + now.tm_min
    if begin < finish:
        return begin <= current < finish
    return current >= begin or current < finish


def audit_record(kind: str, detail: str, actor: str = "") -> dict:
    return {"t": time.time(), "kind": kind, "detail": detail[:500], "actor": actor[:80]}


def filter_audit(rows: list[dict], kind: str = "", text: str = "") -> list[dict]:
    wanted = (kind or "").strip()
    needle = (text or "").strip().lower()
    found = []
    for row in rows:
        if wanted and row.get("kind") != wanted:
            continue
        blob = f"{row.get('detail') or ''} {row.get('actor') or ''}".lower()
        if needle and needle not in blob:
            continue
        found.append(row)
    return found


def linux_unit(prefix: str, data_dir: str) -> str:
    return (
        "[Unit]\n"
        "Description=fastagg node\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={prefix}/fastagg node --data-dir {data_dir}\n"
        "Restart=on-failure\n"
        "\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def install_linux_bundle(archive: Path, prefix: Path, data_dir: Path, runner=None) -> dict:
    import tarfile

    prefix.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as packed:
            packed.extractall(prefix, filter="data")
    elif archive.is_file():
        target = prefix / archive.name
        target.write_bytes(archive.read_bytes())
    unit = linux_unit(str(prefix), str(data_dir))
    unit_path = prefix / "fastagg-node.service"
    unit_path.write_text(unit, encoding="utf-8")
    if runner is not None:
        runner(["systemctl", "enable", "--now", "fastagg-node"])
    return {"prefix": str(prefix), "unit": str(unit_path), "detail": "Узел Linux записан. Служба systemd подхватывает его в тот же кластер."}


TESSERACT_SETUP_URL = (
    "https://github.com/UB-Mannheim/tesseract/releases/download/v5.4.0.20240606/"
    "tesseract-ocr-w64-setup-5.4.0.20240606.exe"
)
TESSDATA_URLS = {
    "eng": "https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata",
    "rus": "https://github.com/tesseract-ocr/tessdata_fast/raw/main/rus.traineddata",
}


def _find_tesseract(folder: Path, target: Path) -> Path | None:
    roots = [target, folder, Path(r"C:\Program Files\Tesseract-OCR"), Path(r"C:\Program Files (x86)\Tesseract-OCR")]
    for root in roots:
        if not root.exists():
            continue
        found = next(root.rglob("tesseract.exe"), None)
        if found is not None and found.is_file():
            return found
    return None


def install_tesseract(folder: Path, *, opener=None, runner=None) -> dict:
    """Тихая распаковка Tesseract в папку данных и языки rus+eng. Установщик пользователю не показывается."""

    from fast_aggregation.cluster.fetchfile import download_resume

    folder.mkdir(parents=True, exist_ok=True)
    setup = folder / "tesseract-setup.exe"
    download_resume(TESSERACT_SETUP_URL, setup, opener=opener)
    target = folder / "app"
    command = [str(setup), "/S", f"/D={target}"]
    code = 0
    if runner is not None:
        runner(command)
    elif __import__("os").name == "nt":
        import subprocess

        # NSIS читает /D= из сырой командной строки и не понимает кавычки вокруг пути.
        completed = subprocess.run(f'"{setup}" /S /D={target}', check=False, timeout=180, shell=True)
        code = completed.returncode
    exe = _find_tesseract(folder, target)
    if exe is None and __import__("os").name == "nt" and runner is None:
        raise FastAggError(
            f"Tesseract не распаковался (код {code}, файл {setup.stat().st_size} байт). Повторите скачивание."
        )
    if exe is not None and target not in exe.parents and exe.parent != target:
        import shutil

        staged = folder / "app"
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)
        shutil.copytree(exe.parent, staged)
        exe = staged / "tesseract.exe"
    tess = (exe.parent / "tessdata") if exe is not None else (target / "tessdata")
    tess.mkdir(parents=True, exist_ok=True)
    for name, url in TESSDATA_URLS.items():
        download_resume(url, tess / f"{name}.traineddata", opener=opener)
    if exe is None:
        raise FastAggError("Tesseract распаковался без tesseract.exe. Повторите скачивание.")
    return {"exe": str(exe), "tessdata": str(tess), "detail": "Tesseract и языки rus+eng лежат в папке данных."}


def ocr_text(image: bytes, *, lang: str = "rus+eng", runner=None, binary: Path | None = None) -> str:
    if runner is not None:
        return str(runner(image, lang))
    if binary is None or not binary.is_file():
        raise FastAggError("Нет Tesseract. Нажмите «Скачать распознавание текста» на странице администратора.")
    import subprocess
    import tempfile

    folder = Path(tempfile.mkdtemp(prefix="fa-ocr-"))
    src = folder / "page.png"
    src.write_bytes(image)
    try:
        tess = binary.parent / "tessdata"
        if not tess.is_dir():
            found = list(binary.parent.rglob("tessdata"))
            tess = found[0] if found else binary.parent / "tessdata"
        env = dict(__import__("os").environ)
        if tess.is_dir():
            env["TESSDATA_PREFIX"] = str(tess)
        completed = subprocess.run(
            [str(binary), str(src), "stdout", "-l", lang if lang in {"rus+eng", "rus", "eng"} else "rus+eng"],
            check=False,
            capture_output=True,
            timeout=120,
            env=env,
        )
    except Exception as exc:
        raise FastAggError(f"Распознавание текста не запустилось: {exc}") from exc
    text = (completed.stdout or b"").decode("utf-8", errors="replace").strip()
    if completed.returncode != 0 and not text:
        raise FastAggError((completed.stderr or b"").decode("utf-8", errors="replace").strip() or "Tesseract не вернул текст")
    return text


def load_json(path: Path, fallback):
    if not path.is_file():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def append_audit(data_dir: Path, kind: str, detail: str, actor: str = "") -> None:
    path = data_dir / "audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(audit_record(kind, detail, actor), ensure_ascii=False) + "\n")


def read_audit(data_dir: Path, kind: str = "", text: str = "") -> list[dict]:
    path = data_dir / "audit.jsonl"
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    return filter_audit(rows, kind, text)


def power_settings(data_dir: Path) -> dict:
    data = load_json(data_dir / "power.json", {})
    if not isinstance(data, dict):
        data = {}
    return {
        "idle_minutes": int(data.get("idle_minutes") or 0),
        "power_limit_w": int(data.get("power_limit_w") or 0),
        "night_from": str(data.get("night_from") or ""),
        "night_to": str(data.get("night_to") or ""),
    }


def save_power_settings(data_dir: Path, payload: dict) -> dict:
    current = power_settings(data_dir)
    for key in ("idle_minutes", "power_limit_w"):
        if key in payload:
            current[key] = int(payload.get(key) or 0)
    for key in ("night_from", "night_to"):
        if key in payload:
            current[key] = str(payload.get(key) or "")
    (data_dir / "power.json").write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def tick_idle(service, now: float | None = None) -> str:
    settings = power_settings(service.data_dir)
    moment = time.localtime(now if now is not None else time.time())
    stamp = now if now is not None else time.time()
    night = in_night(moment, settings["night_from"], settings["night_to"])
    last = getattr(service, "_last_request", None)
    if last is None:
        last = stamp
    idle_for = stamp - float(last)
    should = night or (settings["idle_minutes"] > 0 and idle_for >= settings["idle_minutes"] * 60 and service.phase == "running")
    if should and service.phase == "running" and service._launch:
        service._idle_hold = dict(service._launch)
        service.stop_cluster(keep_launch=True)
        service._launch = dict(service._idle_hold)
        reason = "Ночной режим выгрузил модель." if night else f"Простой дольше {settings['idle_minutes']} мин, модель выгружена."
        append_audit(service.data_dir, "model", reason)
        return reason
    if settings["power_limit_w"] > 0:
        hook = getattr(service, "_power_limit", None)
        gpus = []
        try:
            for node in service.listed_nodes():
                for gpu in ((node.get("resources") or {}).get("gpus") or []):
                    if int(gpu.get("vram_free_mb") or gpu.get("vram_total_mb") or 0) > 0:
                        gpus.append(gpu)
        except Exception:
            gpus = []
        if not gpus:
            return "Лимит питания пропущен: нет видеокарты, кластер работает дальше."
        method = getattr(getattr(service, "client", None), "set_power_limit", None)
        if method is not None:
            for node in service.listed_nodes():
                if not node.get("host"):
                    continue
                try:
                    method(node["host"], int(node.get("http_port") or 0), settings["power_limit_w"])
                except Exception:
                    continue
        if hook is not None:
            hook(settings["power_limit_w"])
            return f"Лимит питания {settings['power_limit_w']} Вт."
        return apply_power_limit(settings["power_limit_w"])
    return ""


def apply_power_limit(watts: int) -> str:
    import shutil
    import subprocess

    binary = shutil.which("nvidia-smi")
    if not binary:
        return "Лимит питания записан. На этой машине нет nvidia-smi, видеокарта не задета."
    try:
        completed = subprocess.run([binary, "-pl", str(int(watts))], capture_output=True, text=True, timeout=15)
    except Exception as exc:
        return f"Лимит питания не применён: {exc}"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").lower()
        if any(word in detail for word in ("denied", "access", "privilege", "administrator", "permission", "недостаточно", "отказано")):
            return "Лимит питания не применён: нет прав администратора. Кластер работает дальше."
        text = (completed.stderr or completed.stdout or "nvidia-smi не принял лимит").strip()
        return f"Лимит питания не применён: {text}"
    return f"Лимит питания {int(watts)} Вт."


def collections_path(service) -> Path:
    return service.data_dir / "collections.json"


def list_collections(service) -> list[dict]:
    data = load_json(collections_path(service), {})
    if not isinstance(data, dict):
        return []
    return [{"name": name, "files": len(item.get("docs") or [])} for name, item in data.items()]


def save_collection_docs(service, name: str, docs: list) -> dict:
    clean = (name or "").strip()
    if not clean:
        raise FastAggError("Нужно имя коллекции")
    data = load_json(collections_path(service), {})
    if not isinstance(data, dict):
        data = {}
    data[clean] = {"docs": docs}
    collections_path(service).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {"name": clean, "files": len(docs)}


def collection_docs(service, name: str) -> list:
    data = load_json(collections_path(service), {})
    item = data.get(name) if isinstance(data, dict) else None
    if not isinstance(item, dict):
        return []
    return list(item.get("docs") or [])
