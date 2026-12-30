"""Разбор вывода nvidia-smi, Win32, vulkaninfo и sysfs.

Функции чистые: тесты подставляют зафиксированный текст и не зависят
от наличия GPU или Windows.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from fast_aggregation.models import GpuDevice

_VENDOR_BY_PCI = {
    "10de": "nvidia",
    "1002": "amd",
    "8086": "intel",
    "1414": "microsoft",
}

_SKIP_NAME_RE = re.compile(
    r"microsoft basic display|microsoft remote display|remote desktop|"
    r"indirect display|virtual display adapter|orayidd|parsec virtual",
    re.IGNORECASE,
)

_GPU_BLOCK_RE = re.compile(r"^GPU(\d+):\s*$", re.MULTILINE)
_DEVICE_HEAP_SPLIT = re.compile(r"(?=GPU\d+:)")


def parse_nvidia_smi(text: str) -> list[GpuDevice]:
    devices: list[GpuDevice] = []
    if not text or not text.strip():
        return devices
    sample = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = ";" if sample.count(";") > sample.count(",") else ","
    reader = csv.reader(text.splitlines(), delimiter=delimiter)
    for row in reader:
        cells = [cell.strip() for cell in row]
        if len(cells) < 2 or not cells[0] or cells[0].lower().startswith("failed"):
            continue
        name = cells[0]
        total = _to_int(cells[1]) if len(cells) > 1 else None
        free = _to_int(cells[2]) if len(cells) > 2 else None
        driver = cells[3] if len(cells) > 3 and cells[3] else None
        temperature = _to_float(cells[4]) if len(cells) > 4 else None
        utilization = _to_float(cells[5]) if len(cells) > 5 else None
        if total is None:
            continue
        devices.append(
            GpuDevice(
                name=name,
                vendor="nvidia",
                vram_total_mb=total,
                vram_free_mb=free,
                driver=driver,
                source="nvidia-smi",
                temperature_c=temperature,
                utilization=utilization,
            )
        )
    return devices


def parse_win32_video_controllers(text: str) -> list[GpuDevice]:
    """JSON от `Get-CimInstance Win32_VideoController | ConvertTo-Json`."""

    payload = _load_json_payload(text)
    if payload is None:
        return []
    if isinstance(payload, dict) and "gpus" in payload:
        payload = payload["gpus"]
    if isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        return []
    devices: list[GpuDevice] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or item.get("name") or "").strip()
        if not name or _SKIP_NAME_RE.search(name):
            continue
        pnp = str(item.get("PNPDeviceID") or item.get("PNPDeviceId") or "")
        vendor = vendor_from_pnp(pnp) or vendor_from_name(name)
        if vendor == "microsoft":
            continue
        total = win32_adapter_ram_mb(item.get("AdapterRAM"))
        driver = item.get("DriverVersion") or item.get("driver")
        devices.append(
            GpuDevice(
                name=name,
                vendor=vendor,
                vram_total_mb=total,
                vram_free_mb=None,
                driver=str(driver) if driver else None,
                source="win32",
            )
        )
    return devices


def parse_cpu_name_text(text: str) -> str | None:
    payload = _load_json_payload(text)
    if isinstance(payload, dict):
        cpu = payload.get("cpu") if "cpu" in payload else payload
        if isinstance(cpu, dict):
            name = cpu.get("Name") or cpu.get("name")
            if name:
                return str(name).strip()
        if isinstance(cpu, list) and cpu and isinstance(cpu[0], dict):
            name = cpu[0].get("Name") or cpu[0].get("name")
            if name:
                return str(name).strip()
    for line in text.splitlines():
        if ":" in line and line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    stripped = text.strip()
    return stripped or None


def parse_vulkan_summary(text: str) -> list[GpuDevice]:
    if not text or "deviceName" not in text and "GPU" not in text:
        return []
    matches = list(_GPU_BLOCK_RE.finditer(text))
    if not matches:
        return []
    devices: list[GpuDevice] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[match.end() : end]
        name = _field(block, "deviceName")
        if not name:
            continue
        vendor_id = _field(block, "vendorID") or ""
        vendor = vendor_from_hex(vendor_id) or vendor_from_name(name)
        driver = _field(block, "driverVersion") or _field(block, "driverName")
        devices.append(
            GpuDevice(
                name=name,
                vendor=vendor,
                driver=driver,
                source="vulkaninfo",
            )
        )
    return devices


def parse_vulkan_memory(text: str) -> dict[str, int]:
    """Имя устройства -> суммарный device-local heap в МиБ.

    Полный вывод vulkaninfo большой, поэтому парсер ищет куски по GPU
    и складывает кучи с флагом DEVICE_LOCAL.
    """

    if not text:
        return {}
    found: dict[str, int] = {}
    parts = _DEVICE_HEAP_SPLIT.split(text)
    for part in parts:
        name_match = re.search(r"deviceName\s*=\s*(.+)", part)
        if not name_match:
            continue
        name = name_match.group(1).strip()
        total_bytes = 0
        for heap in re.finditer(
            r"memoryHeaps\[\d+\]:\s*size\s*=\s*(\d+)\s*\([^)]*\).*?flags:(.*?)(?=memoryHeaps\[|\n\n|\Z)",
            part,
            re.IGNORECASE | re.DOTALL,
        ):
            flags = heap.group(2)
            if "DEVICE_LOCAL" not in flags.upper():
                continue
            total_bytes += int(heap.group(1))
        if total_bytes > 0:
            found[name] = max(1, total_bytes // (1024 * 1024))
    return found


def parse_macos_displays(text: str) -> list[GpuDevice]:
    payload = _load_json_payload(text)
    if not isinstance(payload, dict):
        return []
    rows = payload.get("SPDisplaysDataType") or []
    if isinstance(rows, dict):
        rows = [rows]
    devices: list[GpuDevice] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("sppci_model") or row.get("spdisplays_device-name") or "").strip()
        if not name:
            continue
        vram_text = str(row.get("_spdisplays_vram") or row.get("spdisplays_vram") or "")
        total = _parse_size_mb(vram_text)
        devices.append(
            GpuDevice(
                name=name,
                vendor=vendor_from_name(name),
                vram_total_mb=total,
                vram_free_mb=total,
                source="system_profiler",
            )
        )
    return devices


def read_linux_drm_gpus(sysfs_root: Path) -> list[GpuDevice]:
    """Читает VRAM/GTT из sysfs.

    На APU с unified memory (Strix Halo / gfx1151 и аналоги) ``mem_info_vram_total``
    часто маленький, а большой пул виден в ``mem_info_gtt_*``. Тогда в бюджет
    идёт GTT (или уже полный VRAM ≈ ОЗУ), чтобы ``--max-vram-gb`` работал без
    ручного ``--vram-mb``.
    """

    if not sysfs_root.is_dir():
        return []
    devices: list[GpuDevice] = []
    for card in sorted(sysfs_root.glob("card*")):
        device_dir = card / "device"
        total_path = device_dir / "mem_info_vram_total"
        if not total_path.is_file():
            continue
        try:
            total_bytes = int(total_path.read_text().strip() or "0")
        except (OSError, ValueError):
            continue
        if total_bytes <= 0:
            continue
        used_bytes = _read_sysfs_int(device_dir / "mem_info_vram_used")
        gtt_total = _read_sysfs_int(device_dir / "mem_info_gtt_total")
        gtt_used = _read_sysfs_int(device_dir / "mem_info_gtt_used")
        vendor = "unknown"
        vendor_path = device_dir / "vendor"
        if vendor_path.is_file():
            vendor = vendor_from_hex(vendor_path.read_text().strip()) or "unknown"
        name = card.name
        for candidate in (device_dir / "product_name", device_dir / "product"):
            if candidate.is_file():
                product = candidate.read_text(errors="replace").strip("\x00 \n")
                if product:
                    name = product
                    break
        total_mb, free_mb, source = _unified_memory_mb(
            vram_total=total_bytes,
            vram_used=used_bytes,
            gtt_total=gtt_total,
            gtt_used=gtt_used,
            vendor=vendor,
        )
        devices.append(
            GpuDevice(
                name=name,
                vendor=vendor,
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                source=source,
            )
        )
    return devices


def _read_sysfs_int(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        return int(path.read_text().strip() or "0")
    except (OSError, ValueError):
        return 0


def _unified_memory_mb(
    *,
    vram_total: int,
    vram_used: int,
    gtt_total: int,
    gtt_used: int,
    vendor: str,
) -> tuple[int, int, str]:
    vram_total_mb = max(1, int(vram_total) // (1024 * 1024))
    vram_free_mb = max(0, (int(vram_total) - int(vram_used)) // (1024 * 1024))
    gtt_total_mb = max(0, int(gtt_total) // (1024 * 1024)) if gtt_total else 0
    gtt_free_mb = max(0, (int(gtt_total) - int(gtt_used)) // (1024 * 1024)) if gtt_total else 0
    # Уже большой VRAM (типично 96 ГиБ unified, проброшенный как VRAM) — оставляем.
    if vram_total_mb >= 48 * 1024:
        return vram_total_mb, vram_free_mb, "sysfs"
    # APU: маленький device VRAM + большой GTT → берём GTT как общий пул.
    if vendor == "amd" and gtt_total_mb >= max(8 * 1024, vram_total_mb * 4):
        return max(1, gtt_total_mb), gtt_free_mb, "sysfs-gtt"
    if gtt_total_mb > vram_total_mb * 2 and gtt_total_mb >= 8 * 1024:
        return max(1, gtt_total_mb), gtt_free_mb, "sysfs-gtt"
    return vram_total_mb, vram_free_mb, "sysfs"


def parse_amd_smi_vram(text: str) -> list[GpuDevice]:
    """Разбор краткого вывода amd-smi / rocm-smi без sudo.

    Поддерживает JSON и простые строки вида ``VRAM Total Memory (B): N``.
    """

    if not text or not text.strip():
        return []
    devices: list[GpuDevice] = []
    payload = _load_json_payload(text)
    if isinstance(payload, dict):
        rows = payload.get("card") or payload.get("devices") or payload.get("gpu") or [payload]
        if isinstance(rows, dict):
            rows = list(rows.values()) if all(isinstance(v, dict) for v in rows.values()) else [rows]
        if isinstance(rows, list):
            for index, item in enumerate(rows):
                if not isinstance(item, dict):
                    continue
                mem = item.get("vram") or item.get("memory") or item.get("VRAM") or item
                if not isinstance(mem, dict):
                    mem = item
                total = _amd_size_mb(mem.get("vram_total") or mem.get("total") or mem.get("VRAM Total Memory (B)"))
                used = _amd_size_mb(mem.get("vram_used") or mem.get("used") or mem.get("VRAM Used Memory (B)"))
                if total is None:
                    continue
                free = None if used is None else max(0, total - used)
                name = str(item.get("Device Name") or item.get("name") or item.get("card") or f"AMD GPU {index}")
                devices.append(
                    GpuDevice(
                        name=name,
                        vendor="amd",
                        vram_total_mb=total,
                        vram_free_mb=free if free is not None else total,
                        source="amd-smi",
                    )
                )
            if devices:
                return devices
    total = None
    used = None
    for line in text.splitlines():
        lowered = line.lower()
        if "vram total" in lowered or "total vram" in lowered:
            total = _parse_size_mb(line.split(":")[-1] if ":" in line else line) or total
        if "vram used" in lowered or "used vram" in lowered:
            used = _parse_size_mb(line.split(":")[-1] if ":" in line else line) or used
    if total:
        free = max(0, total - (used or 0))
        devices.append(
            GpuDevice(
                name="AMD GPU",
                vendor="amd",
                vram_total_mb=total,
                vram_free_mb=free,
                source="rocm-smi",
            )
        )
    return devices


def _amd_size_mb(value: object) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number > 1024 * 1024:
            return max(1, int(number // (1024 * 1024)))
        return max(1, int(number))
    return _parse_size_mb(str(value))


def vendor_from_pnp(pnp: str) -> str | None:
    match = re.search(r"VEN_([0-9A-Fa-f]{4})", pnp)
    if not match:
        return None
    return _VENDOR_BY_PCI.get(match.group(1).lower())


def vendor_from_hex(value: str) -> str | None:
    match = re.search(r"([0-9A-Fa-f]{4})\s*$", value.strip())
    if not match:
        return None
    return _VENDOR_BY_PCI.get(match.group(1).lower())


def vendor_from_name(name: str) -> str:
    lowered = name.lower()
    if "nvidia" in lowered or "geforce" in lowered or "quadro" in lowered:
        return "nvidia"
    if "amd" in lowered or "radeon" in lowered or "advanced micro" in lowered:
        return "amd"
    if "intel" in lowered or re.search(r"\barc\b", lowered):
        return "intel"
    if "apple" in lowered:
        return "apple"
    return "unknown"


def win32_adapter_ram_mb(value: object) -> int | None:
    """AdapterRAM в Win32 — uint32 и насыщается около 4 ГиБ.

    Значения у верхней границы uint32 не используем как объём VRAM:
    для больших карт это потолок API, а не настоящий размер.
    """

    if value is None or value == "":
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number < 0:
        number += 2**32
    if number <= 0 or number >= 0xFFF00000:
        return None
    mb = number // (1024 * 1024)
    return mb or None


def merge_gpu_lists(*groups: list[GpuDevice]) -> list[GpuDevice]:
    """Склеивает источники. Более ранний список выигрывает при совпадении.

    NVIDIA из nvidia-smi не дублируется записью Win32 с тем же вендором.
    Vulkan-запись дополняет уже известное устройство, если у того нет имени,
    и добавляется, только если такого имени ещё нет.
    """

    merged: list[GpuDevice] = []
    for group in groups:
        for device in group:
            if _already_known(merged, device):
                continue
            merged.append(device)
    return merged


def apply_vulkan_memory(devices: list[GpuDevice], memory_by_name: dict[str, int]) -> None:
    if not memory_by_name:
        return
    normalized = {key.strip().lower(): value for key, value in memory_by_name.items()}
    for device in devices:
        if device.vram_total_mb is not None:
            continue
        total = normalized.get(device.name.strip().lower())
        if total is None:
            continue
        device.vram_total_mb = total
        if device.vram_free_mb is None:
            device.vram_free_mb = total


def _already_known(merged: list[GpuDevice], device: GpuDevice) -> bool:
    for existing in merged:
        if existing.name.strip().lower() == device.name.strip().lower():
            return True
        if (
            device.vendor == "nvidia"
            and existing.vendor == "nvidia"
            and existing.source == "nvidia-smi"
            and device.source != "nvidia-smi"
        ):
            return True
    return False


def _field(block: str, name: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*(.+)$", block, re.MULTILINE)
    if not match:
        return None
    return match.group(1).strip()


def _load_json_payload(text: str) -> object | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] not in "[{":
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return None


def _parse_size_mb(value: str) -> int | None:
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*(GiB|GB|ГБ|MiB|MB|МБ)", value, re.IGNORECASE)
    if not match:
        return None
    number = float(match.group(1).replace(",", "."))
    unit = match.group(2).lower()
    if unit.startswith("g") or unit.startswith("г"):
        return int(number * 1024)
    return int(number)


def parse_thermal_zones(text: str) -> float | None:
    """WMI MSAcpi_ThermalZoneTemperature: десятые доли кельвина."""

    payload = _load_json_payload(text)
    if isinstance(payload, dict) and "thermal" in payload:
        payload = payload["thermal"]
    if isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        return None
    values: list[float] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = item.get("CurrentTemperature")
        if raw is None:
            continue
        try:
            celsius = float(raw) / 10.0 - 273.15
        except (TypeError, ValueError):
            continue
        if 1.0 < celsius < 120.0:
            values.append(celsius)
    return max(values) if values else None


def read_sysfs_thermal_c(root: Path) -> float | None:
    if not root.is_dir():
        return None
    values: list[float] = []
    for path in root.glob("thermal_zone*/temp"):
        try:
            raw = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        celsius = raw / 1000.0 if raw > 200 else float(raw)
        if 1.0 < celsius < 120.0:
            values.append(celsius)
    return max(values) if values else None


def _to_float(value: str) -> float | None:
    number = _to_int(value)
    if number is None:
        return None
    return float(number)


def _to_int(value: str) -> int | None:
    cleaned = value.strip().strip('"').replace("\xa0", " ")
    if not cleaned or cleaned.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "Н/Д", "[Н/Д]"}:
        return None
    cleaned = re.sub(r"(?i)\s*(mib|mb|миб|мб)\b", "", cleaned).strip()
    cleaned = cleaned.replace(" ", "")
    if "," in cleaned and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        return int(float(cleaned))
    except ValueError:
        return None
