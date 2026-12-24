"""LoRA-адаптеры: отличаем их от базовых GGUF по метаданным."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.fit import read_gguf_metadata


def is_lora_meta(meta: dict, filename: str = "") -> bool:
    kind = str(meta.get("general_type") or meta.get("adapter_type") or "").lower()
    if kind in {"adapter", "lora"}:
        return True
    if meta.get("adapter_type"):
        return True
    name = filename.lower()
    return "lora" in name and not meta.get("block_count")


def is_lora_file(path: Path) -> bool:
    try:
        meta = read_gguf_metadata(path) if path.is_file() else {}
    except (OSError, ValueError):
        meta = {}
    return is_lora_meta(meta, path.name)


def list_loras(folders: list[Path]) -> list[dict]:
    found = []
    seen = set()
    for folder in folders:
        if not folder.is_dir():
            continue
        candidates = list(folder.glob("*.gguf")) + list(folder.glob("lora/*.gguf")) + list(folder.glob("*.lora"))
        for path in candidates:
            key = str(path.resolve()) if path.exists() else str(path)
            if key in seen or not path.is_file():
                continue
            if path.suffix.lower() == ".lora" or is_lora_file(path):
                seen.add(key)
                meta = {}
                try:
                    meta = read_gguf_metadata(path)
                except (OSError, ValueError):
                    meta = {}
                found.append(
                    {
                        "path": str(path),
                        "name": path.name,
                        "architecture": meta.get("architecture") or "",
                    }
                )
    return found


def compatibility_error(base: Path, adapter: Path) -> str:
    try:
        base_meta = read_gguf_metadata(base) if base.is_file() else {}
        adapter_meta = read_gguf_metadata(adapter) if adapter.is_file() else {}
    except (OSError, ValueError) as exc:
        return f"Не удалось прочитать заголовок LoRA: {exc}"
    if not adapter.is_file():
        return f"Файл LoRA не найден: {adapter}"
    if not is_lora_meta(adapter_meta, adapter.name) and adapter.suffix.lower() != ".lora":
        return f"{adapter.name} не похож на LoRA-адаптер"
    left = str(base_meta.get("architecture") or "")
    right = str(adapter_meta.get("architecture") or "")
    if left and right and left != right:
        return f"LoRA {adapter.name} для архитектуры {right}, а модель {left}"
    return ""
