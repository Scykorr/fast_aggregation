"""Смешанный кластер: 16 ГиБ, 4 ГиБ, только CPU и телефон.

Тяжёлая модель садится на карту, которая её тянет. Слабый узел не останавливает остальных.
"""

from __future__ import annotations


def node_kind(node: dict) -> str:
    if str(node.get("device_class") or "") == "phone" or str(node.get("os_name") or "").lower() == "android":
        return "phone"
    gpus = node.get("gpus") or []
    if any(int(gpu.get("vram_free_mb") or 0) > 0 for gpu in gpus):
        return "gpu"
    return "cpu"


def node_capacity(node: dict) -> dict:
    kind = node_kind(node)
    vram = 0
    for gpu in node.get("gpus") or []:
        vram += int(gpu.get("vram_free_mb") or 0)
    return {
        "name": node.get("name") or node.get("host") or "узел",
        "kind": kind,
        "vram_free_mb": vram,
        "ram_mb": int(node.get("ram_mb") or 0),
    }


def explain_weak(node: dict) -> str:
    kind = node_kind(node)
    name = node.get("name") or "узел"
    if kind == "phone":
        return f"{name}: телефон не берёт слои LLM, чтобы не завис весь кластер. Ему можно отдать только лёгкую вспомогательную роль."
    if kind == "cpu":
        return f"{name}: только CPU. Слои LLM не получает, пока не включены «CPU-узлы»."
    vram = node_capacity(node)["vram_free_mb"]
    if vram and vram < 6000:
        return f"{name}: слабая карта, свободно {vram} МиБ. Большая модель на неё не ставится, доля в разрезе будет маленькой."
    return ""


def assign_models(models: list[dict], nodes: list[dict]) -> dict:
    """Каждая модель садится на самую тесную подходящую карту. Большая карта остаётся для большой модели."""

    caps = [node_capacity(item) for item in nodes]
    remaining = {item["name"]: item["vram_free_mb"] for item in caps if item["kind"] == "gpu"}
    placed = []
    for model in models:
        need = int(model.get("need_mib") or 0)
        name = str(model.get("name") or "модель")
        fit = [item for item in caps if item["kind"] == "gpu" and remaining.get(item["name"], 0) >= need]
        if fit:
            best = min(fit, key=lambda item: remaining[item["name"]])
            remaining[best["name"]] = remaining.get(best["name"], 0) - need
            placed.append({"name": name, "node": best["name"], "mode": "one", "need_mib": need, "reason": f"на {best['name']}"})
            continue
        gpu_total = sum(remaining.values())
        if need and gpu_total >= need and len([item for item in caps if item["kind"] == "gpu"]) > 1:
            placed.append({"name": name, "node": "", "mode": "split", "need_mib": need, "reason": "делится между сильными картами"})
            continue
        placed.append(
            {
                "name": name,
                "node": "",
                "mode": "none",
                "need_mib": need,
                "reason": f"«{name}» не запускается: нужно {need} МиБ, ни одна карта столько не отдаёт",
            }
        )
    notes = [explain_weak(item) for item in nodes]
    return {"placed": placed, "notes": [note for note in notes if note], "remaining": remaining}


def heavy_gate(feature: str, nodes: list[dict]) -> dict:
    caps = [node_capacity(item) for item in nodes]
    best = max((item["vram_free_mb"] for item in caps if item["kind"] == "gpu"), default=0)
    ram = max((item["ram_mb"] for item in caps), default=0)
    if feature == "whisper":
        if best >= 1500 or ram >= 8000:
            where = "на свободной видеокарте" if best >= 1500 else "на CPU"
            return {"ok": True, "detail": f"Распознавание речи {where}."}
        return {"ok": False, "detail": "Для распознавания речи мало памяти. Кластер при этом продолжает работать."}
    if feature == "multimodal":
        if best >= 8000:
            return {"ok": True, "detail": "Картинки пойдут на карту, где свободно хотя бы 8 ГиБ."}
        return {"ok": False, "detail": "Для картинок нужно около 8 ГиБ свободной VRAM. Запуск модели не ломается."}
    if feature == "side":
        strong = [item for item in caps if item["kind"] == "gpu" and item["vram_free_mb"] >= 3500]
        if strong:
            return {"ok": True, "detail": "Сравнение пойдёт на карте, которая тянет модель."}
        return {"ok": False, "detail": "Нет карты хотя бы на 4 ГиБ для сравнения двух ответов."}
    if feature == "several":
        if best > 0 or ram >= 8000:
            return {"ok": True, "detail": "Каждая модель сядет только туда, где хватает памяти."}
        return {"ok": False, "detail": "Нет машины, которая потянет ещё одну модель."}
    return {"ok": True, "detail": ""}
