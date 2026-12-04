"""Сравнение разделения слоёв и копии на узле для одного диалога."""

from __future__ import annotations


def compare_modes(
    *,
    single_tps: float,
    single_ttft_ms: float,
    link_mbps: float | None,
    embd: int,
    nodes: int,
    replica_possible: bool,
) -> dict:
    """Копия не гоняет активации по сети. Разделение нужно, когда модель не влезает в одну карту."""

    split_tps = float(single_tps)
    split_ttft = float(single_ttft_ms)
    if nodes > 1 and link_mbps:
        bytes_per_token = max(1, 2 * int(embd) * 2)
        network = (float(link_mbps) * 1_000_000 / 8) / bytes_per_token
        split_tps = min(split_tps, network)
        if link_mbps < 1000:
            split_ttft = split_ttft * (1 + (1000 - min(link_mbps, 1000)) / 1000)
    replica_tps = float(single_tps)
    replica_ttft = float(single_ttft_ms)
    split = {"mode": "split", "label": "разделение", "tps": round(split_tps, 1), "ttft_ms": round(split_ttft)}
    replica = {"mode": "replica", "label": "копия", "tps": round(replica_tps, 1), "ttft_ms": round(replica_ttft)}
    if not replica_possible:
        return {
            "winner": "split",
            "reason": "На одну карту модель не влезает, остаётся разделение.",
            "split": split,
            "replica": replica,
            "apply": "split",
        }
    replica_better = (replica_tps, -replica_ttft) > (split_tps, -split_ttft)
    winner = "replica" if replica_better else "split"
    reason = (
        "Копия быстрее: активации не едут между компьютерами."
        if winner == "replica"
        else "Разделение не медленнее копии на этом канале."
    )
    return {"winner": winner, "reason": reason, "split": split, "replica": replica, "apply": winner}
