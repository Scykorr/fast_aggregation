"""Имя и адрес узла для человека. UUID остаётся внутренним ключом."""

from __future__ import annotations


def node_label(name: str, host: str, node_id: str) -> str:
    shown = (name or "").strip()
    if not shown or shown == node_id or _looks_like_uuid(shown):
        shown = host or "узел"
    if host and host not in shown:
        return f"{shown} · {host}"
    return shown


def resolve_node(nodes: list, text: str):
    """Hostname, IP или UUID. Несколько совпадений не угадываются."""

    raw = (text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    exact = [
        node
        for node in nodes
        if raw in {node.node_id, node.host, node.name} or node.name.lower() == low
    ]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    partial = [node for node in nodes if node.name.lower().startswith(low) or node.host.startswith(raw)]
    if len(partial) == 1:
        return partial[0]
    return None


def _looks_like_uuid(value: str) -> bool:
    text = value.replace("-", "")
    return len(text) >= 16 and all(char in "0123456789abcdefABCDEF" for char in text)
