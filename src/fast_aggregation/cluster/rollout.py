"""Порядок обновления кластера: узлы по одному, координатор последним."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from fast_aggregation.version import accepts_cluster_update, version_is_newer, version_parts

MANUAL = "обновите вручную один раз"
MANUAL_HINT = (
    "Один раз поставьте на этом компьютере маленький установщик fastagg-setup "
    "и выберите роль «Узел». После 0.7.1 обновления приходят с координатора."
)
_INSTALLER_NAME = re.compile(r"fastagg-setup-(\d+\.\d+\.\d+)(?:-b(\d+))?", re.IGNORECASE)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    from fast_aggregation.errors import FastAggError

    wanted = (expected or "").strip().lower()
    if not wanted:
        raise FastAggError("Нет контрольной суммы установщика")
    got = file_sha256(path)
    if got != wanted:
        raise FastAggError(f"Контрольная сумма установщика не сошлась: {got}")


def version_from_installer_name(name: str) -> str:
    match = _INSTALLER_NAME.search(name or "")
    if match is None:
        return ""
    build = match.group(2)
    return f"{match.group(1)}+{build}" if build else match.group(1)


def is_coordinator_machine(node: dict, own_id: str, own_host: str) -> bool:
    """Свой узел координатора: тот же id или тот же адрес, даже если id в реестре другой."""

    if own_id and str(node.get("node_id") or "") == own_id:
        return True
    host = str(node.get("host") or "")
    return bool(own_host) and bool(host) and host == own_host


def collapse_nodes(nodes: list[dict], own_id: str = "", own_host: str = "") -> list[dict]:
    """Одна строка на id и одна на адрес координатора."""

    seen: set[str] = set()
    own: list[dict] = []
    rest: list[dict] = []
    for node in nodes:
        node_id = str(node.get("node_id") or "")
        if node_id and node_id in seen:
            continue
        if node_id:
            seen.add(node_id)
        if is_coordinator_machine(node, own_id, own_host):
            own.append(node)
        else:
            rest.append(node)
    if not own:
        return rest
    preferred = next((item for item in own if own_id and str(item.get("node_id") or "") == own_id), None)
    if preferred is None:
        preferred = next((item for item in own if item.get("name") and item.get("name") != item.get("host")), own[0])
    return [preferred, *rest]


def transfer_progress(done: int, total: int, *, elapsed_sec: float, started_bytes: int) -> dict:
    """Процент, скорость и оценка оставшегося времени. Уже скачанные байты входят в done."""

    gained = max(0, int(done) - int(started_bytes))
    elapsed = elapsed_sec if elapsed_sec > 0 else 0.001
    speed = gained / elapsed
    percent = int(100 * done / total) if total else 0
    remaining = max(0, int(total) - int(done))
    eta = remaining / speed if speed and total else None
    return {
        "percent": min(100, percent),
        "done_bytes": int(done),
        "total_bytes": int(total),
        "speed_bps": speed,
        "eta_sec": None if eta is None else round(eta),
    }


def cluster_rows(coordinator_name: str, coordinator_host: str, coordinator_version: str, nodes: list[dict]) -> list[dict]:
    rows = [
        {
            "name": coordinator_name or "координатор",
            "host": coordinator_host,
            "version": coordinator_version,
            "role": "coordinator",
            "action": "coordinator",
            "detail": "",
        }
    ]
    for node in nodes:
        version = str(node.get("version") or "")
        manual = not accepts_cluster_update(version)
        excluded = bool((node.get("limits") or {}).get("excluded"))
        offline = node.get("online") is False or node.get("availability") == "unavailable"
        if manual:
            action = "manual"
            detail = MANUAL
            hint = MANUAL_HINT
        elif excluded or offline:
            action = "skip"
            detail = "skipped: недоступен"
            hint = ""
        elif version and version == str(coordinator_version or ""):
            action = "skip"
            detail = "уже актуален"
            hint = ""
        else:
            action = "remote"
            detail = ""
            hint = ""
        rows.append(
            {
                "name": str(node.get("label") or node.get("name") or node.get("host") or "узел"),
                "host": str(node.get("host") or ""),
                "version": version,
                "role": "node",
                "node_id": str(node.get("node_id") or ""),
                "action": action,
                "detail": detail,
                "hint": hint,
            }
        )
    return rows


def versions_need_attention(rows: list[dict], latest: str, coordinator_version: str) -> bool:
    if latest and version_is_newer(latest, coordinator_version):
        return True
    for row in rows:
        if row.get("role") == "node" and version_parts(str(row.get("version"))) != version_parts(coordinator_version):
            return True
    return False


def backup_machine(data_dir: Path, dest: Path) -> list[str]:
    """Копия настроек, ролей и сертификатов. Каталог моделей и runtimes не трогает."""

    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    names = (
        "coordinator.json",
        "roles.json",
        "membership.json",
        "node.json",
        "limits.json",
    )
    for name in names:
        source = data_dir / name
        if source.is_file():
            shutil.copy2(source, dest / name)
            saved.append(name)
    tls = data_dir / "tls"
    if tls.is_dir():
        shutil.copytree(tls, dest / "tls", dirs_exist_ok=True)
        saved.append("tls")
    trusted = data_dir / "trusted"
    if trusted.is_dir():
        shutil.copytree(trusted, dest / "trusted", dirs_exist_ok=True)
        saved.append("trusted")
    return saved


def run_rollout(
    *,
    rows: list[dict],
    target: str,
    backup,
    install_remote,
    wait_remote,
    rollback_remote,
    install_local,
    smoke=None,
) -> list[dict]:
    """Узлы по очереди. Недоступный узел пропускается. Отказ живого узла останавливает остальных. Координатор последний."""

    results: list[dict] = []
    backup("coordinator")
    for row in rows:
        if row.get("role") != "node":
            continue
        item = {"name": row.get("name"), "host": row.get("host"), "from": row.get("version"), "to": target}
        if row.get("action") == "manual":
            item["result"] = "manual"
            item["detail"] = str(row.get("detail") or MANUAL)
            results.append(item)
            continue
        if row.get("action") == "skip":
            item["result"] = "skipped"
            item["detail"] = str(row.get("detail") or "skipped: недоступен")
            results.append(item)
            continue
        backup(str(row.get("name") or "node"))
        try:
            install_remote(row)
            if not wait_remote(row):
                rollback_remote(row)
                item["result"] = "rolled_back"
                item["detail"] = "узел не вернулся с новой версией, поставлен прежний установщик"
                results.append(item)
                return results
        except Exception as exc:
            item["result"] = "failed"
            item["detail"] = str(exc)
            try:
                rollback_remote(row)
                item["result"] = "rolled_back"
            except Exception as roll:
                item["detail"] = f"{exc}; откат не выполнен: {roll}"
            results.append(item)
            return results
        if smoke is not None and not smoke(row):
            try:
                rollback_remote(row)
            except Exception as exc:
                item["result"] = "failed"
                item["detail"] = f"проверка после обновления не прошла, откат не выполнен: {exc}"
                results.append(item)
                return results
            item["result"] = "rolled_back"
            item["detail"] = "проверка после обновления не прошла, узел откатан на прежнюю версию"
            results.append(item)
            return results
        item["result"] = "updated"
        results.append(item)
    install_local()
    results.append({"name": "координатор", "from": "", "to": target, "result": "updated", "detail": ""})
    return results
