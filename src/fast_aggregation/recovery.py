"""Решения автоисправления. Сеть и процессы подставляются снаружи, чтобы их можно было подменить в тестах."""

from __future__ import annotations

import hashlib
import hmac
import shutil
from pathlib import Path

_OURS = ("llama-server", "ggml-rpc-server")


def backoff_seconds(attempt: int) -> float:
    """1, 2, 4, … не дольше 30 секунд."""

    step = max(0, int(attempt))
    return float(min(30, 2**step))


def legacy_extract_dirs(root: Path) -> list[Path]:
    """Каталоги распаковки старых версий: имя папки кончается на .zip."""

    if not root.is_dir():
        return []
    found = [path for path in root.rglob("*") if path.is_dir() and path.name.lower().endswith(".zip")]
    found.sort()
    return found


def remove_legacy_extract_dirs(root: Path, *, remover=None) -> list[str]:
    delete = remover or shutil.rmtree
    removed: list[str] = []
    for path in legacy_extract_dirs(root):
        delete(path)
        removed.append(str(path))
    return removed


def parse_nvidia_apps(text: str) -> list[dict]:
    """Строки `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory`."""

    rows: list[dict] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("pid"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        memory = "".join(ch for ch in parts[2] if ch.isdigit())
        rows.append(
            {
                "pid": int(parts[0]),
                "name": parts[1],
                "memory_mb": int(memory) if memory else 0,
            }
        )
    return rows


def split_gpu_holders(rows: list[dict], our_pids: set[int]) -> tuple[list[dict], list[dict]]:
    ours: list[dict] = []
    foreign: list[dict] = []
    for row in rows:
        name = str(row.get("name") or "").lower()
        if int(row.get("pid") or 0) in our_pids or any(marker in name for marker in _OURS):
            ours.append(row)
        else:
            foreign.append(row)
    return ours, foreign


def vram_hint(foreign: list[dict]) -> str:
    who = ", ".join(
        f"{row.get('name')} pid {row.get('pid')} ({row.get('memory_mb')} МиБ)" for row in foreign
    )
    return (
        f"Видеопамять держат другие программы: {who}. "
        "Закройте их или запустите модель с меньшим контекстом и KV q8_0."
    )


def credit_gpu_free(resources, credit_mb: int) -> None:
    """Свободная VRAM запущенной модели считается доступной при перезапуске."""

    if resources is None or credit_mb <= 0 or not getattr(resources, "gpus", None):
        return
    gpu = min(resources.gpus, key=lambda item: item.vram_free_mb if item.vram_free_mb is not None else 0)
    gpu.vram_free_mb = int(gpu.vram_free_mb or 0) + int(credit_mb)


def releasable_weight_mb(same_model: bool, weight_mb: float) -> float:
    """Пока та же модель уже занимает GPU, её веса можно вычесть из потребности."""

    if same_model and weight_mb > 0:
        return float(weight_mb)
    return 0.0


def choose_free_port(candidates: list[int], busy: set[int]) -> int | None:
    for port in candidates:
        if port not in busy:
            return port
    return None


def classify_link(addresses: list[str] | None) -> str:
    """lan — есть адрес кроме петли. loopback — только 127.0.0.1. offline — адресов нет."""

    ips = [ip for ip in (addresses or []) if ip and ip != "0.0.0.0"]
    lan = [ip for ip in ips if not ip.startswith("127.")]
    if lan:
        return "lan"
    if ips:
        return "loopback"
    return "offline"


def solo_mode(link: str) -> bool:
    return link in {"offline", "loopback"}


def should_reissue_cert(link: str, attempts: int) -> bool:
    """Пропажа сети сертификат не трогает. Повторный перевыпуск не запускается по кругу."""

    return link == "lan" and attempts < 1


def link_failure_kind(message: str) -> str:
    """Обрыв связи — узел недоступен. Это не поломка программы."""

    text = (message or "").lower()
    markers = (
        "timeout",
        "timed out",
        "connect",
        "unreachable",
        "network",
        "no route",
        "нет связи",
        "connection",
        "refused",
    )
    if any(marker in text for marker in markers):
        return "unavailable"
    return "error"


def internet_open(connect=None, timeout: float = 1.5) -> bool:
    """Короткий пробный TCP. На старте не вызывается."""

    import socket

    opener = connect
    if opener is None:
        def opener(host: str, port: int, timeout: float) -> None:
            sock = socket.create_connection((host, port), timeout)
            sock.close()

    try:
        opener("github.com", 443, timeout)
        return True
    except OSError:
        return False


DEFER_UPDATE = "Нет интернета. Обновление отложено, локальная версия работает."
DEFER_RUNTIME = "Нет интернета. Сборка llama.cpp не скачивается и будет повторена, когда сеть появится."
DEFER_MODEL = "Нет интернета. Загрузка модели отложена, уже скачанные файлы на месте."


def plan_repairs(snapshot: dict) -> list[dict]:
    """Какие шаги сделать. snapshot — уже собранные факты, без обращения к системе."""

    actions: list[dict] = []
    if snapshot.get("orphan_pids"):
        actions.append(
            {
                "kind": "reap",
                "event": "осиротевший процесс llama.cpp",
                "action": "остановить процессы из каталога runtimes",
                "hint": None,
            }
        )
    if snapshot.get("legacy_dirs"):
        actions.append(
            {
                "kind": "delete_zip_dir",
                "event": "старая папка распаковки .zip",
                "action": "удалить каталог, оставшийся до 0.5.0",
                "hint": None,
            }
        )
    if snapshot.get("our_gpu_stuck"):
        actions.append(
            {
                "kind": "free_our_vram",
                "event": "не хватает VRAM из-за своего процесса",
                "action": "освободить видеопамять и повторить план",
                "hint": None,
            }
        )
    if snapshot.get("foreign_gpu"):
        actions.append(
            {
                "kind": "advise_vram",
                "event": "VRAM занята чужим процессом",
                "action": "показать владельца по nvidia-smi",
                "hint": vram_hint(list(snapshot.get("foreign_gpu") or [])),
            }
        )
    offline = bool(snapshot.get("no_internet") or snapshot.get("solo"))
    if snapshot.get("runtime_missing"):
        if offline:
            actions.append(
                {
                    "kind": "defer_fetch",
                    "event": "нет сборки llama.cpp",
                    "action": "отложить скачивание",
                    "hint": DEFER_RUNTIME,
                }
            )
        else:
            actions.append(
                {
                    "kind": "fetch_runtime",
                    "event": "нет сборки llama.cpp",
                    "action": "скачать архивы этой машины и распаковать",
                    "hint": "Проверьте интернет и повторите. Вручную: fastagg runtimes fetch.",
                }
            )
    if snapshot.get("cert_failed") and should_reissue_cert(
        "lan" if not snapshot.get("solo") else "loopback",
        int(snapshot.get("cert_attempts") or 0),
    ):
        actions.append(
            {
                "kind": "refresh_trust",
                "event": "CERTIFICATE_VERIFY_FAILED",
                "action": "обновить доверие один раз и повторить",
                "hint": "Повторный перевыпуск остановлен, узлы не нужно сопрягать вручную.",
            }
        )
    if snapshot.get("port_busy"):
        actions.append(
            {
                "kind": "move_port",
                "event": "порт занят",
                "action": "выбрать свободный порт и сообщить его узлам",
                "hint": None,
            }
        )
    if snapshot.get("rpc_down") and int(snapshot.get("rpc_attempts") or 0) < 3:
        actions.append(
            {
                "kind": "restart_rpc",
                "event": "RPC на узле не запущен",
                "action": "поднять ggml-rpc-server снова",
                "hint": "Если RPC не поднимается, смотрите журнал узла rpc-server.log.",
            }
        )
    if snapshot.get("engine_down") and int(snapshot.get("engine_attempts") or 0) < 3:
        actions.append(
            {
                "kind": "restart_engine",
                "event": "llama-server остановился",
                "action": "восстановить модель и роли",
                "hint": "Если модель снова не встанет, откройте журнал llama-server на обзоре.",
            }
        )
    return actions


def rotation_mac(token: str, old_fingerprint: str, fingerprint: str, pem: str) -> str:
    message = f"{old_fingerprint}\n{fingerprint}\n{pem.strip()}".encode()
    return hmac.new(token.encode(), message, hashlib.sha256).hexdigest()


def sign_cert_rotation(token: str, pem: str, fingerprint: str, old_fingerprint: str, node_id: str) -> dict:
    body = {
        "node_id": node_id,
        "old_fingerprint": old_fingerprint,
        "fingerprint": fingerprint,
        "pem": pem.strip() + "\n",
    }
    body["mac"] = rotation_mac(token, old_fingerprint, fingerprint, body["pem"])
    return body


def verify_cert_rotation(token: str, body: dict, *, known_fingerprint: str = "") -> None:
    """Проверяет общий секрет кластера и, если пин уже был, прежний отпечаток."""

    from fast_aggregation.errors import FastAggError

    if not token:
        raise FastAggError("Нет секрета кластера, отпечаток по сети не принимаю.")
    fingerprint = str(body.get("fingerprint") or "")
    old = str(body.get("old_fingerprint") or "")
    pem = str(body.get("pem") or "")
    mac = str(body.get("mac") or "")
    expected = rotation_mac(token, old, fingerprint, pem)
    if not hmac.compare_digest(expected, mac):
        raise FastAggError("Подпись нового отпечатка не сошлась. Канал не доверенный.")
    if known_fingerprint and old and not hmac.compare_digest(known_fingerprint.lower(), old.lower()):
        raise FastAggError("Прежний отпечаток не совпал с тем, который координатор уже доверяет.")
