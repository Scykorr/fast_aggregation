"""Локальные IPv4-адреса и широковещательные адреса интерфейсов."""

from __future__ import annotations

import socket
from dataclasses import dataclass
from pathlib import Path

import psutil


SKIP_INTERFACE_PREFIXES = ("lo", "docker", "br-", "veth", "virbr", "cni", "flannel", "zt")
_UNWANTED = (
    "virtualbox",
    "vbox",
    "vmware",
    "vethernet",
    "hyper-v",
    "hyperv",
    "wsl",
    "docker",
    "tap",
    "tun",
    "wintun",
    "wireguard",
    "vpn",
    "host-only",
    "hostonly",
    "bluetooth",
    "loopback",
    "npcap",
    "zerotier",
    "tailscale",
    "nordlynx",
    "manta",
)


@dataclass(frozen=True)
class BroadcastTarget:
    address: str
    interface: str


def is_apipa(ip: str) -> bool:
    return ip.startswith("169.254.")


def is_unwanted_adapter(name: str) -> bool:
    compact = name.lower().replace("_", "").replace(" ", "")
    return any(marker.replace("-", "") in compact for marker in _UNWANTED)


def is_private_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4 or not all(part.isdigit() for part in parts):
        return False
    a, b = int(parts[0]), int(parts[1])
    return a == 10 or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31)


def gateway_interface() -> str:
    """Имя интерфейса маршрута по умолчанию. На Linux читается /proc/net/route."""

    try:
        lines = Path("/proc/net/route").read_text(encoding="utf-8").splitlines()[1:]
    except OSError:
        return ""
    best = ("", 10**9)
    for line in lines:
        parts = line.split()
        if len(parts) < 7 or parts[1] != "00000000":
            continue
        try:
            flags = int(parts[3], 16)
            metric = int(parts[6])
        except ValueError:
            continue
        if flags & 2 and metric < best[1]:
            best = (parts[0], metric)
    return best[0]


def select_lan_addresses(items: list[tuple[str, str]], primary_ip: str = "") -> list[dict]:
    """Оставляет частные адреса и ставит основной первым.

    items — пары (ip, имя адаптера). APIPA, петля, VirtualBox, VMware,
    Hyper-V, WSL, Docker и VPN отбрасываются.
    """

    kept: list[dict] = []
    seen: set[str] = set()
    for ip, name in items:
        if not ip or ip in seen or ip.startswith("127.") or is_apipa(ip):
            continue
        if name and is_unwanted_adapter(name):
            continue
        if not is_private_ipv4(ip):
            continue
        seen.add(ip)
        kept.append({"ip": ip, "name": name, "primary": False})
    if not kept:
        return []
    chosen = next((item for item in kept if item["ip"] == primary_ip), None)
    if chosen is None:
        chosen = kept[0]
    chosen["primary"] = True
    kept.sort(key=lambda item: (not item["primary"], item["ip"]))
    return kept


def interface_addresses() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for name, addresses in psutil.net_if_addrs().items():
        if _skip_interface(name):
            continue
        for address in addresses:
            if address.family != socket.AF_INET:
                continue
            ip = address.address or ""
            if ip:
                found.append((ip, name))
    return found


def guess_advertise_host() -> str:
    """Адрес, с которого исходящий UDP выбрал бы маршрут в локальную сеть.

    Соединение не устанавливается и пакеты не отправляются: ядро только
    выбирает локальный адрес источника.
    """

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        host = sock.getsockname()[0]
    except OSError:
        host = "127.0.0.1"
    finally:
        sock.close()
    selected = select_lan_addresses(interface_addresses(), primary_ip=host if is_private_ipv4(host) else "")
    if selected:
        return str(selected[0]["ip"])
    if host.startswith("127."):
        for address in local_ipv4_addresses():
            if not address.startswith("127."):
                return address
    return host


def hardware_mac() -> str:
    """MAC первого обычного интерфейса. Пустая строка, если его не видно."""

    from fast_aggregation.cluster.wol import normalize_mac

    for name, addresses in psutil.net_if_addrs().items():
        if _skip_interface(name):
            continue
        for address in addresses:
            family = getattr(address, "family", None)
            if family not in {psutil.AF_LINK, getattr(socket, "AF_PACKET", None)}:
                continue
            cleaned = normalize_mac(address.address or "")
            if cleaned:
                return cleaned
    return ""


def local_ipv4_addresses() -> list[str]:
    found: list[str] = []
    for name, addresses in psutil.net_if_addrs().items():
        if _skip_interface(name):
            continue
        for address in addresses:
            if address.family != socket.AF_INET:
                continue
            ip = address.address
            if ip and ip not in found:
                found.append(ip)
    return found


def broadcast_targets() -> list[BroadcastTarget]:
    targets: list[BroadcastTarget] = []
    seen: set[str] = set()
    for name, addresses in psutil.net_if_addrs().items():
        if _skip_interface(name):
            continue
        for address in addresses:
            if address.family != socket.AF_INET:
                continue
            broadcast = getattr(address, "broadcast", None)
            if not broadcast or broadcast in seen:
                continue
            if broadcast.startswith("127.") or broadcast == "0.0.0.0":
                continue
            seen.add(broadcast)
            targets.append(BroadcastTarget(address=broadcast, interface=name))
    if "255.255.255.255" not in seen:
        targets.append(BroadcastTarget(address="255.255.255.255", interface="*"))
    return targets


def _skip_interface(name: str) -> bool:
    lowered = name.lower()
    return lowered == "lo" or lowered.startswith(SKIP_INTERFACE_PREFIXES)
