"""Самоподписанный сертификат координатора и узла.

Управляющий HTTP ходит по HTTPS. Клиент сверяет отпечаток SHA-256,
который человек видит рядом с кодом сопряжения (или в QR).
При старте сертификат перевыпускается, если в SAN нет текущего IP или имени.
"""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import logging
import socket
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

log = logging.getLogger("fast_aggregation")


def ensure_cert(directory: Path, hostnames: list[str]) -> tuple[Path, Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    cert_path = directory / "cert.pem"
    key_path = directory / "key.pem"
    wanted = {_norm_name(item) for item in hostnames if item and item != "0.0.0.0"}
    wanted.update({_norm_name("localhost"), _norm_name("127.0.0.1")})
    if cert_path.is_file() and key_path.is_file() and wanted <= certificate_names(cert_path):
        return cert_path, key_path, fingerprint_pem(cert_path.read_bytes())
    if cert_path.is_file():
        missing = sorted(wanted - certificate_names(cert_path))
        log.info("Сертификат не покрывает %s, выпускаю новый и обновляю отпечаток", ", ".join(missing) or "SAN")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    names = [item for item in hostnames if item]
    if "localhost" not in names:
        names.append("localhost")
    san: list[x509.GeneralName] = [x509.DNSName("localhost")]
    for name in names:
        try:
            san.append(x509.IPAddress(ipaddress.ip_address(name)))
        except ValueError:
            if name != "localhost":
                san.append(x509.DNSName(name))
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, names[0])])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    pem = cert.public_bytes(serialization.Encoding.PEM)
    cert_path.write_bytes(pem)
    return cert_path, key_path, fingerprint_pem(pem)


def fingerprint_pem(pem: bytes) -> str:
    cert = x509.load_pem_x509_certificate(pem)
    digest = hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    return ":".join(digest[index : index + 2] for index in range(0, len(digest), 2))


def certificate_names(path: Path) -> set[str]:
    """Имена из SAN: DNS как есть в нижнем регистре, IP без маски."""

    try:
        cert = x509.load_pem_x509_certificate(path.read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except (OSError, ValueError, x509.ExtensionNotFound):
        return set()
    found: set[str] = set()
    for name in san:
        if isinstance(name, x509.DNSName):
            found.add(_norm_name(name.value))
        elif isinstance(name, x509.IPAddress):
            found.add(str(name.value))
    return found


def refresh_trust_bundle(bundle: Path, cert_path: Path, trusted_dir: Path | None = None) -> None:
    """Кладёт текущий сертификат координатора первым в пакет доверия.

    Остальные PEM из каталога trusted сохраняются: это пины уже сопряжённых узлов.
    """

    parts = [cert_path.read_text(encoding="utf-8").strip()]
    if trusted_dir is not None and trusted_dir.is_dir():
        for path in sorted(trusted_dir.glob("*.pem")):
            text = path.read_text(encoding="utf-8").strip()
            if text and text not in parts:
                parts.append(text)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_text("\n".join(parts) + "\n", encoding="utf-8")


def local_names(
    advertise: str,
    *,
    addresses: list[str] | None = None,
    hostname: str | None = None,
) -> list[str]:
    """Имена для SAN: все текущие IPv4, имя машины, localhost и 127.0.0.1."""

    names: list[str] = []

    def add(value: str) -> None:
        text = (value or "").strip()
        if not text or text == "0.0.0.0" or text in names:
            return
        names.append(text)

    add(advertise)
    add("127.0.0.1")
    add("localhost")
    if hostname is None:
        try:
            hostname = socket.gethostname()
        except OSError:
            hostname = ""
    add(hostname or "")
    for ip in all_ipv4_addresses() if addresses is None else addresses:
        add(ip)
    return names


def all_ipv4_addresses() -> list[str]:
    """Все IPv4 адаптеров, включая VPN. Пустой адрес и 0.0.0.0 пропускаются."""

    import psutil

    found: list[str] = []
    for _name, addresses in psutil.net_if_addrs().items():
        for address in addresses:
            if address.family != socket.AF_INET:
                continue
            ip = address.address or ""
            if ip and ip != "0.0.0.0" and ip not in found:
                found.append(ip)
    return found


def _norm_name(value: str) -> str:
    text = value.strip()
    try:
        return str(ipaddress.ip_address(text))
    except ValueError:
        return text.lower()
