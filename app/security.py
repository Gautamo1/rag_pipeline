"""Upload and outbound-download safety helpers.

Kept free of heavy ML imports so the rules can be unit-tested without
loading torch, sentence-transformers or FAISS.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlsplit

SUPPORTED_DOCUMENT_EXTS = frozenset({".pdf", ".docx", ".doc", ".txt", ".md"})

# Default cap for both outbound downloads (/query) and inbound uploads
# (/ingest, /query-file): 25 MiB. Overridable via env in app.main.
DEFAULT_MAX_BYTES = 25 * 1024 * 1024


class UnsafeURLError(ValueError):
    """Raised when a user-supplied URL is not a safe public http(s) target."""


class FileTooLargeError(ValueError):
    """Raised when a stream exceeds the configured byte limit."""


class RemoteDownloadDisabledError(ValueError):
    """Raised when unrestricted remote downloads are not explicitly enabled."""


class UnsupportedFilenameError(ValueError):
    """Raised when an uploaded filename is empty, unsafe, or the wrong type."""


def ensure_remote_download_allowed(
    allowed_hosts: Iterable[str] | None,
    allow_unrestricted: bool,
) -> None:
    """Refuse unrestricted remote fetching unless explicitly configured.

    Remote downloads are allowed when either:

    - an allowlist of hostnames is configured (restricted fetching), or
    - the caller explicitly opts in to unrestricted public URLs.

    The URL SSRF guard is still applied to every request/redirect hop in both
    cases, but the default posture must not fetch arbitrary remote hosts.
    """
    if any(h and h.strip() for h in (allowed_hosts or ())):
        return
    if allow_unrestricted:
        return
    raise RemoteDownloadDisabledError(
        "Remote URL downloads are disabled by default. Configure "
        "ALLOWED_DOWNLOAD_HOSTS to allow specific hosts, or set "
        "ALLOW_UNRESTRICTED_DOWNLOAD=true to opt in to unrestricted "
        "public downloads."
    )


def is_global_ip(value: str) -> bool:
    """Return True only for publicly routable unicast IP addresses.

    Rejects loopback, private, link-local (including cloud metadata
    169.254.169.254), unspecified, reserved, multicast and IPv4-mapped
    private IPv6 forms.
    """
    try:
        ip = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


@dataclass(frozen=True)
class ValidatedURL:
    url: str
    hostname: str
    addresses: tuple[str, ...]


def _default_resolver(host: str, port: int):
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


def validate_public_url(
    url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
    resolver: Callable[[str, int], list] = _default_resolver,
) -> ValidatedURL:
    """Validate that ``url`` is http(s) and every resolved address is public.

    Optional ``allowed_hosts`` restricts the hostname (exact or subdomain).
    Raises ``UnsafeURLError`` with a user-safe message on any violation.
    """
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("URL is required")

    raw = url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise UnsafeURLError("URL contains control characters")

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise UnsafeURLError("Only http:// and https:// URLs are supported")

    if parts.username is not None or parts.password is not None:
        raise UnsafeURLError("URLs containing credentials are not allowed")

    hostname = (parts.hostname or "").rstrip(".").lower()
    if not hostname:
        raise UnsafeURLError("URL must include a hostname")

    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise UnsafeURLError("URL has an invalid port") from exc
    if not (1 <= port <= 65535):
        raise UnsafeURLError("URL has an invalid port")

    if allowed_hosts is not None:
        allowed = [h.strip().lower().rstrip(".") for h in allowed_hosts if h and h.strip()]
        if allowed and not any(hostname == a or hostname.endswith("." + a) for a in allowed):
            raise UnsafeURLError(f"Host is not in the allowed download hosts: {hostname}")

    try:
        infos = resolver(hostname, port)
    except OSError as exc:
        raise UnsafeURLError("Could not resolve hostname") from exc

    addresses: list[str] = []
    for info in infos or []:
        try:
            addr = info[4][0]
        except (IndexError, TypeError):
            continue
        if addr not in addresses:
            addresses.append(addr)

    if not addresses:
        raise UnsafeURLError("Hostname did not resolve to any address")

    for addr in addresses:
        if not is_global_ip(addr):
            raise UnsafeURLError("URL resolves to a non-public address")

    return ValidatedURL(url=raw, hostname=hostname, addresses=tuple(addresses))


def sanitize_upload_filename(
    filename: str | None,
    *,
    allowed_exts: Iterable[str] = SUPPORTED_DOCUMENT_EXTS,
) -> str:
    """Return a safe basename with an allowed extension.

    Strips any directory components (POSIX and Windows) rather than trusting
    the client-supplied path. Rejects empty names, hidden/dot-only names,
    control characters, over-long names and disallowed extensions.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise UnsupportedFilenameError("Filename is required")

    # Browsers normally send only a basename, but some clients send a path.
    name = filename.replace("\\", "/").split("/")[-1].strip()
    if not name or name in (".", "..") or name.startswith("."):
        raise UnsupportedFilenameError("Filename is not valid")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise UnsupportedFilenameError("Filename contains control characters")
    if len(name) > 200:
        raise UnsupportedFilenameError("Filename is too long")

    suffix = Path(name).suffix.lower()
    allowed = {ext.lower() for ext in allowed_exts}
    if suffix not in allowed:
        raise UnsupportedFilenameError(
            "Unsupported file type; allowed extensions: " + ", ".join(sorted(allowed))
        )

    # Defense in depth: the sanitized value must be a single path component.
    if Path(name).name != name:
        raise UnsupportedFilenameError("Filename is not valid")
    return name


def write_stream_limited(chunks: Iterable[bytes], dest: Path, max_bytes: int) -> int:
    """Write ``chunks`` to ``dest``, aborting if total bytes exceed ``max_bytes``.

    The partial file is removed on limit violation. Returns bytes written.
    """
    total = 0
    dest = Path(dest)
    try:
        with dest.open("wb") as handle:
            for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the maximum allowed size of {max_bytes} bytes"
                    )
                handle.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return total
