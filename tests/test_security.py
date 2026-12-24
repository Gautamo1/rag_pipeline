import io
import socket

import pytest

from app.security import (
    FileTooLargeError,
    RemoteDownloadDisabledError,
    UnsupportedFilenameError,
    UnsafeURLError,
    ensure_remote_download_allowed,
    is_global_ip,
    sanitize_upload_filename,
    validate_public_url,
    write_stream_limited,
)


def _resolver_for(*addresses, family=socket.AF_INET):
    def resolver(host, port):
        return [
            (family, socket.SOCK_STREAM, 6, "", (addr, port))
            for addr in addresses
        ]

    return resolver


@pytest.mark.parametrize(
    "addr",
    [
        "93.184.216.34",
        "8.8.8.8",
        "2606:2800:220:1:248:1893:25c8:1946",
    ],
)
def test_is_global_ip_accepts_public_addresses(addr):
    assert is_global_ip(addr) is True


@pytest.mark.parametrize(
    "addr",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "not-an-ip",
    ],
)
def test_is_global_ip_rejects_non_public_values(addr):
    assert is_global_ip(addr) is False


def test_remote_downloads_blocked_without_allowlist_or_opt_in():
    with pytest.raises(RemoteDownloadDisabledError, match="disabled by default"):
        ensure_remote_download_allowed(None, False)
    with pytest.raises(RemoteDownloadDisabledError):
        ensure_remote_download_allowed([], False)


def test_remote_downloads_allowed_with_allowlist_or_explicit_opt_in():
    ensure_remote_download_allowed(["example.org"], False)
    ensure_remote_download_allowed(None, True)
    ensure_remote_download_allowed(["example.org"], True)


def test_validate_public_url_accepts_public_host():
    result = validate_public_url(
        "https://example.com/docs/policy.pdf",
        resolver=_resolver_for("93.184.216.34"),
    )
    assert result.hostname == "example.com"
    assert result.addresses == ("93.184.216.34",)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/policy.pdf",
        "gopher://example.com/_test",
        "javascript:alert(1)",
        "http://user:password@example.com/policy.pdf",
        "https://example.com/policy.pdf\r\nX-Injected: 1",
        "not a url",
        "",
    ],
)
def test_validate_public_url_rejects_bad_schemes_and_shapes(url):
    with pytest.raises(UnsafeURLError):
        validate_public_url(url, resolver=_resolver_for("93.184.216.34"))


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "192.168.1.10"],
)
def test_validate_public_url_rejects_private_resolution(address):
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with pytest.raises(UnsafeURLError, match="non-public"):
        validate_public_url(
            "http://internal.example/secret.pdf",
            resolver=_resolver_for(address, family=family),
        )


def test_validate_public_url_rejects_mixed_public_and_private_answers():
    def resolver(host, port):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", port)),
        ]

    with pytest.raises(UnsafeURLError, match="non-public"):
        validate_public_url("https://rebind.example/a.pdf", resolver=resolver)


def test_validate_public_url_rejects_unresolvable_host():
    def resolver(host, port):
        raise socket.gaierror("no dns")

    with pytest.raises(UnsafeURLError, match="resolve"):
        validate_public_url("https://missing.example/a.pdf", resolver=resolver)


def test_validate_public_url_allowlist_accepts_exact_and_subdomain():
    resolver = _resolver_for("93.184.216.34")
    validate_public_url("https://example.com/a.pdf", allowed_hosts=["example.com"], resolver=resolver)
    validate_public_url("https://files.example.com/a.pdf", allowed_hosts=["example.com"], resolver=resolver)
    with pytest.raises(UnsafeURLError, match="allowed"):
        validate_public_url("https://evil-example.com/a.pdf", allowed_hosts=["example.com"], resolver=resolver)


def test_validate_public_url_rejects_invalid_port():
    with pytest.raises(UnsafeURLError):
        validate_public_url("http://example.com:99999/a.pdf", resolver=_resolver_for("93.184.216.34"))


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("policy.pdf", "policy.pdf"),
        ("../../evil.pdf", "evil.pdf"),
        ("..\\..\\evil.pdf", "evil.pdf"),
        ("C:\\fakepath\\My Policy.PDF", "My Policy.PDF"),
        ("notes v2.md", "notes v2.md"),
    ],
)
def test_sanitize_upload_filename_returns_safe_basename(raw, expected):
    result = sanitize_upload_filename(raw)
    assert result == expected
    assert "/" not in result and "\\" not in result


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "   ",
        ".",
        "..",
        ".hidden.pdf",
        "evil.exe",
        "page.html",
        "no-extension",
        "bad\x00.pdf",
        "a" * 250 + ".pdf",
    ],
)
def test_sanitize_upload_filename_rejects_unsafe_names(raw):
    with pytest.raises(UnsupportedFilenameError):
        sanitize_upload_filename(raw)


def test_write_stream_limited_writes_all_chunks(tmp_path):
    dest = tmp_path / "out.bin"
    total = write_stream_limited([b"abc", b"", b"defg"], dest, 10)
    assert total == 7
    assert dest.read_bytes() == b"abcdefg"


def test_write_stream_limited_rejects_and_removes_partial_file(tmp_path):
    dest = tmp_path / "big.bin"
    with pytest.raises(FileTooLargeError):
        write_stream_limited([b"12345", b"678901"], dest, 8)
    assert not dest.exists()


def test_write_stream_limited_accepts_exact_limit(tmp_path):
    dest = tmp_path / "exact.bin"
    assert write_stream_limited(io.BytesIO(b"12345678"), dest, 8) == 8
    assert dest.read_bytes() == b"12345678"
