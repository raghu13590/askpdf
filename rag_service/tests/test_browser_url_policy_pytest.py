import importlib.util
import os
import socket
from pathlib import Path

import pytest

_REPO_ROOT = Path(os.environ.get("ASKPDF_REPO_DIR", Path(__file__).resolve().parents[2]))
_POLICY_PATH = _REPO_ROOT / "browser_capture" / "service" / "url_policy.py"
_spec = importlib.util.spec_from_file_location("browser_capture_url_policy", _POLICY_PATH)
assert _spec and _spec.loader
_url_policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_url_policy)
BrowserUrlPolicyError = _url_policy.BrowserUrlPolicyError
validate_navigation_url = _url_policy.validate_navigation_url


def test_validate_navigation_url_accepts_https(monkeypatch):
    def _public_example_com(host, port, *args, **kwargs):
        if host == "example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        raise socket.gaierror(f"unexpected host in test: {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _public_example_com)
    assert validate_navigation_url("https://example.com/path") == "https://example.com/path"


def test_validate_navigation_url_rejects_about_blank():
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("about:blank")
    assert exc.value.code == "browser_capture_blank_page"


def test_validate_navigation_url_rejects_localhost():
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("http://localhost:3000/")
    assert exc.value.code == "browser_url_blocked"


def test_validate_navigation_url_blocks_arxiv_cloud_mapping_by_default(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.delenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", raising=False)

    def _arxiv_mapped(host, port, *args, **kwargs):
        if host == "arxiv.org":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.128.7", port))]
        raise socket.gaierror(f"unexpected host: {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _arxiv_mapped)
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://arxiv.org/abs/1706.03762")
    assert exc.value.code == "browser_url_blocked"


def test_validate_navigation_url_allows_cloud_mapping_with_opt_in_cidr(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "198.18.0.0/15")

    def _arxiv_mapped(host, port, *args, **kwargs):
        if host == "arxiv.org":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.128.7", port))]
        raise socket.gaierror(f"unexpected host: {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _arxiv_mapped)
    assert validate_navigation_url("https://arxiv.org/abs/1706.03762") == "https://arxiv.org/abs/1706.03762"


def test_validate_navigation_url_still_blocks_literal_cloud_ip_with_allowlist(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "198.18.0.0/15")
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("http://198.18.128.7/")
    assert exc.value.code == "browser_url_blocked"


def test_validate_navigation_url_still_blocks_private_resolution_with_allowlist(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "198.18.0.0/15")

    def _private(host, port, *args, **kwargs):
        if host == "example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port))]
        raise socket.gaierror(f"unexpected host: {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _private)
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://example.com/")
    assert exc.value.code == "browser_url_blocked"


def test_validate_navigation_url_rejects_benchmark_supernet_allowlist(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "198.16.0.0/14")

    def _public(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _public)
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://example.com/")
    assert exc.value.code == "browser_url_policy_misconfigured"


def test_validate_navigation_url_fails_closed_on_invalid_ipv6_allowlist_entry(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "not-valid-ipv6::/64")
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://example.com/")
    assert exc.value.code == "browser_url_policy_misconfigured"


def test_validate_navigation_url_fails_closed_on_invalid_allowlist_cidr(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "not-a-cidr")
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://example.com/")
    assert exc.value.code == "browser_url_policy_misconfigured"


@pytest.mark.parametrize(
    "cidr",
    [
        "0.0.0.0/0",
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "::1/128",
        "fe80::/10",
        "fc00::/7",
    ],
)
def test_validate_navigation_url_rejects_forbidden_allowlist_cidrs(monkeypatch, cidr):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", cidr)

    def _public(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _public)
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://example.com/")
    assert exc.value.code == "browser_url_policy_misconfigured"


def test_validate_navigation_url_accepts_benchmark_subnet_allowlist(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "198.18.128.0/24")

    def _arxiv_mapped(host, port, *args, **kwargs):
        if host == "arxiv.org":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.128.7", port))]
        raise socket.gaierror(f"unexpected host: {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _arxiv_mapped)
    assert validate_navigation_url("https://arxiv.org/abs/1706.03762") == "https://arxiv.org/abs/1706.03762"


def test_validate_navigation_url_blocks_loopback_resolution_even_with_allowlist(monkeypatch):
    _url_policy.reset_allowed_resolved_cidr_cache_for_tests()
    monkeypatch.setenv("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS", "198.18.0.0/15")

    def _loopback(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _loopback)
    with pytest.raises(BrowserUrlPolicyError) as exc:
        validate_navigation_url("https://example.com/")
    assert exc.value.code == "browser_url_blocked"