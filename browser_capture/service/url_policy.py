"""SSRF-safe URL checks for in-container browser navigation."""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse


class BrowserUrlPolicyError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


_CLOUD_AGENT_RESOLVED_BLOCK = ipaddress.ip_network("198.18.0.0/15")

_FORBIDDEN_ALLOWLIST_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
)

_ALLOWED_RESOLVED_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] | None = None
_ALLOWED_RESOLVED_NETWORKS_ERROR: BrowserUrlPolicyError | None = None


def _networks_overlap(
    left: ipaddress.IPv4Network | ipaddress.IPv6Network,
    right: ipaddress.IPv4Network | ipaddress.IPv6Network,
) -> bool:
    if left.version != right.version:
        return False
    return left.subnet_of(right) or right.subnet_of(left)


def _benchmark_resolved_network(
    network: ipaddress.IPv4Network | ipaddress.IPv6Network,
) -> bool:
    """True when an explicit allowlist entry is a benchmark-CIDR subnet (not a supernet)."""
    return network.subnet_of(_CLOUD_AGENT_RESOLVED_BLOCK)


def _forbidden_allowlist_network(network: ipaddress.IPv4Network | ipaddress.IPv6Network) -> bool:
    for forbidden in _FORBIDDEN_ALLOWLIST_NETWORKS:
        if _networks_overlap(network, forbidden):
            return True
    if network.is_loopback or network.is_link_local or network.is_reserved:
        return True
    if network.is_private and not _benchmark_resolved_network(network):
        return True
    return False


def _load_allowed_resolved_networks() -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    global _ALLOWED_RESOLVED_NETWORKS, _ALLOWED_RESOLVED_NETWORKS_ERROR
    if _ALLOWED_RESOLVED_NETWORKS is not None:
        return _ALLOWED_RESOLVED_NETWORKS
    if _ALLOWED_RESOLVED_NETWORKS_ERROR is not None:
        raise _ALLOWED_RESOLVED_NETWORKS_ERROR
    raw = str(os.environ.get("BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS") or "").strip()
    if not raw:
        _ALLOWED_RESOLVED_NETWORKS = ()
        return _ALLOWED_RESOLVED_NETWORKS
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    try:
        for part in raw.split(","):
            piece = part.strip()
            if not piece:
                continue
            network = ipaddress.ip_network(piece, strict=False)
            if _forbidden_allowlist_network(network):
                raise BrowserUrlPolicyError(
                    "browser_url_policy_misconfigured",
                    f"Allowed-CIDR entry {piece!r} must not include loopback, link-local, metadata, or RFC1918 ranges.",
                )
            if _networks_overlap(network, _CLOUD_AGENT_RESOLVED_BLOCK) and not network.subnet_of(
                _CLOUD_AGENT_RESOLVED_BLOCK
            ):
                raise BrowserUrlPolicyError(
                    "browser_url_policy_misconfigured",
                    f"Allowed-CIDR entry {piece!r} must be a subnet of {_CLOUD_AGENT_RESOLVED_BLOCK}, not a supernet.",
                )
            networks.append(network)
    except BrowserUrlPolicyError as exc:
        _ALLOWED_RESOLVED_NETWORKS_ERROR = exc
        raise
    except (ValueError, TypeError) as exc:
        err = BrowserUrlPolicyError(
            "browser_url_policy_misconfigured",
            "BROWSER_CAPTURE_ALLOWED_RESOLVED_CIDRS is invalid.",
        )
        _ALLOWED_RESOLVED_NETWORKS_ERROR = err
        raise err from exc
    _ALLOWED_RESOLVED_NETWORKS = tuple(networks)
    return _ALLOWED_RESOLVED_NETWORKS


def _address_blocked(address: ipaddress.IPv4Address | ipaddress.IPv6Address, *, resolved_hostname: bool) -> bool:
    if address.is_loopback or address.is_link_local:
        return True
    if address in _CLOUD_AGENT_RESOLVED_BLOCK:
        if resolved_hostname:
            allowed = _load_allowed_resolved_networks()
            if allowed and any(address in network for network in allowed):
                return False
        return True
    if address.is_private or address.is_reserved:
        return True
    if getattr(address, "is_multicast", False):
        return True
    return False


def validate_navigation_url(url: str) -> str:
    try:
        _load_allowed_resolved_networks()
    except BrowserUrlPolicyError as exc:
        raise exc

    normalized = str(url or "").strip()
    if not normalized:
        raise BrowserUrlPolicyError(
            "browser_invalid_url",
            "A non-empty http(s) URL is required.",
        )
    if normalized.casefold().startswith("about:"):
        raise BrowserUrlPolicyError(
            "browser_capture_blank_page",
            "Internal about: pages cannot be opened.",
        )
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"}:
        raise BrowserUrlPolicyError(
            "browser_invalid_url",
            "Only http:// and https:// URLs are allowed.",
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise BrowserUrlPolicyError("browser_invalid_url", "URL must include a host.")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".localhost"):
        raise BrowserUrlPolicyError(
            "browser_url_blocked",
            "Navigation to local hostnames is blocked.",
        )
    if host in {"metadata.google.internal", "metadata"}:
        raise BrowserUrlPolicyError("browser_url_blocked", "Navigation to metadata endpoints is blocked.")
    literal = host.strip("[]")
    try:
        address = ipaddress.ip_address(literal)
    except ValueError:
        address = None
    if address is not None:
        if _address_blocked(address, resolved_hostname=False):
            raise BrowserUrlPolicyError(
                "browser_url_blocked",
                "Navigation to private or reserved addresses is blocked.",
            )
        return normalized
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise BrowserUrlPolicyError(
            "browser_invalid_url",
            f"Could not resolve host: {host}",
        ) from exc
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        resolved = ipaddress.ip_address(sockaddr[0])
        if _address_blocked(resolved, resolved_hostname=True):
            raise BrowserUrlPolicyError(
                "browser_url_blocked",
                "Navigation resolves to a private or reserved address.",
            )
    return normalized


def reset_allowed_resolved_cidr_cache_for_tests() -> None:
    global _ALLOWED_RESOLVED_NETWORKS, _ALLOWED_RESOLVED_NETWORKS_ERROR
    _ALLOWED_RESOLVED_NETWORKS = None
    _ALLOWED_RESOLVED_NETWORKS_ERROR = None