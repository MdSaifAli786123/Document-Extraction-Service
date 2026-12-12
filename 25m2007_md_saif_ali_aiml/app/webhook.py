"""Webhook target checks (SSRF guard) and delivery.

A webhook URL comes from the caller, so the service must not become a proxy into its own
network. Two checks:
  * at submission: scheme, host present, and literal addresses / 'localhost' (no DNS, so
    POST /jobs stays fast);
  * at delivery: every address the host resolves to is checked again, so a name that points
    at an internal address is refused too. Redirects are not followed.
Remaining gap: a DNS answer that changes between the check and the connect (rebinding).
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import socket
from urllib.parse import urlsplit

import httpx

from app.config import get_settings
from app.logging_setup import log

logger = logging.getLogger("webhook")


def _address_ok(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_private: bool) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        return False
    if ip.is_private and not allow_private:
        return False
    return True


def check_webhook_url(url: str, allow_private: bool | None = None) -> str | None:
    """Return a reason string if the URL is refused, None if it is acceptable (no DNS lookup)."""
    allow = get_settings().webhook_allow_private if allow_private is None else allow_private
    try:
        parts = urlsplit(url)
    except ValueError:
        return "not a valid URL"
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "must be an http(s) URL with a host"
    host = parts.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return "loopback addresses are not allowed"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None  # a name: checked again after resolution at delivery time
    return None if _address_ok(ip, allow) else "internal addresses are not allowed"


async def _resolved_ok(host: str, port: int, allow_private: bool) -> bool:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    addrs = {ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos}
    return bool(addrs) and all(_address_ok(a, allow_private) for a in addrs)


async def send_webhook(url: str, payload: dict) -> None:
    allow = get_settings().webhook_allow_private
    parts = urlsplit(url)
    if check_webhook_url(url, allow) or not await _resolved_ok(
            parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), allow):
        log(logger, logging.WARNING, "webhook target refused", url=url)
        return
    for attempt in range(4):
        try:
            async with httpx.AsyncClient(timeout=15, follow_redirects=False) as c:
                r = await c.post(url, content=json.dumps(payload), headers={"Content-Type": "application/json"})
            if r.status_code < 500:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(2 ** attempt)
    log(logger, logging.WARNING, "webhook delivery failed", url=url)
