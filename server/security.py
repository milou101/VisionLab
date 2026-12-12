"""URL-import safety (SSRF guard) and path helpers for a public server."""
from __future__ import annotations

import ipaddress
import posixpath
import socket
from pathlib import Path
from urllib.parse import urlparse


class UnsafeURL(ValueError):
    pass


def is_public_ip(addr: str) -> bool:
    try:
        return ipaddress.ip_address(addr).is_global
    except ValueError:
        return False


def check_url(url: str) -> str:
    """Allow only http(s) URLs whose host resolves exclusively to public IP addresses."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UnsafeURL("Only http:// and https:// links are supported.")
    if parsed.username or parsed.password:
        raise UnsafeURL("Links with embedded credentials are not supported.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise UnsafeURL("Could not resolve that web address.")
    if not infos or not all(is_public_ip(i[4][0]) for i in infos):
        raise UnsafeURL("That address is not a public internet address.")
    return parsed.geturl()


def friendly_url(url: str) -> str:
    """Turn common share links into direct-download links (best effort)."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if host.endswith("dropbox.com"):
        q = "&".join(x for x in p.query.split("&") if x and not x.startswith("dl="))
        return p._replace(query=(q + "&dl=1") if q else "dl=1").geturl()
    if host == "drive.google.com" and "/file/d/" in p.path:
        file_id = p.path.split("/file/d/")[1].split("/")[0]
        return f"https://drive.google.com/uc?export=download&id={file_id}"
    if host == "github.com" and "/blob/" in p.path:
        return p._replace(netloc="raw.githubusercontent.com", path=p.path.replace("/blob/", "/", 1)).geturl()
    return url


def safe_relpath(rel: str) -> str:
    """Validate a client-supplied relative path (no traversal, no absolute paths)."""
    rel = rel.replace("\\", "/")
    norm = posixpath.normpath(rel)
    if not rel or norm.startswith("/") or norm == ".." or norm.startswith("../") or "\x00" in rel:
        raise ValueError("invalid path")
    return norm


def inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False
