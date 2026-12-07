"""Bounded public-web HTML retrieval with DNS-pinned TLS connections."""
import asyncio
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
import http.client
import ipaddress
import re
import socket
import ssl
from urllib.parse import urlsplit

MAX_BYTES = 1_000_000
MAX_CHARS = 40_000
TIMEOUT = 15


@dataclass(frozen=True)
class SourceResult:
    status: str
    text: str = ""
    reason: str = ""
    verbatim_text: str = ""
    published_date: str = ""


def normalize_text(value):
    return re.sub(r"\s+", " ", value).strip()


class ArticleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.parts = []
        self.metadata = []
        self.publication_dates = set()

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            values = dict(attrs)
            name = (values.get("property") or values.get("name") or "").lower()
            content = values.get("content", "")
            label = {"description": "Page description", "og:description": "Page description",
                     "article:published_time": "Publication date metadata", "datepublished": "Publication date metadata"}.get(name)
            if label and content:
                entry = label + ": " + content
                if entry not in self.metadata:
                    self.metadata.append(entry)
                if label == "Publication date metadata" and re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:T[^\s]*)?", content):
                    try:
                        self.publication_dates.add(date.fromisoformat(content[:10]).isoformat())
                    except ValueError:
                        pass
        if tag in {"script", "style", "nav", "header", "footer", "noscript", "svg"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "nav", "header", "footer", "noscript", "svg"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _public_addresses(host):
    addresses = []
    for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM):
        address = info[4][0]
        ip = ipaddress.ip_address(address)
        # IPv4-mapped IPv6 needs its own IPv4 classification as well.
        if (not ip.is_global or ip.is_multicast or ip.is_reserved
                or (getattr(ip, "ipv4_mapped", None) and not ip.ipv4_mapped.is_global)):
            raise ValueError("DNS returned a non-public address")
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise ValueError("No public address")
    return addresses


def _fetch_pinned(host, address, path):
    """Connect to the validated address, preserving hostname for TLS and Host."""
    connection = http.client.HTTPSConnection(host, 443, timeout=TIMEOUT)
    try:
        raw = socket.create_connection((address, 443), timeout=TIMEOUT)
        try:
            connection.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
        except Exception:
            raw.close()
            raise
        connection.request("GET", path, headers={"Host": host, "Accept": "text/html",
                           "Accept-Encoding": "identity", "User-Agent": "ClaimCheck/1.0"})
        response = connection.getresponse()
        if 300 <= response.status < 400:
            return SourceResult("unavailable", reason="Redirects are not supported.")
        if response.status in (401, 403):
            return SourceResult("blocked", reason="The site denied access.")
        if response.status == 429:
            return SourceResult("blocked", reason="The site rate-limited access.")
        if response.status != 200:
            return SourceResult("unavailable", reason=f"The source returned HTTP {response.status}.")
        if "text/html" not in response.getheader("Content-Type", "").lower():
            return SourceResult("unsupported", reason="Only HTML pages are supported.")
        if response.getheader("Content-Encoding", "identity").lower() not in ("", "identity"):
            return SourceResult("unsupported", reason="Compressed page content is not supported.")
        body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            return SourceResult("unsupported", reason="The source page is too large.")
        charset = response.headers.get_content_charset() or "utf-8"
        parser = ArticleText()
        parser.feed(body.decode(charset, errors="replace"))
        text = normalize_text(" ".join(parser.metadata + parser.parts))[:MAX_CHARS]
        verbatim = normalize_text(" ".join([m.split(": ", 1)[-1] for m in parser.metadata] + parser.parts))[:MAX_CHARS]
        published = next(iter(parser.publication_dates)) if len(parser.publication_dates) == 1 else ""
        return SourceResult("ok", text=text, verbatim_text=verbatim, published_date=published) if text else SourceResult("unavailable", reason="The page contained no readable text.")
    finally:
        connection.close()


def _read_source(url):
    try:
        if not isinstance(url, str) or len(url) > 8192 or any(ord(c) < 32 or ord(c) == 127 for c in url):
            raise ValueError("Invalid URL")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise ValueError("Only public HTTPS URLs on port 443 are supported")
        host = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        if not host or host == "localhost" or host.endswith(".localhost"):
            raise ValueError("Invalid host")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            raise ValueError("IP-literal URLs are not supported")
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        # Never resolve the hostname again after validation. This prevents a
        # DNS change between validation and connection from targeting a private IP.
        addresses = _public_addresses(host)
        for address in addresses:
            try:
                return _fetch_pinned(host, address, path)
            except (OSError, http.client.HTTPException):
                continue
        raise OSError("Unable to connect to a validated address")
    except (OSError, ValueError, UnicodeError, LookupError, http.client.HTTPException):
        return SourceResult("unavailable", reason="The public source could not be safely retrieved.")


async def read_source(url):
    try:
        return await asyncio.wait_for(asyncio.to_thread(_read_source, url), timeout=TIMEOUT + 5)
    except asyncio.TimeoutError:
        return SourceResult("unavailable", reason="The source timed out.")
