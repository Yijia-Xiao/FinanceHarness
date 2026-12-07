"""Fetch/parsing helpers for the `visit` tool.

This module owns network retrieval and native HTML/PDF text extraction. The
tool-facing module keeps orchestration and rendering concerns separate.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import io
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

from financeharness.runtime.config import FetchConfig, load_runtime_config


@dataclass
class FetchedPage:
    """Raw fetched page text or a fetch failure reason."""

    url: str
    text: str
    ok: bool
    error: str | None = None


Fetcher = Callable[[str], Awaitable[FetchedPage]]

_FETCH_TIMEOUT_S = 30.0

# Native HTML/PDF parsers (lxml via trafilatura, pdfplumber) are CPU-bound C
# extensions that corrupt the heap when run in parallel threads. Serialize every
# parse through one dedicated worker while network fetches stay concurrent.
_PARSE_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="parse")
_PARSE_TIMEOUT_S = 25.0

_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_FETCH_HEADERS = {
    "User-Agent": _BROWSER_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
# sec.gov answers a browser User-Agent with 403; its requests carry the
# declared agent from the runtime config (fetch.sec_user_agent).
_SEC_USER_AGENT = FetchConfig().sec_user_agent


@functools.cache
def runtime_sec_user_agent():
    """``fetch.sec_user_agent`` from the runtime config, read once per process.

    For sec.gov requests made by tools that are registered without a config of
    their own (sec_filing_search, sec_reported_financials, earnings_releases'
    filing search and the price tool's symbol checks).
    """
    return load_runtime_config().fetch.sec_user_agent


_RETRY_STATUS = frozenset({403, 408, 425, 429, 500, 502, 503, 504})
_FETCH_ATTEMPTS = 3
_FETCH_BACKOFF_S = 1.5


async def _parse(fn, *args):
    """Run a native parser on the single parse worker."""
    loop = asyncio.get_running_loop()
    return await asyncio.wait_for(
        loop.run_in_executor(_PARSE_POOL, fn, *args), timeout=_PARSE_TIMEOUT_S
    )


def _extract_pdf(content):
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            parts.append(page.extract_text() or "")
    return "\n".join(parts)


def _strip_sec_envelope(html):
    """The web page inside an SEC archive file.

    Exhibits such as an 8-K's press release (EX-99.1) are stored with an SGML
    envelope (``<DOCUMENT><TYPE>EX-99.1 ... <TEXT>``) ahead of ``<html>``, and
    trafilatura finds no text in the whole; from ``<html`` on it reads normally.
    """
    if html.lstrip()[:10].upper() == "<DOCUMENT>":
        start = html.lower().find("<html")
        if start > 0:
            return html[start:]
    return html


SEC_DOCUMENTS_HEADING = "Documents filed with this one (visit by URL):"
_BLOCK_TAGS = ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6")


def _is_sec(url):
    host = (urlsplit(url).hostname or "").lower()
    return host == "sec.gov" or host.endswith(".sec.gov")


def _join_cells(cells):
    """One table row as text: its cells joined by `` | ``.

    Filings put a ``$`` and a closing ``)`` or ``%`` in cells of their own; they
    are joined to the figure they belong to.
    """
    out: list[str] = []
    sign = ""
    for cell in cells:
        if not cell:
            continue
        if cell in ("$", "€", "£"):
            sign = cell
        elif out and cell in (")", "%", ")%", "%)"):
            out[-1] += cell
        else:
            out.append(sign + cell)
            sign = ""
    return " | ".join(out)


def _filing_text(html, url):
    """Plain text of an SEC filing page with every table kept.

    trafilatura treats much of a filing's tables as boilerplate: it keeps about
    half the figures in a 10-K's tables and drops the balance sheet. Here each
    table row becomes one line. The documents filed alongside this one, such as
    an 8-K's press release (EX-99.1), are listed with their URLs at the end.
    """
    from lxml import html as lxml_html

    html = re.sub(r"^\s*<\?xml[^>]*\?>", "", _strip_sec_envelope(html))
    root = lxml_html.fromstring(html)
    # Inline XBRL's hidden header holds machine-readable tags, not page text.
    for el in root.xpath("//script | //style | //*[name()='ix:header']"):
        el.drop_tree()
    folder = url.split("#")[0].rsplit("/", 1)[0] + "/"
    documents: dict[str, str] = {}
    for a in root.iter("a"):
        href = urljoin(url, a.get("href") or "").split("#")[0]
        href = href.replace("http://", "https://", 1)
        name = href[len(folder) :]
        if href.startswith(folder) and name and "/" not in name and href != url:
            row = next(a.iterancestors("tr"), None)
            cells = [a] if row is None else [c for c in row if c.tag in ("td", "th")]
            label = " ".join(" ".join(c.text_content() for c in cells).split())
            documents.setdefault(href, label[:200])
    for el in root.iter(*_BLOCK_TAGS):
        el.tail = "\n" + (el.tail or "")
    for tr in list(root.iter("tr")):
        cells = [" ".join(c.text_content().split()) for c in tr if c.tag in ("td", "th")]
        for c in list(tr):
            tr.remove(c)
        tr.text = _join_cells(cells)
        tr.tail = "\n" + (tr.tail or "")
    lines = (" ".join(line.split()) for line in root.text_content().split("\n"))
    text = "\n".join(line for line in lines if line)
    if documents:
        listed = "\n".join(f"- {label}: {href}" for href, label in documents.items())
        text += f"\n\n{SEC_DOCUMENTS_HEADING}\n{listed}"
    return text


def filing_documents(text):
    """The list of documents filed alongside a page, as `_filing_text` appends it."""
    _, sep, listed = text.rpartition(f"\n\n{SEC_DOCUMENTS_HEADING}\n")
    return listed if sep else ""


def _headers_for(url, sec_user_agent=_SEC_USER_AGENT):
    """Request headers for ``url``: the declared agent for sec.gov, else the browser's."""
    if _is_sec(url):
        return {**_FETCH_HEADERS, "User-Agent": sec_user_agent}
    return _FETCH_HEADERS


async def _fetch_once(url, timeout, sec_user_agent=_SEC_USER_AGENT):
    """One GET -> extracted text; retryable failures carry a ``retryable:`` prefix."""
    import httpx
    import trafilatura

    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=timeout, headers=_headers_for(url, sec_user_agent)
        ) as client:
            resp = await client.get(url)
        if resp.status_code in _RETRY_STATUS:
            return FetchedPage(
                url=url, text="", ok=False, error=f"retryable:HTTP {resp.status_code}"
            )
        ctype = resp.headers.get("content-type", "").lower()
        if "pdf" in ctype or url.lower().endswith(".pdf"):
            text = await _parse(_extract_pdf, resp.content)
        elif _is_sec(url):
            text = await _parse(_filing_text, resp.text, str(resp.url))
        else:
            text = await _parse(trafilatura.extract, _strip_sec_envelope(resp.text))
        text = (text or "").strip()
        if not text:
            return FetchedPage(url=url, text="", ok=False, error="retryable:no extractable content")
        return FetchedPage(url=url, text=text, ok=True)
    except Exception as exc:  # noqa: BLE001 (surfaced as a failed page, never raised)
        return FetchedPage(
            url=url,
            text="",
            ok=False,
            error=f"retryable:{type(exc).__name__}: {exc}",
        )


async def quick_fetch(url, *, timeout=8.0, sec_user_agent=_SEC_USER_AGENT):
    """Single-attempt fetch for quick search-result readability validation."""
    page = await _fetch_once(url, timeout, sec_user_agent)
    if not page.ok and (page.error or "").startswith("retryable:"):
        page = FetchedPage(url=url, text="", ok=False, error=page.error[len("retryable:") :])
    return page


async def http_fetch(url, *, timeout=_FETCH_TIMEOUT_S, sec_user_agent=_SEC_USER_AGENT):
    """Default fetcher: HTTP GET -> extracted text, retrying transient failures."""
    page = FetchedPage(url=url, text="", ok=False, error="no attempt")
    for attempt in range(_FETCH_ATTEMPTS):
        page = await _fetch_once(url, timeout, sec_user_agent)
        if page.ok or not (page.error or "").startswith("retryable:"):
            break
        if attempt < _FETCH_ATTEMPTS - 1:
            await asyncio.sleep(_FETCH_BACKOFF_S * (attempt + 1))
    if not page.ok and (page.error or "").startswith("retryable:"):
        page = FetchedPage(url=url, text="", ok=False, error=page.error[len("retryable:") :])
    return page
