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
# A missing page is an answer, not content: sites (sec.gov included) send a
# 404 status with a full "page not found" page, which used to be read and
# searched as if it were the requested document.
_NOT_FOUND_STATUS = frozenset({404, 410})
_FETCH_BACKOFF_S = 1.5


async def _parse(fn, *args):
    """Run a native parser on the single parse worker."""
    loop = asyncio.get_running_loop()
    return await asyncio.wait_for(
        loop.run_in_executor(_PARSE_POOL, fn, *args), timeout=_PARSE_TIMEOUT_S
    )


# pdfplumber keeps each page's layout (table columns) but reads about ten
# pages a second; a 250-page annual report then ran past _PARSE_TIMEOUT_S and
# the whole document was lost as "TimeoutError". It now reads with layout for
# this long, and the remaining pages are read as plain text by pdfium (the
# renderer pdfplumber already depends on), which takes about a second.
_PDF_LAYOUT_BUDGET_S = 12.0
FETCH_NOTE_PREFIX = "(Fetch note: "


def _pdfium_pages(content, start):
    """Plain text of pages ``start``.. via pdfium; None when it cannot read them."""
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(content)
        try:
            out = []
            for i in range(start, len(doc)):
                page = doc[i]
                textpage = page.get_textpage()
                out.append(textpage.get_text_range().replace("\r\n", "\n").replace("\r", "\n"))
                textpage.close()
                page.close()
            return out
        finally:
            doc.close()
    except Exception:  # noqa: BLE001 — the layout reader's result stands
        return None


def _extract_pdf(content, layout_budget_s=None):
    import time

    import pdfplumber

    budget = _PDF_LAYOUT_BUDGET_S if layout_budget_s is None else layout_budget_s
    deadline = time.monotonic() + budget
    parts: list[str] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        total = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            if time.monotonic() > deadline:
                rest = _pdfium_pages(content, i)
                if rest is not None:
                    parts.append(
                        f"{FETCH_NOTE_PREFIX}long PDF of {total} pages: pages {i + 1}-{total}"
                        " follow as plain text, without table column layout.)"
                    )
                    parts.extend(rest)
                    break
                deadline = float("inf")
            parts.append(page.extract_text() or "")
            page.close()
    return "\n".join(parts)


def _looks_like_html(content):
    head = content[:2048].lstrip().lower()
    return head.startswith(b"<") and (b"<html" in head or b"<!doctype" in head or b"<head" in head)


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


def _not_found(url, status):
    msg = (
        f"HTTP {status}: nothing at this address (the page does not exist; the"
        " link may be guessed or mistyped), so this says nothing about what the"
        " document contains"
    )
    if _is_sec(url):
        msg += (
            ". For a filing, use the document links that sec_filing_search lists"
            " (or the filing's index page) rather than building a file name"
        )
    return msg


async def _get(url, timeout, *, retry, sec_user_agent=_SEC_USER_AGENT):
    """One GET of ``url``. A sec.gov address goes through ``sec_http`` (shared
    cache, node-wide rate limit and, with ``retry``, waiting out throttling)."""
    import httpx

    if _is_sec(url):
        from financeharness.tools.research import sec_http

        return await sec_http.get(
            url,
            headers=_headers_for(url, sec_user_agent),
            timeout=timeout,
            follow_redirects=True,
            retry=retry,
        )
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=timeout, headers=_headers_for(url, sec_user_agent)
    ) as client:
        return await client.get(url)


async def _fetch_once(url, timeout, sec_user_agent=_SEC_USER_AGENT, *, retry=True):
    """One GET -> extracted text; retryable failures carry a ``retryable:`` prefix.

    For sec.gov, ``sec_http`` has already waited out throttling and timeouts
    (unless ``retry`` is False), so those failures come back without the prefix:
    retrying them again here would only add more waits.
    """
    import trafilatura

    from financeharness.tools.research import sec_http

    waited = retry and _is_sec(url)
    try:
        resp = await _get(url, timeout, retry=retry, sec_user_agent=sec_user_agent)
        if resp.status_code in _RETRY_STATUS:
            again = "" if waited and sec_http.throttled(resp) else "retryable:"
            return FetchedPage(url=url, text="", ok=False, error=f"{again}HTTP {resp.status_code}")
        if resp.status_code in _NOT_FOUND_STATUS:
            return FetchedPage(url=url, text="", ok=False, error=_not_found(url, resp.status_code))
        ctype = resp.headers.get("content-type", "").lower()
        note = ""
        wants_pdf = "pdf" in ctype or url.lower().endswith(".pdf")
        if wants_pdf and b"%PDF-" not in resp.content[:1024] and _looks_like_html(resp.content):
            # A web page (a landing, login or "access denied" page) served at a PDF
            # address used to go to the PDF parser and fail as "No /Root object".
            wants_pdf = False
            note = (
                f"{FETCH_NOTE_PREFIX}this address returned a web page"
                f" (content type {ctype.split(';')[0] or 'unknown'}), not a PDF file.)\n"
            )
        if wants_pdf:
            text = await _parse(_extract_pdf, resp.content)
        elif _is_sec(url):
            text = await _parse(_filing_text, resp.text, str(resp.url))
        else:
            text = await _parse(trafilatura.extract, _strip_sec_envelope(resp.text))
        text = (text or "").strip()
        if not text:
            error = "retryable:no extractable content"
            if note:
                error = "the address returned a web page with no readable text, not a PDF file"
            return FetchedPage(url=url, text="", ok=False, error=error)
        return FetchedPage(url=url, text=note + text, ok=True)
    except Exception as exc:  # noqa: BLE001 (surfaced as a failed page, never raised)
        again = "" if waited and sec_http.is_timeout(exc) else "retryable:"
        return FetchedPage(
            url=url,
            text="",
            ok=False,
            error=f"{again}{type(exc).__name__}: {exc}",
        )


async def quick_fetch(url, *, timeout=8.0, sec_user_agent=_SEC_USER_AGENT):
    """Single-attempt fetch for quick search-result readability validation (a
    throttled sec.gov page is not waited for: it fails validation as before)."""
    page = await _fetch_once(url, timeout, sec_user_agent, retry=False)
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


def fetch_notes(text):
    """The fetch notes in a page's text (a non-PDF answer, a long PDF's plain part)."""
    return [
        line.strip() for line in (text or "").splitlines() if line.startswith(FETCH_NOTE_PREFIX)
    ]
