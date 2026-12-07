"""The `visit` core tool: retrieve pages and extract grounded content.

For each URL: fetch (HTML via trafilatura, an SEC filing via lxml with every
table kept, PDF via pdfplumber), then run a reader-model extraction over the
page text returning ``{accessible, summary, evidence}``. Only accessible,
non-empty pages are stored and added to the citation index: paywalls /
bot-walls / empty pages are reported but never cited.

Fetch and the reader client are injectable so the tool runs offline.
The reader runs through the same provider seam using the paired reader profile
selected for the active backbone.
"""

from __future__ import annotations

import functools
import json
import re

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.config import load_runtime_config
from financeharness.runtime.tool_events import emit_tool_event, emit_tool_progress
from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research.visit_fetch import (
    SEC_DOCUMENTS_HEADING,
    fetch_notes,
    filing_documents,
    http_fetch,
)
from financeharness.tools.research.visit_reader import read_page

__all__ = ["VisitRequest", "_coerce_urls", "build_visit_spec"]

_HEADLINE_CHARS = 140  # the rail wraps, but cap so one source can't dominate

_DESCRIPTION = (
    "Fetch one or more web pages and return faithful, grounded summaries with"
    " citation markers. Accessible pages are added to the bibliography; cite"
    " them inline as [N]. Use after `search` to read the most relevant results."
)


def _split_one(s):
    """Split one string into URLs: a JSON array, or a comma/whitespace-joined run."""
    s = s.strip()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, TypeError):
            pass
    if "," in s or "\n" in s:
        urls = [p.strip() for p in re.split(r"[,\s]+", s) if p.strip().startswith("http")]
        if urls:
            return urls
    return [s]


def _coerce_urls(v):
    """Repair the URL-list shapes models actually emit.

    A lone string, a JSON-stringified array, or a comma / whitespace-joined string
    (also inside a list element).
    """
    if isinstance(v, str):
        return _split_one(v)
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            out.extend(_split_one(item) if isinstance(item, str) else [item])
        return out
    return v


class VisitRequest(BaseModel):
    """Input for fetching and reading one or more URLs."""

    urls: list[str] = Field(Ellipsis, description="One or more page URLs to fetch and read.")
    goal: str | None = Field(None, description="Optional focus for the extraction.")

    @field_validator("urls", mode="before")
    @classmethod
    def _normalize(cls, v):
        return _coerce_urls(v)


def _headline(summary):
    """A one-line takeaway from the reader summary for the live sources rail.

    The first sentence if it's a sensible length, else a truncation.
    """
    s = " ".join(summary.split())  # collapse newlines/runs
    m = re.search(r"^(.+?[.!?])(\s|$)", s)
    head = m.group(1) if m and len(m.group(1)) <= _HEADLINE_CHARS else s
    return head if len(head) <= _HEADLINE_CHARS else head[: _HEADLINE_CHARS - 1].rstrip() + "…"


_MIN_READABLE_CHARS = 1500
_ERROR_PAGE = re.compile(
    r"page not found|not found|error 404|404 error|oops|access denied|forbidden|captcha"
    r"|are you a robot|unusual traffic|request rate|subscribe to (?:continue|read)"
    r"|sign in to|log in to|enable javascript|cookies? (?:policy|consent|settings)",
    re.I,
)


def _looks_readable(text):
    """Substantive page text that does not open like an error, wall or consent page."""
    t = text or ""
    if len(t.strip()) < _MIN_READABLE_CHARS:
        return False
    return not _ERROR_PAGE.search(t[:800])


def _render(pages):
    lines: list[str] = []
    for p in pages:
        if p["accessible"]:
            lines.append(f"Source [{p['citation_index']}]: {p['url']}")
            lines.append(p["summary"])
            if p.get("evidence"):
                lines.append(f"> {p['evidence']}")
            if p.get("focused"):
                lines.append(
                    "(Long page: the reader saw only the parts matching this goal. For"
                    " other figures on it, use `find_in_page` or visit with a new goal.)"
                )
        elif p.get("reader_error"):
            # The reader itself failed (config/transport), not the page: surface it
            # distinctly so it isn't mistaken for a paywall (and so a misconfigured
            # reader is visible rather than looking like the whole web is blocked).
            lines.append(
                f"Warning: reader error on {p['url']}: {p['reader_error']}. The page was "
                "fetched but the reader could not process it (a tool/config issue, "
                "not a paywall)."
            )
        elif p.get("readable_chars"):
            lines.append(
                f"✗ read {p['url']} ({p['readable_chars']:,} characters of text): the page is"
                " readable, but the reader found nothing on it for this goal. To check for a"
                " specific figure or phrase, call `find_in_page` with the URL and the words;"
                " or visit it with a different goal."
            )
        else:
            reason = p.get("error") or "not accessible (paywall / bot-wall / empty)"
            # Anti-fabrication: a failed read is not evidence. Steer the model to
            # an alternative source rather than asserting from the snippet.
            lines.append(
                f"✗ could not read {p['url']}: {reason}. It's unread, so rely on "
                "another source or note the gap."
            )
        for note in p.get("fetch_notes") or ():
            lines.append(note)
        if p.get("documents"):
            # An 8-K's main document is a cover page; its press release is a
            # separate file. Listed even when the reader found the cover empty.
            lines.append(f"{SEC_DOCUMENTS_HEADING}\n{p['documents']}")
        lines.append("")
    if any(p["accessible"] for p in pages):
        lines.append(
            "For an exact figure, table row or passage, call `find_in_page` with the"
            " URL and the words to look for — it returns the page's text verbatim."
        )
    return "\n".join(lines).strip()


def build_visit_spec(
    cache,
    profile,
    *,
    fetcher=None,
    client=None,
    config=None,
):
    """Build the per-run `visit` tool bound to the cache + reader backbone."""
    cfg = config or load_runtime_config()
    fetcher = fetcher or functools.partial(http_fetch, sec_user_agent=cfg.fetch.sec_user_agent)

    async def handler(req):
        pages: list[dict] = []
        total = len(req.urls)
        url_notes: list[str] = []
        for i, raw_url in enumerate(req.urls):
            try:
                url, note = cache.resolve_url(raw_url)
            except ToolError as err:
                pages.append(
                    {
                        "url": str(raw_url),
                        "accessible": False,
                        "citation_index": None,
                        "summary": "",
                        "error": str(err),
                    }
                )
                continue
            if note:
                url_notes.append(note)
            tag = f"({i + 1}/{total}) " if total > 1 else ""
            short = url.split("://")[-1][:42]
            if cache.has_content(url):
                text = cache.get_content(url) or ""
            else:
                emit_tool_progress(f"{tag}fetching {short}")
                page = await fetcher(url)
                if not page.ok:
                    pages.append(
                        {
                            "url": url,
                            "accessible": False,
                            "citation_index": None,
                            "summary": "",
                            "error": page.error,
                        }
                    )
                    continue
                text = page.text
                cache.set_content(url, text)

            emit_tool_progress(f"{tag}reading {short}")
            reader = await read_page(profile, text, goal=req.goal, client=client, config=cfg)
            if reader["accessible"] and reader["summary"]:
                idx = cache.add_citation(url, cache.get_title(url))
                # Surface the source live (numbered, with a headline) so the rail
                # can render it the moment a page is read, not only at the end.
                emit_tool_event(
                    "source",
                    {
                        "index": idx,
                        "url": url,
                        "title": cache.get_title(url) or url,
                        "headline": _headline(reader["summary"]),
                    },
                )
                pages.append(
                    {
                        "url": url,
                        "accessible": True,
                        "citation_index": idx,
                        "summary": reader["summary"],
                        "evidence": reader.get("evidence", ""),
                        "documents": filing_documents(text),
                        "focused": reader.get("focused", False),
                        "fetch_notes": fetch_notes(text),
                    }
                )
            else:
                pages.append(
                    {
                        "url": url,
                        "accessible": False,
                        "citation_index": None,
                        "summary": reader.get("summary", ""),
                        "error": reader.get("error"),
                        "reader_error": reader.get("reader_error"),
                        "documents": filing_documents(text),
                        "fetch_notes": fetch_notes(text),
                        # The reader may decline a real page because nothing on it fit
                        # the goal; that must not be reported as a paywall.
                        "readable_chars": (
                            len(text)
                            if not reader.get("reader_error") and _looks_readable(text)
                            else 0
                        ),
                    }
                )

        cited = sum(1 for p in pages if p["accessible"])
        return ToolResponse(
            markdown=_render(pages) or "No pages could be read.",
            structured={"pages": pages, "cited": cited},
            meta={
                "visited": len(pages),
                "cited": cited,
                **({"clear_intent_repairs": url_notes} if url_notes else {}),
            },
        )

    return ToolSpec(
        name="visit",
        display_name="visit",
        tier="core",
        description=_DESCRIPTION,
        request_schema=VisitRequest,
        handler=handler,
        tags=("web", "research"),
    )
