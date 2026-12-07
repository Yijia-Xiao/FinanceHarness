"""The `earnings_releases` core tool — the same items from every earnings release.

Questions about guidance history or quarterly results ("the FY guidance given
each quarter from Q4 through Q3", "beat or miss versus guidance") need one
passage from each of several quarterly press releases. Found one at a time —
search, open the 8-K cover page, open its EX-99.1, look for the line — a run
often stops after one or two releases, or takes a release for the wrong
quarter (an 8-K's dates are its filing and event dates, not the quarter it
reports). This tool lists the company's results announcements (8-K item 2.02)
filed in a date range, opens each press release, labels it with the fiscal
quarter it reports (from the company's own 10-Q / 10-K periods) and returns
the passages matching the given terms verbatim, one section per release.
"""

from __future__ import annotations

import asyncio
import datetime
import re
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.arg_coercion import CLAMP_TO_BOUNDS
from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research import filings
from financeharness.tools.research.find import find_passages
from financeharness.tools.research.guidance_table import guidance_table
from financeharness.tools.research.visit_fetch import filing_documents, http_fetch

_MAX_RELEASES = 10
_DEFAULT_PASSAGES = 3
_MAX_BLOCK_CHARS = 1600
_MAX_RELEASE_CHARS = 3200
_MAX_OUTLOOK_CHARS = 2400
_MAX_OUTPUT_CHARS = 22000
_DEFAULT_SPAN_DAYS = 400
_LATE_DAYS = 100
# Look this far past end_date for the next release to point at (a results
# release comes out within ~100 days of its quarter end).
_LATER_DAYS = 120

_DESCRIPTION = (
    "Read the same items in every quarterly earnings release a company filed"
    " in a date range: lists its results announcements (8-K item 2.02), opens"
    " each press release (EX-99.1), labels it with the fiscal quarter it"
    " reports, and returns the passages matching your terms verbatim, one"
    " section per release, oldest first. Use it for guidance history (what"
    " full-year guidance was given with each quarter's results), quarterly"
    " results series, and actual-versus-guidance comparisons, e.g."
    " ticker='XYZ', start_date='2024-10-01', end_date='2025-12-31',"
    " terms=['outlook', 'capital expenditures', 'guidance']. With 'guidance'"
    " or 'outlook' among the terms, each release's whole outlook section (every"
    " guided item) comes first. A quarter's"
    " results — and the guidance given with them — come out weeks after the"
    " quarter ends, so set end_date after the last quarter's release."
)


class EarningsReleasesRequest(BaseModel):
    """Input for reading a company's earnings releases over a date range."""

    ticker: str = Field(..., description="The company's stock ticker, e.g. 'XYZ'.")
    terms: list[str] = Field(
        ...,
        description=(
            "Words or phrases to find in each release, e.g. ['outlook',"
            " 'capital expenditures', 'new store openings']."
        ),
    )
    start_date: str | None = Field(
        None,
        description=(
            "Earliest filing date, YYYY-MM-DD (default: about 13 months before end_date)."
        ),
    )
    end_date: str | None = Field(
        None, description="Latest filing date, YYYY-MM-DD (default: today)."
    )
    max_passages: Annotated[int, CLAMP_TO_BOUNDS] = Field(
        _DEFAULT_PASSAGES, ge=1, le=6, description="Passages per release (default 3)."
    )

    @field_validator("terms", mode="before")
    @classmethod
    def _wrap_terms(cls, v):
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            parts = [p.strip().strip("'\"").strip() for p in re.split(r"[;,\n]", s)]
            return [p for p in parts if p] or [v]
        return v


def _iso(name, value):
    try:
        return datetime.date.fromisoformat(value.strip())
    except (ValueError, AttributeError):
        raise ToolError(f"{name} '{value}' is not a YYYY-MM-DD date") from None


async def _hits(params):
    """All hits for an efts query (paged; a company's 8-Ks over a year fit one page)."""
    out, offset = [], 0
    while True:
        data = await filings._get_json(filings._SEARCH_URL, {**params, "from": str(offset)})
        hits = (data.get("hits") or {}).get("hits") or []
        out += hits
        total = ((data.get("hits") or {}).get("total") or {}).get("value", 0)
        offset += len(hits)
        if not hits or offset >= total or offset >= 400:
            return out


def _periods(hits):
    """{period end date: form} for the company's 10-K / 10-Q filings."""
    out = {}
    for h in hits:
        s = h.get("_source", {})
        form, end = (s.get("form") or "").upper(), s.get("period_ending")
        if not end or form.rstrip("/A") not in ("10-K", "10-Q", "20-F", "40-F", "10-KT"):
            continue
        try:
            d = datetime.date.fromisoformat(end)
        except ValueError:
            continue
        if form.startswith("10-Q"):
            out.setdefault(d, "10-Q")
        else:
            out[d] = "10-K"
    return out


def _quarter_label(filed, periods):
    """Which fiscal period a release filed on ``filed`` reports."""
    before = [d for d in periods if d < filed]
    if not before or (filed - max(before)).days > _LATE_DAYS:
        return f"the quarter ended shortly before {filed} (its 10-Q/10-K was not found)"
    end = max(before)
    if periods[end] == "10-K":
        return f"fiscal Q4 and the full fiscal year ended {end} (10-K period)"
    fy = [d for d in periods if d < end and periods[d] == "10-K"]
    if fy:
        q = round((end - max(fy)).days / 91.3)
        if 1 <= q <= 3:
            return f"fiscal Q{q}, the quarter ended {end} (10-Q period)"
    return f"the quarter ended {end} (10-Q period)"


def _press_release_url(text):
    """The EX-99.1 (else first EX-99) link from an 8-K cover page's document list."""
    listed = [ln for ln in filing_documents(text).splitlines() if ln.startswith("- ")]
    links = []
    for ln in listed:
        label, _, href = ln[2:].rpartition(": ")
        if href.startswith("http"):
            links.append((label.lower(), href.strip()))
    for pat in (r"\b99\.1\b|ex-?99\.?1\b", r"\b99\b|ex-?99"):
        for label, href in links:
            if re.search(pat, label) or re.search(pat, href.rsplit("/", 1)[-1].lower()):
                return href
    return None


_FLS_HEAD = re.compile(
    r"^\W*(forward[- ]looking statements|cautionary (note|statement)|safe harbor)",
    re.IGNORECASE,
)


def _strip_boilerplate(text):
    """Drop the forward-looking-statements block.

    Its risk lists mention every metric (capital expenditures, store openings,
    guidance) and would outrank the release's real figures. The block runs from
    its heading up to the next short heading.
    """
    out, skipping = [], False
    for ln in text.split("\n"):
        s = ln.strip()
        if _FLS_HEAD.match(s):
            skipping = True
            continue
        if skipping:
            heading = (
                0 < len(s) < 80 and s[:1] not in "•◦-*" and not s.endswith((".", ";", ":", ","))
            )
            if not heading or "forward-looking" in s.lower():
                continue
            skipping = False
        out.append(ln)
    return "\n".join(out)


_BULLET = "•◦▪●‣-*–"
_GUIDE_TERM = re.compile(r"guid|outlook|forecast|anticipat|expect|target", re.IGNORECASE)
_OUTLOOK_HEAD = re.compile(r"\b(guidance|outlook|anticipat\w*|expects?|forecast)\b", re.IGNORECASE)


def _is_item(s):
    """A guided item: a bullet, numbered or table line."""
    return s[:1] in _BULLET or bool(re.match(r"\(?\d{1,2}[.)]\s", s)) or " | " in s


def _outlook_sections(lines):
    """(start, end) line ranges of a release's outlook or guidance lists.

    A list is a short heading or an intro ending in ':' ("2025 Guidance", "Fiscal
    2025 Outlook", "For 2025, management is anticipating the following:") followed
    by its bullet or table items, up to the first line that is neither.
    """
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        head = (
            _OUTLOOK_HEAD.search(s)
            and s[:1] not in _BULLET
            and (len(s) <= 100 or (s.endswith(":") and len(s) <= 300))
        )
        if not head:
            i += 1
            continue
        j, items, prose, size = i + 1, 0, 0, len(s)
        while j < len(lines) and size < _MAX_OUTLOOK_CHARS:
            t = lines[j].strip()
            nxt = lines[j + 1].strip() if j + 1 < len(lines) else ""
            if _is_item(t):
                items += 1
            elif t.endswith(":") or (not items and prose < 3 and len(t) > 60):
                prose += 1  # an intro sentence ("... the ranges below:")
            elif len(t) <= 60 and not t.endswith(".") and _is_item(nxt):
                prose += 1  # a sub-heading over more items ("Full Year 2025")
            else:
                break
            size += len(t) + 1
            j += 1
        if items and any(re.search(r"\d", lines[k]) for k in range(i + 1, j)):
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _trim(block):
    if len(block) <= _MAX_BLOCK_CHARS:
        return block
    return block[:_MAX_BLOCK_CHARS] + " [… cut; use find_in_page on this release for more]"


def build_releases_spec(cache, *, fetcher=None):
    """Build the per-run `earnings_releases` tool bound to the shared page cache."""
    fetcher = fetcher or http_fetch

    async def _text(url):
        if cache.has_content(url):
            return cache.get_content(url) or ""
        page = await fetcher(url)
        if not page.ok:
            return None
        cache.set_content(url, page.text)
        return page.text

    async def handler(req):
        end = _iso("end_date", req.end_date) if req.end_date else datetime.date.today()
        start = (
            _iso("start_date", req.start_date)
            if req.start_date
            else end - datetime.timedelta(days=_DEFAULT_SPAN_DAYS)
        )
        if start > end:
            raise ToolError("start_date is later than end_date")
        cik, id_note = await filings._ticker_cik(req.ticker, (start.isoformat(), end.isoformat()))
        cik = cik.zfill(10)
        base = {"ciks": cik, "dateRange": "custom"}
        later_end = min(end + datetime.timedelta(days=_LATER_DAYS), datetime.date.today())
        eight_ks, periodic = await asyncio.gather(
            _hits(
                {
                    **base,
                    "forms": "8-K",
                    "startdt": start.isoformat(),
                    "enddt": later_end.isoformat(),
                }
            ),
            _hits(
                {
                    **base,
                    "forms": "10-K,10-Q,20-F,40-F",
                    "startdt": (start - datetime.timedelta(days=500)).isoformat(),
                    "enddt": (end + datetime.timedelta(days=150)).isoformat(),
                }
            ),
        )
        releases, later = {}, {}
        for h in eight_ks:
            s = h.get("_source", {})
            accession, _, filename = h.get("_id", "").partition(":")
            if (
                "2.02" not in (s.get("items") or [])
                or (s.get("file_type") or "").upper() != (s.get("form") or "").upper()
            ):
                continue
            url = f"{filings._ARCHIVES_URL}/{int(cik)}/{accession.replace('-', '')}/{filename}"
            filed = s.get("file_date") or ""
            (later if filed > end.isoformat() else releases).setdefault(accession, (filed, url))
        if not releases:
            raise ToolError(
                f"no earnings release (8-K item 2.02) from {req.ticker} filed between"
                f" {start} and {end} — widen the dates, or use sec_filing_search."
            )
        ordered = sorted(releases.values())
        dropped = max(0, len(ordered) - _MAX_RELEASES)
        ordered = ordered[-_MAX_RELEASES:]
        periods = _periods(periodic)

        covers = await asyncio.gather(*(_text(u) for _, u in ordered))
        pr_urls = [
            (_press_release_url(t) if t else None) or u
            for t, (_, u) in zip(covers, ordered, strict=True)
        ]
        texts = await asyncio.gather(*(_text(u) for u in pr_urls))

        parts = [
            (f"{id_note}\n\n" if id_note else "")
            + f"{len(ordered)} earnings release(s) from {req.ticker.upper()} filed"
            f" {start} to {end}, oldest first"
            + (f" ({dropped} older one(s) not shown — narrow the dates)" if dropped else "")
            + "; passages verbatim:"
        ]
        for n, (filed, _) in enumerate(sorted(later.values())[:2]):
            try:
                label = _quarter_label(datetime.date.fromisoformat(filed), periods)
            except ValueError:
                continue
            which = "the next release after" if n == 0 else "the one after that, also after"
            parts.append(
                f"Not included: {which} {end}, filed {filed}, reports"
                f" {label} — set end_date to {filed} or later if you need that"
                " period's actual results (a full year's actual figures are in the"
                " year-end release)."
            )
        used, found, cited, tables = 0, 0, [], 0
        for (filed, _), url, text in zip(ordered, pr_urls, texts, strict=True):
            try:
                label = _quarter_label(datetime.date.fromisoformat(filed), periods)
            except ValueError:
                label = "period not determined"
            head = f"\n### Release filed {filed} — reports {label}"
            if text is None:
                parts.append(f"{head}\n(could not read {url})")
                continue
            idx = cache.add_citation(url, cache.get_title(url))
            cited.append(idx)
            lines = [ln for ln in _strip_boilerplate(text).split("\n") if ln.strip()]
            outlook = []
            if any(_GUIDE_TERM.search(t) for t in req.terms):
                sections = _outlook_sections(lines)
                for a, b in sections:
                    block = ("[outlook section, verbatim]\n" + "\n".join(lines[a:b]))[
                        :_MAX_OUTLOOK_CHARS
                    ]
                    table = guidance_table(
                        lines[a:b]
                    )  # every guided range as a row, with its midpoint
                    tables += bool(table)
                    outlook.append(block + ("\n" + table if table else ""))
                skip = {k for a, b in sections for k in range(a, b)}
                lines = [ln for k, ln in enumerate(lines) if k not in skip]
            passages, _ = find_passages("\n".join(lines), req.terms, req.max_passages)
            if not passages and not outlook:
                parts.append(f"{head} · [{idx}] {url}\n(none of the terms appear in this release)")
                continue
            found += 1
            body, size = [], 0
            for block in outlook:
                body.append(f"---\n{block}")  # not counted against the passages' budget
            for _, block in passages:
                block = _trim(block)
                if size + len(block) > _MAX_RELEASE_CHARS and body:
                    break
                body.append(f"---\n{block}")
                size += len(block)
            section = f"{head} · [{idx}] {url}\n" + "\n".join(body)
            if used + len(section) > _MAX_OUTPUT_CHARS:
                parts.append(
                    f"{head} · [{idx}] {url}\n"
                    "(output limit reached — use find_in_page on this release)"
                )
                continue
            parts.append(section)
            used += len(section)
        parts.append(
            "\nEach section is labelled with the quarter its release reports. Quote"
            " figures exactly; check each passage's period and units; cite as [N]."
        )
        return ToolResponse(
            markdown="\n".join(parts),
            structured={"releases": [u for u in pr_urls], "citation_indexes": cited},
            meta={"releases": len(ordered), "with_matches": found, "guidance_tables": tables},
        )

    return ToolSpec(
        name="earnings_releases",
        display_name="earnings_releases",
        tier="core",
        description=_DESCRIPTION,
        request_schema=EarningsReleasesRequest,
        handler=handler,
        tags=("sec", "filings", "research"),
    )
