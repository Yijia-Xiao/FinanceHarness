"""The `find_in_page` core tool — exact passages and table rows from a page.

`visit` hands a page to the reader model, which returns a summary; figures in a
summary can be rounded, merged across periods, or left out. This tool instead
searches the page text itself for the given words and returns the matching
lines verbatim, each with its neighbouring lines (a table row keeps the header
rows near it), so the agent quotes the page's own numbers. No model call: it is
fast and reads pages already fetched by `search` or `visit` from the cache.
"""

from __future__ import annotations

import json
import math
import re

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research.visit_fetch import http_fetch

_MAX_PASSAGES = 8
_CONTEXT_LINES = 2
_MAX_LINE_CHARS = 1500
_MAX_OUTPUT_CHARS = 9000
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
        "how",
        "much",
        "many",
        "did",
        "does",
        "do",
        "total",
    ]
)

_DESCRIPTION = (
    "Search the text of a web page or SEC filing for words or phrases and return"
    " the matching passages and table rows VERBATIM (with surrounding lines and"
    " the page's own numbers), instead of a summary. Use it to pull an exact"
    " figure, table row, or disclosure from a long document — e.g. url=<10-K URL>,"
    " terms=['total revenue', 'subscription revenue']. Several terms are searched"
    " at once; a passage matching more of them ranks higher. The page is added to"
    " the bibliography; cite it as [N]."
)


class FindInPageRequest(BaseModel):
    """Input for an exact in-document search."""

    url: str = Field(Ellipsis, description="The page or filing URL to search.")
    terms: list[str] = Field(
        Ellipsis,
        description=(
            "Words or short phrases to find, e.g. ['net revenue retention',"
            " 'remaining performance obligations']."
        ),
    )
    max_passages: int | None = Field(
        None, description=f"How many passages to return (default {_MAX_PASSAGES})."
    )

    @field_validator("terms", mode="before")
    @classmethod
    def _wrap_single(cls, v):
        # Models send a list, a JSON-encoded list ('["EBITDA", "rent"]'), or a
        # comma/semicolon-joined string; each list element may itself be one.
        items = v if isinstance(v, list) else [v]
        out: list[str] = []
        for item in items:
            if not isinstance(item, str):
                out.append(str(item))
                continue
            s = item.strip()
            if s.startswith("["):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, list):
                        out.extend(str(x).strip() for x in parsed if str(x).strip())
                        continue
                except ValueError:
                    pass
            parts = [p.strip().strip("[]'\"").strip() for p in re.split(r"[;,\n]", s)]
            out.extend(p for p in parts if p)
        return out or v

    @field_validator("url", mode="before")
    @classmethod
    def _first_url(cls, v):
        if isinstance(v, list) and v:
            return str(v[0])
        return v


def _words(s):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9.\-']*", s.lower()) if w not in _STOPWORDS]


def _score_lines(lines, terms):
    """Score each line: phrase hits weigh most, then distinct rare words."""
    low = [ln.lower() for ln in lines]
    phrases = [t.lower().strip() for t in terms if t.strip()]
    words = sorted({w for t in phrases for w in _words(t)})
    n = max(len(lines), 1)
    pats = {w: re.compile(rf"(?<![a-z0-9]){re.escape(w)}s?(?![a-z0-9])") for w in words}
    df = {w: sum(1 for ln in low if pats[w].search(ln)) for w in words}
    idf = {w: math.log((n + 1) / (df[w] + 1)) + 1.0 for w in words if df[w]}
    scores = []
    for ln in low:
        s = 0.0
        for p in phrases:
            if len(p) > 2 and p in ln:
                s += 3.0 * (1 + p.count(" "))
        s += sum(v for w, v in idf.items() if pats[w].search(ln))
        if s and re.search(r"\d", ln):
            s *= 1.15  # a line with figures is usually what is wanted
        scores.append(s)
    return scores


_HEADER_RE = re.compile(
    r"(19|20)\d\d|ended|months|quarter|fiscal|in (thousands|millions|billions)",
    re.IGNORECASE,
)


def _table_header(lines, start, lookback=40):
    """The nearest line above ``start`` that reads like a table's column header.

    Such a line names periods or units. None when there is none, or when it lies
    inside the passage.
    """
    for i in range(start - 1, max(-1, start - 1 - lookback), -1):
        ln = lines[i]
        if _HEADER_RE.search(ln) and len(ln) < 300 and not re.search(r"\d{1,3},\d{3}", ln):
            return i
    return None


_CHUNK_CHARS = 600
_MAX_WINDOW_LINES = 2 * _CONTEXT_LINES + 3
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\"'•\-–—0-9$])")


def _chunk(line):
    """A long line (a paragraph flattened into one line) as sentence-sized pieces.

    Lines are scored one by one, so an unsplit paragraph of many sentences
    matches almost any set of terms and wins over the short line that holds the
    wanted figure; it is then shown cut off. Splitting at sentence ends (or at
    spaces, for a run-on line) keeps each piece about one statement long.
    """
    if len(line) <= _MAX_LINE_CHARS:
        return [line]
    pieces, cur = [], ""
    for sent in _SENTENCE_END.split(line):
        while len(sent) > _CHUNK_CHARS:
            cut = sent.rfind(" ", 0, _CHUNK_CHARS)
            cut = cut if cut > _CHUNK_CHARS // 2 else _CHUNK_CHARS
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if cur and len(cur) + 1 + len(sent) > _CHUNK_CHARS:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def page_lines(text):
    """The page's non-empty lines, long ones split into sentence-sized pieces."""
    return [p for ln in text.split("\n") if ln.strip() for p in _chunk(ln.strip())]


def find_passages(text, terms, k=_MAX_PASSAGES, skip=frozenset()):
    """The top-``k`` passages of ``text`` for ``terms``, in page order.

    Lines in ``skip`` (already shown for this page earlier in the run) are not
    used as passage anchors again, so a repeat search surfaces the next-best
    matches instead of the same passage.
    """
    lines = page_lines(text)
    scores = _score_lines(lines, terms)
    ranked = sorted(
        (i for i, s in enumerate(scores) if s > 0 and i not in skip),
        key=lambda i: -scores[i],
    )
    chosen: list[tuple[int, int]] = []
    for i in ranked:
        if len(chosen) >= k:
            break
        lo, hi = max(0, i - _CONTEXT_LINES), min(len(lines), i + _CONTEXT_LINES + 1)
        if any(lo < b and a < hi for a, b in chosen):
            # overlapping a chosen window: widen that window instead, unless that
            # would grow it past a few statements (a long paragraph split into
            # pieces would otherwise merge into one block that fills the output)
            for j, (a, b) in enumerate(chosen):
                if lo < b and a < hi:
                    if max(b, hi) - min(a, lo) <= _MAX_WINDOW_LINES:
                        chosen[j] = (min(a, lo), max(b, hi))
                    break
            continue
        chosen.append((lo, hi))
    # The output limit is applied in score order (best passages first; one that
    # does not fit is skipped, not a stop); kept passages are shown in page order.
    out, used = [], 0
    for a, b in chosen:
        body = lines[a:b]
        header = _table_header(lines, a) if any(" | " in ln for ln in body) else None
        if header:
            body = [f"[column header, line {header + 1}] {lines[header]}", *body]
        block = "\n".join(
            ln
            if len(ln) <= _MAX_LINE_CHARS
            else ln[:_MAX_LINE_CHARS]
            + " [… line cut here; search for its later words to read the rest]"
            for ln in body
        )
        if used + len(block) > _MAX_OUTPUT_CHARS and out:
            continue
        out.append((a + 1, block))
        used += len(block)
    return sorted(out), len(lines)


def _n_matching(text, terms):
    return sum(1 for s in _score_lines(page_lines(text), terms) if s > 0)


def build_find_spec(cache, *, fetcher=None):
    """Build the per-run `find_in_page` tool bound to the shared page cache."""
    fetcher = fetcher or http_fetch
    shown: dict[str, set[int]] = {}  # url -> line indexes already returned this run

    async def handler(req):
        url, url_note = cache.resolve_url(req.url)
        if cache.has_content(url):
            text = cache.get_content(url) or ""
        else:
            page = await fetcher(url)
            if not page.ok:
                raise ToolError(
                    f"could not read {url} — {page.error}. It's unread; try another source."
                )
            text = page.text
            cache.set_content(url, text)
        seen = shown.setdefault(url, set())
        passages, n_lines = find_passages(
            text, req.terms, req.max_passages or _MAX_PASSAGES, skip=frozenset(seen)
        )
        if not passages and seen and _n_matching(text, req.terms):
            raise ToolError(
                f"every passage of {url} matching {req.terms} was already shown above"
                " in this research. Use what you have, or search with different"
                " wording (the filing's own terms for the item you need)."
            )
        for line_no, block in passages:
            n = block.count("\n") + 1 - block.startswith("[column header")
            seen.update(range(line_no - 1, line_no - 1 + n))
        if not passages:
            raise ToolError(
                f"none of {req.terms} appear in {url} ({n_lines} lines). Try other"
                " wording (the filing's own terms, singular/plural, an abbreviation),"
                " or `visit` the page for an overview."
            )
        idx = cache.add_citation(url, cache.get_title(url))
        parts = [
            f"Source [{idx}]: {url} — {len(passages)} passage(s) of {n_lines} lines, verbatim:"
        ]
        for line_no, block in passages:
            parts.append(f"\n--- line {line_no} ---\n{block}")
        parts.append(
            "\nQuote figures exactly as shown; check the column headers (period,"
            " units such as thousands or millions) before using a number."
        )
        return ToolResponse(
            markdown="\n".join(parts),
            structured={"url": url, "citation_index": idx, "passages": len(passages)},
            meta={
                "passages": len(passages),
                "lines": n_lines,
                **({"clear_intent_repairs": [url_note]} if url_note else {}),
            },
        )

    return ToolSpec(
        name="find_in_page",
        display_name="find_in_page",
        tier="core",
        description=_DESCRIPTION,
        request_schema=FindInPageRequest,
        handler=handler,
        tags=("web", "research"),
    )
