"""Goal-focused view of a long page for the `visit` reader.

A 10-K runs to 150k+ tokens; handed whole to the reader model, nearly all of
that is read to answer one goal ("revenue and cost of revenue for fiscal
2024"), and a small reader loses track in so long a prompt. A page longer than
``FOCUS_MIN_CHARS`` is cut into blocks of lines; the reader sees the page's
opening (cover: company, period) and the blocks that best match the goal's
words, in page order, with skipped stretches marked. Pages up to that length
are read whole, as before. `find_in_page` still searches the full text.
"""

from __future__ import annotations

import math
import re

FOCUS_MIN_CHARS = 60_000  # about 15k tokens; shorter pages are read whole
FOCUS_BUDGET_CHARS = 50_000
_BLOCK_CHARS = 2_500
_HEAD_CHARS = 5_000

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
        "any",
        "all",
        "also",
        "find",
        "extract",
        "get",
        "information",
        "details",
        "data",
        "figures",
        "figure",
        "amount",
        "amounts",
        "company",
        "company's",
        "their",
        "they",
        "about",
        "including",
        "include",
        "report",
        "reported",
        "disclosed",
        "disclosure",
        "page",
        "document",
        "filing",
    ]
)
# Words a goal uses for a line item that filings often name differently.
_ALIASES = {
    "revenue": ("revenues", "net sales", "sales"),
    "revenues": ("revenue", "net sales", "sales"),
    "sales": ("revenue", "revenues"),
    "income": ("earnings",),
    "earnings": ("income",),
    "profit": ("income", "earnings"),
    "capex": ("capital expenditures", "purchases of property"),
    "inventory": ("inventories",),
    "inventories": ("inventory",),
    "equity": ("stockholders", "shareholders"),
    "debt": ("borrowings", "notes"),
    "cogs": ("cost of sales", "cost of revenue", "cost of goods sold"),
    "eps": ("per share",),
    "headcount": ("employees",),
    "employees": ("headcount",),
}


def _terms(goal):
    words = [
        w
        for w in re.findall(r"[a-z0-9][a-z0-9.\-']*[a-z0-9]|[a-z0-9]", goal.lower())
        if w not in _STOPWORDS and len(w) > 1
    ]
    terms = set(words)
    for w in words:
        terms.update(_ALIASES.get(w, ()))
    phrases = {f"{a} {b}" for a, b in zip(words, words[1:], strict=False)}
    return sorted(terms), sorted(phrases)


def _blocks(lines):
    """Consecutive lines grouped into blocks of about ``_BLOCK_CHARS``.

    A block ending inside a table runs on (up to twice the size) so a table's
    rows and its header stay together.
    """
    blocks: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for ln in lines:
        cur.append(ln)
        size += len(ln) + 1
        in_table = " | " in ln
        if size >= _BLOCK_CHARS and (not in_table or size >= 2 * _BLOCK_CHARS):
            blocks.append(cur)
            cur, size = [], 0
    if cur:
        blocks.append(cur)
    return blocks


def focus_page(text, goal):
    """``(view, focused)``: the text the reader sees, and whether it was cut."""
    if len(text) <= FOCUS_MIN_CHARS or not (goal or "").strip():
        return text, False
    terms, phrases = _terms(goal)
    if not terms:
        return text, False
    # The list of documents filed with an SEC filing stays whole, at the end.
    from financeharness.tools.research.visit_fetch import SEC_DOCUMENTS_HEADING

    body, sep, listed = text.partition(f"\n\n{SEC_DOCUMENTS_HEADING}\n")
    tail = f"{sep}{listed}" if sep else ""
    blocks = _blocks(body.split("\n"))
    low = ["\n".join(b).lower() for b in blocks]
    pats = {t: re.compile(rf"(?<![a-z0-9]){re.escape(t)}s?(?![a-z0-9])") for t in terms}
    n = len(blocks)
    df = {t: sum(1 for s in low if pats[t].search(s)) for t in terms}
    idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in terms if df[t]}
    scores = []
    for s in low:
        sc = 0.0
        for t, w in idf.items():
            hits = len(pats[t].findall(s))
            if hits:
                sc += w * (1.0 + math.log(hits))
        sc += sum(2.0 for p in phrases if p in s)
        scores.append(sc)

    keep: set[int] = set()
    used = 0
    for i, _block in enumerate(blocks):  # the opening: cover page, period, units
        if used >= _HEAD_CHARS:
            break
        keep.add(i)
        used += len(low[i]) + 1
    budget = FOCUS_BUDGET_CHARS - len(tail)
    for i in sorted(range(n), key=lambda i: -scores[i]):
        if scores[i] <= 0 or used >= budget:
            break
        for j in (i, i + 1) if " | " in blocks[i][-1] else (i,):
            if j < n and j not in keep and used + len(low[j]) <= budget:
                keep.add(j)
                used += len(low[j]) + 1

    out: list[str] = [
        f"[Long document of {len(text):,} characters. Shown: its opening and the"
        " parts that best match the research goal, in page order; skipped"
        " stretches are marked.]"
    ]
    skipped = 0
    for i, b in enumerate(blocks):
        if i in keep:
            if skipped:
                out.append(f"[… {skipped:,} characters skipped …]")
                skipped = 0
            out.append("\n".join(b))
        else:
            skipped += len(low[i]) + 1
    if skipped:
        out.append(f"[… {skipped:,} characters skipped …]")
    return "\n".join(out) + tail, True
