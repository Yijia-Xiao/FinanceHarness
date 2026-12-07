"""A small table of the guided items in an earnings release's outlook section.

An outlook section states each guided item in its own sentence ("Total revenues
are estimated to be between $1.2 billion and $1.3 billion. Capital expenditures
are estimated to be $90 million to $110 million."). A ratio of two guided items
needs both midpoints; read from prose, the model often pairs one guided figure
with an actual one instead. This lists every guided range the section states as
a row: item, period, low, high, midpoint. The verbatim section stays above it.
"""

from __future__ import annotations

import re

HEADER = "[guidance table from the section above: item | period | low | high | midpoint]"
_MAX_ROWS = 16

_SCALE = r"(?:billion|million|thousand|bn|mm|[BMK](?![A-Za-z]))"
# One value: optional $, a number, optional scale word, optional %.
_VAL = (
    r"(?P<{n}cur>\$)?\s?(?P<{n}num>\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<{n}scale>" + _SCALE + r"))?(?:\s?(?P<{n}pct>%|percent\b))?"
)
_RANGE = re.compile(
    _VAL.format(n="a") + r"\s*(?:to|and|-|–|—)\s*" + _VAL.format(n="b"),
    re.IGNORECASE,
)
_PRIOR = re.compile(
    r"(?:\b(?:prior|previous(?:ly)?|was|were)\b[^.;]{0,40}|\bfrom\s*)$", re.IGNORECASE
)
_PRIOR_AFTER = re.compile(r"^\s*(?:previously|prior)\b", re.IGNORECASE)
_NAME_END = re.compile(
    r"\s+(?:(?:is|are|was|were)\b|remains?\b|now\b|expect\w*\b|estimat\w*\b|project\w*\b"
    r"|anticipat\w*\b|guid\w*\b|outlook\b|forecast\w*\b|target\w*\b|to (?:be|increase|decrease|grow|decline)\b"  # noqa: E501
    r"|of\s+(?=[$\d~(]|approximately|about|between)|between\b|in the range\b|range\b)",
    re.IGNORECASE,
)
_QUARTER_WORDS = r"Q[1-4]|first|second|third|fourth"
_QUARTER = r"(?:" + _QUARTER_WORDS + r")"
_ENDING = r"(?:\s+(?:ending|ended)\s+[A-Z][a-z]+\s+\d{1,2},)?"
_PERIOD = re.compile(
    r"\b(?P<qq>[1-4]Q\s?\d{2}(?:\d{2})?)\b|\b(?:(?P<q>"
    + _QUARTER
    + r")(?:\s+quarter)?(?:\s+of)?(?:\s+fiscal)?(?:\s+year)?"
    + _ENDING
    + r"\s+"
    r"|(?P<fy>full[- ]year|fiscal(?:\s+year)?|FY)"
    + _ENDING
    + r"\s*)?(?P<y>(?:19|20)\d{2}|FY\s?\d{2})\b",
    re.IGNORECASE,
)
_EXPECTS = re.compile(
    r"\b(?:expects?|anticipates?|projects?|estimates?|forecasts?)\s+(?P<x>.+?)\s+to\s+(?:be|decline|increase|grow|decrease|range)\b",
    re.IGNORECASE,
)
_VERB_LEAD = re.compile(
    r"^(?P<pre>.{0,40}?\s)?(?:initiates|raises|raising|maintains|reaffirms|updates|lowers|narrows|increases|"
    r"reduces|provides|issues|introduces)\s+(?:(?:the\s+)?(?:midpoint|(?:low|high|upper|lower)\s+end)\s+of\s+)?(?:its\s+)?",
    re.IGNORECASE,
)
_SENTENCE = re.compile(
    r"(?<=[.;])\s+(?=[A-Z])"
    r"|,?\s+and\s+(?=[A-Z][^.,]{0,60}?\b(?:is|are)\s+(?:now\s+)?(?:estimat|expect|project|anticipat))"  # noqa: E501
)
_FOOTNOTE = re.compile(r"(?<=[A-Za-z&]{2})\d\b|,\d\b|\s*\((?:\d|[a-z])\)")
_VERB_ITS = re.compile(
    r"^(?P<s>.+?)\s+(?:is|are)\s+\w+ing\s+(?:its\s+|the\s+)?(?P<x>.+?)\s+guidance\b", re.IGNORECASE
)
_NAME_TAIL = re.compile(
    r"(,\s*which\b.*|\s+(?:for|in)\s+(?:the\s+)?(?:"
    + _QUARTER_WORDS
    + r"|full[- ]year|fiscal|FY|(?:19|20)\d{2}).*)$",  # noqa: E501
    re.IGNORECASE,
)
_PRONOUN = {
    "this",
    "these",
    "that",
    "it",
    "we",
    "which",
    "they",
    "the company",
    "management",
    "approximately",
    "about",
    "around",
    "roughly",
    "up",
    "down",
}
_EDGE = re.compile(
    r"\bat the (?:high|low|upper|lower)(?:er)? end\b|\bat (?:least|most)\b", re.IGNORECASE
)  # noqa: E501


def _period(text):
    m = _PERIOD.search(text)
    if not m:
        return ""
    if m.group("qq"):
        return m.group("qq").upper().replace(" ", "")
    y = m.group("y").upper().replace(" ", "")
    if m.group("q"):
        q = m.group("q").lower()
        q = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}.get(q, q.upper())
        return f"{q} {y}"
    if m.group("fy") and not y.startswith("FY"):
        return f"FY {y}"
    return y


_MULT = {
    "": 1,
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "m": 1e6,
    "mm": 1e6,
    "billion": 1e9,
    "b": 1e9,
    "bn": 1e9,
}


def _value(m, n):
    return (
        m.group(f"{n}cur") or "",
        m.group(f"{n}num"),
        (m.group(f"{n}scale") or "").lower(),
        "%" if m.group(f"{n}pct") else "",
    )


def _fmt(cur, num, scale, pct):
    return f"{cur}{num}{' ' + scale if scale else ''}{pct}"


def _num(x):
    return f"{x:.4f}".rstrip("0").rstrip(".")


def _range(m):
    """(low, high, midpoint) as text for one matched range, or None.

    None when its two sides are not one quantity ("34.9% to $342.8 million",
    "2024 to 2025").
    """
    a, b = _value(m, "a"), _value(m, "b")
    if (a[0] or b[0]) and (a[3] or b[3]):
        return None  # "$" on one side, "%" on the other
    if a[3] and not b[3]:
        return None
    if not any(a[0] + a[2] + a[3] + b[0] + b[2] + b[3]) and all(
        re.fullmatch(r"(19|20)\d{2}", x[1]) for x in (a, b)
    ):
        return None  # a span of years
    # The low side may leave the unit to the high side ("35 to 40%", "$1.2 to $1.3 billion").
    cur, pct = a[0] or b[0], b[3]
    sa, sb = a[2] or b[2], b[2] or a[2]
    lo = float(a[1].replace(",", "")) * _MULT[sa]
    hi = float(b[1].replace(",", "")) * _MULT[sb]
    if lo > hi or hi == 0:
        return None
    mid = _num((lo + hi) / 2 / _MULT[sb])
    if "," in a[1] + b[1]:
        whole, _, frac = mid.partition(".")
        mid = f"{int(whole):,}" + (f".{frac}" if frac else "")
    return (_fmt(cur, a[1], sa, pct), _fmt(cur, b[1], sb, pct), _fmt(cur, mid, sb, pct))


def _row(sentence, default_period):
    """(item, period, low, high, midpoint) for the guided range a sentence states.

    None when it states none. Prior ranges ("up from the prior range of ...",
    "from 5% to 7% to 6% to 8%") are skipped in favour of the new one.
    """
    ranges = [(m, r) for m in _RANGE.finditer(sentence) if (r := _range(m))]
    if not ranges:
        return None
    pick = None
    for k, (m, r) in enumerate(ranges):
        before = sentence[: m.start()]
        nxt = ranges[k + 1] if k + 1 < len(ranges) else None
        if nxt and re.fullmatch(
            r"(?:\w+\s+)?to(?:\s+an?)?", sentence[m.end() : nxt[0].start()].strip(), re.IGNORECASE
        ):  # noqa: E501
            pick = nxt  # "from 24% to 28% to 30% to 34%": the second range is the new one
            break
        if _PRIOR.search(before[-60:]) or _PRIOR_AFTER.match(sentence[m.end() :]):
            continue  # a prior range ("previously $5 to $6 million", "up from the prior range of")
        pick = (m, r)
        break
    if pick is None:
        return None
    m, (low, high, mid) = pick
    later = [x for x, _ in ranges if x.start() >= m.end()]
    after = sentence[m.end() : later[0].start() if later else len(sentence)]
    after = re.split(
        r"\b(?:compared|versus|vs\b|over|than|from)\b", after, maxsplit=1, flags=re.IGNORECASE
    )[0]
    head = sentence[: m.start()]
    if _EDGE.search(head):
        return None  # "at the higher end of", "at least": not a range to average
    its = _VERB_ITS.match(head)  # "X is raising its full-year revenue guidance from"
    cut = _NAME_END.search(head)
    exp = _EXPECTS.search(head)  # "the Company expects segment revenue to grow 5% to 7%"
    name = (
        f"{its['s']} {its['x']}"
        if its
        else exp["x"]
        if exp
        else head[: cut.start()]
        if cut
        else head
    )
    if re.match(r"(as|in|for|with|given|based on)\b", name, re.IGNORECASE):
        name = name.rsplit(",", 1)[-1]  # "As a result, the Company ..."
    name = re.sub(r"\s+", " ", _FOOTNOTE.sub("", name)).strip(" ,:;-–•")
    name = _VERB_LEAD.sub(lambda v: v["pre"] or "", name, count=1)
    name = _NAME_TAIL.sub("", name).strip(" ,:;-–•")
    name = re.sub(r"^(?:an?|the)\s+|\s+of$", "", name, flags=re.IGNORECASE)
    if (
        not name
        or name.lower() in _PRONOUN
        or len(name) > 90
        or not re.search(r"[A-Za-z]{2}", name)
    ):
        return None
    name = name[:1].upper() + name[1:]
    return (name, _period(after) or _period(head) or default_period or "not stated", low, high, mid)


def _is_item(s):
    return s[:1] in "•◦▪●‣-*–" or bool(re.match(r"\(?\d{1,2}[.)]\s", s))


def guidance_rows(section_lines):
    """Rows for an outlook section given as lines (heading first)."""
    if not section_lines:
        return []
    default = _period(section_lines[0])
    for ln in section_lines[1:]:
        if default or _is_item(ln.strip()):
            break
        # "The Company is providing updated guidance for 2025." A dated "As of
        # May 31," is not the period.
        default = _period(
            re.sub(
                r"\b(?:as of|on)\s+[A-Z][a-z]+\.?\s+\d{1,2},\s+\d{4}", "", ln, flags=re.IGNORECASE
            )
        )
    rows, seen = [], set()
    for ln in section_lines:
        s = ln.strip().lstrip("•◦▪●‣-*–| ")
        if " | " in s:
            # a table: its columns (periods, prior actuals) can't be read reliably
            # as one range
            continue
        sub = default
        if ((len(s) <= 60 and not s.endswith((".", ";"))) or s.endswith(":")) and _period(s):
            default = sub = _period(s)  # a sub-heading ("Full Year 2025")
        for sentence in _SENTENCE.split(s):
            row = _row(sentence, sub)
            if row and row not in seen:
                seen.add(row)
                rows.append(row)
    return rows[:_MAX_ROWS]


def guidance_table(section_lines):
    """The table as text, or "" when the section states no guided range."""
    rows = guidance_rows(section_lines)
    if not rows:
        return ""
    return "\n".join([HEADER] + [" | ".join(r) for r in rows])
