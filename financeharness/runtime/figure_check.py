"""Check the derived figures in a draft answer against the run's own numbers.

Failure it addresses: the model often works out a percentage or a multiple in
its head instead of with `calc`, and gets it slightly wrong, or its final table
contradicts the calc results it obtained. Before an answer is accepted, every
percentage and multiple the draft states is compared with the numbers the run
actually has: the question, every tool result, and exact calc results. Figures
that match none of them are sent back once for the model to compute with
`calc` or trace to a tool result. Nothing is ever deleted from the answer.

The agent runs this check only when `checks.figure_check` is true in the runtime
config (or `FH_FIGURE_CHECK=1`); it is off by default.
"""

from __future__ import annotations

import math
import re

__all__ = ["unmatched_figures", "known_numbers", "FIGURE_CHECK_PROMPT"]

# A derived figure: a percentage ("12.5%", "-3 %") or a multiple ("10.4x").
_DERIVED = re.compile(r"(?<![\w.])([-−]?\d[\d,]*(?:\.\d+)?)\s?(%|x\b|×)", re.I)
_ANY_NUMBER = re.compile(r"(?<![\w])[-−]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CITE_MARKERS = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")

_MAX_LISTED = 12

FIGURE_CHECK_PROMPT = """\
Before this answer is final: these figures in your draft don't match any number \
in the question, in a tool result, or in a `calc` result: {figures}. Each one may \
be right, but it was not computed by a tool. For each, either compute it now with \
`calc` from the source figures you found, or identify the tool result it comes \
from. Then write the complete final answer again, using the computed values."""


def _to_float(s):
    try:
        return float(s.replace(",", "").replace("−", "-"))
    except ValueError:
        return None


def known_numbers(texts, exact=()):
    """Every number appearing in ``texts`` plus the ``exact`` values."""
    out = [float(v) for v in exact if isinstance(v, (int, float)) and math.isfinite(v)]
    for t in texts:
        for m in _ANY_NUMBER.finditer(t or ""):
            v = _to_float(m.group(0))
            if v is not None:
                out.append(v)
    return out


def _shown_decimals(s):
    return len(s.split(".", 1)[1]) if "." in s else 0


def _matches(shown, value, known, as_percent):
    """True if ``value`` (as shown, with ``shown`` decimals) matches a known number.

    A percentage may be known as a percent (12.5) or as a fraction (0.125).
    Matching allows the rounding the draft's own precision implies, plus a small
    relative tolerance.
    """
    half_step = 0.5 * 10 ** (-_shown_decimals(shown))
    candidates = [value]
    if as_percent:
        candidates.append(value / 100.0)
    for k in known:
        for c, step in zip(candidates, (half_step, half_step / 100.0), strict=False):
            tol = max(step * 1.0001, abs(c) * 0.002)
            if abs(abs(k) - abs(c)) <= tol:
                return True
    return False


def unmatched_figures(draft, known):
    """Derived figures (percentages, multiples) in ``draft`` matching nothing known."""
    text = _CITE_MARKERS.sub(" ", draft or "")
    out: list[str] = []
    for m in _DERIVED.finditer(text):
        shown = m.group(1).replace("−", "-")
        v = _to_float(shown)
        if v is None or v == 0:
            continue
        unit = m.group(2)
        as_percent = unit == "%"
        # Round-number percentages and multiples (25%, 10x) are usually assumptions
        # stated in the question or conventions, not computed results.
        if v == int(v) and abs(v) in (1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 50, 75, 100):
            continue
        if _matches(shown.lstrip("-"), abs(v), known, as_percent):
            continue
        label = f"{m.group(1)}{unit}"
        if label not in out:
            out.append(label)
    return out[:_MAX_LISTED]
