"""Check that a draft's inputs meet the qualifiers the question puts on them.

Failure it addresses (pass/fail comparison of tries of the same questions): the
question qualifies an input ("excluding X", "from continuing operations", "as
reported on the cover page", "for the fiscal year ended <date>", "diluted",
"adjusted"), the tools offer several candidate values for it (an XBRL total and
the note that breaks out a component, an original and a restated filing, a
balance-sheet and a cover-page share count, a fiscal-year label and a period end
date), and the model takes the first headline value. Passing tries of the same
question picked the value that meets the qualifier.

Once per run, when the question carries such qualifiers and the draft states
figures, the model is asked to show for each input which value it used, where it
came from and how it meets the qualifiers, and to fix any input that does not.
Nothing is deleted; an empty or cut-off reply leaves the draft standing.

The agent runs this check only when `checks.input_check` is true in the runtime
config (or `FH_INPUT_CHECK=1`); it is off by default.
"""

from __future__ import annotations

import re

__all__ = ["question_qualifiers", "wants_check", "INPUT_CHECK_PROMPT", "input_check_prompt"]

_MAX_QUALIFIERS = 4
_TAIL_WORDS = 8

# Only qualifiers that choose between several values the tools commonly offer
# for the same input trigger the check: an exclusion (a reported total still
# holds the excluded component), a named basis (the filing for the period and a
# later one that restates it can differ, either way round), a named location
# ("as reported on <statement>") and a point within a guidance range. Period
# labels, as-of dates, share bases, "adjusted" and source names are left to the
# rest of the harness: checking them doubled the follow-up research on
# questions it never changed, at about a third more GPU work per try.
_KINDS = {
    "exclusion": (
        r"exclud\w*|excl\.|exclusive of|net of|other than|apart from|"
        r"includ(?:e|es|ing) only|inclusive of",
        "a reported total that still contains a component the question "
        "excludes (read the note that breaks it out)",
    ),
    # A first-reported figure is asked for: a later restatement is the miss.
    "first_reported": (
        r"as (?:originally|first|initially) (?:reported|published|stated)",
        "a later filing's restated figure where the question asks for the "
        "figure as the filing for that period first reported it",
    ),
    # A basis is named: either filing can hold it, so name the basis, not a
    # direction (the filing for the period and a later one may both present it).
    "restatement": (
        r"continuing operations|discontinued operations|restated|recast",
        "a figure on another basis than the one the question names (the "
        "filing for the period and a later filing that restates it can "
        "differ; take it from the one that presents the named basis)",
    ),
    # "as reported on/in <statement>" names where the figure sits, not a basis.
    "location": (
        r"as reported",
        "a figure taken from another statement, section or document than "
        "the one the question names",
    ),
    "guidance": (
        r"midpoint|mid-point|low end|high end",
        "a single guidance figure where the question wants a point of the "
        "range (take each range's stated low and high)",
    ),
}
_QUALIFIER = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v[0]})" for k, v in _KINDS.items()) + r")\b",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[.;:?!()\n]|,\s|\band\b|\bthen\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d")


def _matches(question):
    """(phrase, kind) for each qualifier, quoted with its following words."""
    out: list[tuple[str, str]] = []
    for m in _QUALIFIER.finditer(question or ""):
        kind = m.lastgroup
        rest = question[m.end() :]
        end = _CLAUSE_END.search(rest)
        tail = rest[: end.start()] if end else rest
        words = tail.split()[:_TAIL_WORDS]
        phrase = " ".join([m.group(0), *words]).strip()
        low = phrase.lower()
        if any(low in p.lower() for p, _ in out):
            continue  # already quoted as part of a longer qualifier
        out = [(p, k) for p, k in out if p.lower() not in low]
        out.append((phrase, kind))
        if len(out) >= _MAX_QUALIFIERS:
            break
    return out


def question_qualifiers(question):
    """The question's value-choosing qualifiers, each quoted with its following words."""
    return [p for p, _ in _matches(question)]


def wants_check(question, draft):
    """True when the question qualifies its inputs and the draft states figures."""
    return bool(_matches(question)) and bool(_NUMBER.search(draft or ""))


INPUT_CHECK_PROMPT = """\
Before this answer is final, confirm each input meets the question's \
qualifiers: {qualifiers}. Common miss: {misses}. For each affected input, state \
the value used and its source. Use the tools only for an input that does not \
meet a qualifier, then recompute with `calc`. Then write the complete final \
answer again."""


def input_check_prompt(question):
    """The check message for this question's qualifiers."""
    found = _matches(question)
    kinds = list(dict.fromkeys(k for _, k in found))
    return INPUT_CHECK_PROMPT.format(
        qualifiers="; ".join(f'"{p}"' for p, _ in found),
        misses="; ".join(_KINDS[k][1] for k in kinds),
    )
