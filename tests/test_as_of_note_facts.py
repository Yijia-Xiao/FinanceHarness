"""The as-of note states the dates a question names as facts and infers nothing.

Ground truth, from made-up questions: the note says "The question names dates
up to X" (or the fiscal period), whatever today's date is. It gives no "asked
around" date (the old guess of the latest date + 90 days) and does not rule out
filings that cover later periods. A question that names no date gets no note.

From the repository root: ``python tests/test_as_of_note_facts.py`` (exit 0
when every test passes); also runs under pytest. No network access.
"""

import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from financeharness.runtime.as_of import as_of_note  # noqa: E402

_TAIL = " Use the specific dates and periods the question names exactly."


def test_named_dates_are_stated_as_a_fact():
    note = as_of_note(
        "Compare Acme Corp's FY2023 and FY2024 revenue. Assuming today's date is 2025-09-20,"
        " which year grew faster?"
    )
    assert note == (
        "## The question's date\n\nThe question names dates up to 2025-09-20." + _TAIL
    ), note


def test_fiscal_period_is_stated_as_a_fact():
    note = as_of_note("What was Acme Corp's gross margin in fiscal 2022?")
    assert note == (
        "## The question's date\n\nThe question names fiscal periods up to fiscal 2022." + _TAIL
    ), note


def test_no_inferred_as_of_date_or_excluded_filings():
    for question in (
        "What was Acme Corp's closing price on 02/27/2026?",
        "Summarize the 8-K Acme Corp filed in July 2025.",
        "What was Acme Corp's revenue in Q3 FY24?",
    ):
        note = as_of_note(question)
        assert note.startswith("## The question's date\n\nThe question names "), (question, note)
        for words in (
            "asked around",
            "written well before today",
            "are not",
            "later periods",
            "newer annual report",
            "as of 20",
        ):
            assert words not in note, (question, words, note)


def test_note_does_not_depend_on_today():
    # The old note was left out when the latest date + 90 days was not yet past.
    note = as_of_note("What will Acme Corp's dividend be on 2099-01-15?")
    assert note == (
        "## The question's date\n\nThe question names dates up to 2099-01-15." + _TAIL
    ), note


def test_question_without_dates_gets_no_note():
    assert as_of_note("What is Acme Corp's current dividend yield?") == ""


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
