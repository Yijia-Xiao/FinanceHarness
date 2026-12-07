"""sec_filing_search lists a later annual report as a fact, and only when the
question names no year.

Ground truth, from made-up questions and a stubbed SEC full-text search (no
network access):
- a question that names no year, searched with an end_date that leaves out a
  later 10-K: the result lists that 10-K (company, form, filing date, period,
  URL) and gives no advice about which report the question wants;
- a question that names a date (e.g. "Assuming today's date is 2025-09-20"), a
  year or a fiscal period: no note, and no lookup for a later report.

From the repository root: ``python tests/test_newer_annual_note.py`` (exit 0
when every test passes); also runs under pytest.
"""

import asyncio
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from financeharness.runtime import as_of  # noqa: E402
from financeharness.tools.research import filings  # noqa: E402

_END_DATE = "2023-06-30"
_LOOKUP_START = "2023-07-01"  # the day after end_date: where a later report is looked for


def _hit(filed, period, accession):
    return {
        "_id": f"{accession}:acme-{period.replace('-', '')}.htm",
        "_source": {
            "ciks": ["0000000001"],
            "display_names": ["ACME CORP  (ACME)  (CIK 0000000001)"],
            "form": "10-K",
            "file_type": "10-K",
            "file_date": filed,
            "period_ending": period,
            "file_description": "10-K",
            "items": [],
        },
    }


_OLDER = _hit("2023-02-21", "2022-12-31", "0000000001-23-000010")
_LATER = _hit("2024-02-20", "2023-12-31", "0000000001-24-000012")


def _search(question):
    """(markdown, later-report lookups made) for one 10-K search under ``question``."""
    lookups = []

    async def fake_get_json(_url, params):
        if params and params.get("startdt") == _LOOKUP_START:
            lookups.append(params)
            hits = [_LATER]
        else:
            hits = [_OLDER]
        return {"hits": {"total": {"value": len(hits), "relation": "eq"}, "hits": hits}}

    saved = filings._get_json
    filings._get_json = fake_get_json
    as_of.set_run_question(question)
    try:
        req = filings.SecFilingSearchRequest(ciks=["1"], form_types=["10-K"], end_date=_END_DATE)
        resp = asyncio.run(filings._handler(req))
    finally:
        filings._get_json = saved
        as_of.set_run_question(None)
    return resp.markdown, lookups


def test_later_report_is_listed_without_advice():
    md, lookups = _search("Using Acme Corp's most recent annual report, what was its revenue?")
    assert len(lookups) == 1, lookups
    note = md.split("\n\n", 1)[0]
    assert note == (
        "Note: a later annual report exists (filed after your end_date 2023-06-30):"
        " ACME CORP (ACME) (CIK 0000000001), 10-K, filed 2024-02-20, covering the period"
        " ended 2023-12-31 — https://www.sec.gov/Archives/edgar/data/1/000000000124000012/"
        "acme-20231231.htm."
    ), note
    for advice in ("may want", "latest one", "should", "use the"):
        assert advice not in md, (advice, md)


def test_no_note_when_question_names_a_date():
    md, lookups = _search(
        "Assuming today's date is 2025-09-20, what revenue does Acme Corp's most recent"
        " annual report show?"
    )
    assert "later annual report" not in md, md
    assert lookups == [], lookups


def test_no_note_when_question_names_a_year_or_fiscal_period():
    for question in (
        "What was Acme Corp's revenue in 2022?",
        "Compare Acme Corp's FY2023 and FY2024 revenue.",
        "What was Acme Corp's revenue in fiscal year 23?",
        "What was Acme Corp's closing price on 3/31/23?",
    ):
        md, lookups = _search(question)
        assert "later annual report" not in md, (question, md)
        assert lookups == [], (question, lookups)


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
