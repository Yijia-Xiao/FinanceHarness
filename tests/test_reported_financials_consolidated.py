"""sec_reported_financials says its values are consolidated (company-wide)
totals, and the system prompt does not tell the model to prefer the tool.

Ground truth: the SEC's XBRL company data (companyfacts) holds only facts that
carry no dimension, so every value the tool shows is the whole company's: no
segment, product or geographic figure. A made-up company's companyfacts is put
in the tool's cache, so there is no network access. The prompt keeps the
original habit of preferring primary sources (filings, regulators, the
company's own materials).

From the repository root: ``python tests/test_reported_financials_consolidated.py``
(exit 0 when every test passes); also runs under pytest.
"""

import asyncio
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from financeharness.runtime import prompts  # noqa: E402
from financeharness.tools.research import xbrl  # noqa: E402


def _fact(year, val, accession, filed):
    return {
        "start": f"{year}-01-01",
        "end": f"{year}-12-31",
        "val": val,
        "accn": accession,
        "fy": year,
        "fp": "FY",
        "form": "10-K",
        "filed": filed,
    }


_FACTS = {
    "cik": 1,
    "entityName": "ACME CORP",
    "facts": {
        "us-gaap": {
            "Revenues": {
                "label": "Revenues",
                "units": {
                    "USD": [
                        _fact(2022, 900_000_000, "0000000001-23-000010", "2023-02-21"),
                        _fact(2023, 1_000_000_000, "0000000001-24-000012", "2024-02-20"),
                    ]
                },
            }
        }
    },
}


def test_output_states_values_are_consolidated_totals():
    saved = dict(xbrl._FACTS)
    xbrl._FACTS["1"] = _FACTS
    try:
        req = xbrl.ReportedFinancialsRequest(ticker="CIK1", items=["revenue"])
        md = asyncio.run(xbrl._handler(req)).markdown
    finally:
        xbrl._FACTS.clear()
        xbrl._FACTS.update(saved)
    first = md.splitlines()[0]
    assert first == (
        "ACME CORP (CIK 1) — reported in SEC filings (XBRL). Every value is a consolidated"
        " (company-wide) total: the SEC's XBRL company data has no segment, product or"
        " geographic breakdowns."
    ), first
    assert "$1,000,000,000" in md and "$900,000,000" in md, md  # the values still follow


def test_system_prompt_does_not_tell_the_model_to_prefer_the_tool():
    for name, prompt in prompts.PROMPT_VARIANTS.items():
        assert "prefer it" not in prompt, name
    for name in ("auto", "research"):
        assert (
            "preferring primary and authoritative ones (filings, regulators, the company's own"
            " materials)" in " ".join(prompts.PROMPT_VARIANTS[name].split())
        ), name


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
