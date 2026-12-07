"""The price tool reports a symbol with no price history as facts, with no
reason.

Ground truth: when the price source has no bars at all for a symbol, the tool
says so and states what the SEC's records say the symbol is (see
``identity.resolve``): a non-US listing with the price source's notation for
it, or the SEC filers that used the ticker. An index gets only the "no data"
line. The message gives no reason for the missing history, such as a merger or
a delisting. The price source and the identity lookup are stubs here, and any
other sec.gov request fails the test. No network access.

From the repository root: ``python tests/test_price_no_history.py`` (exit 0 when
every test passes); also runs under pytest.
"""

import asyncio
import os
import sys
import traceback
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd  # noqa: E402
import yfinance  # noqa: E402

from financeharness.runtime.tool_registry import ToolError  # noqa: E402
from financeharness.tools.data.equity import prices  # noqa: E402
from financeharness.tools.research import identity, sec_http  # noqa: E402

# Words that would give a reason for the missing history.
_REASON_WORDS = ("merger", "acquired", "tender", "delisted", "deregistration", "bankrupt")


class _NoBars:
    def __init__(self, ticker):
        self.ticker = ticker

    def history(self, **_kw):
        return pd.DataFrame()


async def _no_notation(_ticker):
    return None


async def _no_sec(*_args, **_kwargs):
    raise AssertionError("the price tool made an sec.gov request beyond the identity lookup")


def _error_for(resolved, **request):
    async def _resolve(_raw, _period=None, single=False):
        return resolved

    saved = (yfinance.Ticker, prices._us_notation, sec_http.get, identity.resolve)
    yfinance.Ticker, prices._us_notation, sec_http.get, identity.resolve = (
        _NoBars,
        _no_notation,
        _no_sec,
        _resolve,
    )
    try:
        asyncio.run(prices._handler(prices.EquityPricesRequest(**request)))
    except ToolError as exc:
        return str(exc)
    finally:
        yfinance.Ticker, prices._us_notation, sec_http.get, identity.resolve = saved
    raise AssertionError("expected a ToolError for a symbol with no history")


def _no_reason_given(msg):
    for word in _REASON_WORDS:
        assert word.lower() not in msg.lower(), (word, msg)


def test_non_us_listing_keeps_its_notation_fact():
    res = SimpleNamespace(
        symbol=SimpleNamespace(kind="non_us", price_symbol="ZZQX.L", key="ZZQX"),
        error="LSE:ZZQX is a listing on the London Stock Exchange, not a US exchange",
        candidates=[],
    )
    msg = _error_for(res, ticker="LSE:ZZQX", period="1y")
    assert msg.startswith("No data for LSE:ZZQX in the price source."), msg
    assert "ZZQX.L" in msg and "London Stock Exchange" in msg, msg
    _no_reason_given(msg)


def test_us_ticker_lists_its_filers():
    filer = SimpleNamespace(
        describe=lambda key: (
            f"Example Holdings Inc (CIK 0000123456) used the ticker {key} 2001-2007"
        )
    )
    res = SimpleNamespace(
        symbol=SimpleNamespace(kind="us", price_symbol=None, key="EXMP"),
        error="",
        candidates=[filer],
    )
    msg = _error_for(res, ticker="EXMP", start_date="2006-01-03", end_date="2006-01-31")
    assert "SEC filers for the ticker EXMP" in msg and "Example Holdings Inc" in msg, msg
    _no_reason_given(msg)


def test_index_symbol_says_only_no_data():
    res = SimpleNamespace(
        symbol=SimpleNamespace(kind="index", price_symbol=None, key="^XYZ"), error="", candidates=[]
    )
    msg = _error_for(res, ticker="^XYZ", period="5y")
    assert msg == "No data for ^XYZ in the price source.", msg
    _no_reason_given(msg)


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
