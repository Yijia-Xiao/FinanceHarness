"""data.equity.prices: OHLCV history + derived technicals.

`bars` is the stable chaining surface (`prev:<id>.bars` into the risk tools,
which read each bar's date and `adj_close`). Each bar's `close` is the price
as traded (Yahoo adjusts it for splits only); `adj_close` is also adjusted for
dividends. Quoted prices are as traded; the technicals run on `adj_close`, so
a dividend's price drop isn't read as a loss. Derived measures: SMA(20/50/200),
golden/death cross, realized volatility (per-bar stdev and annualized to the
bar interval, factor shown).
No interpretive tier labels; the model owns interpretation. With ``start_date``
the window is those dates instead of a period ending today, and every bar in it
is listed: the way to read a close on a past date.
"""

from __future__ import annotations

import asyncio
import datetime
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.data.equity.common import PROVIDER, TICKER_MAX_LEN, is_num, num, yf_call

_VALID_PERIODS = ("1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max")
_VALID_INTERVALS = ("1d", "5d", "1wk", "1mo")
# Bars per year by interval: annualizes realized volatility correctly for
# non-daily bars (1d ≈ 252 trading days, 5d ≈ 50, 1wk = 52, 1mo = 12).
_BARS_PER_YEAR = {"1d": 252, "5d": 50, "1wk": 52, "1mo": 12}
_RECENT_ROWS = 8

_DESCRIPTION = (
    "OHLCV price history for a public equity plus derived technicals:"
    " SMA(20/50/200), golden/death cross, realized volatility (annualized to the"
    " bar interval), and the period high/low range. Each bar has close (the"
    " price as traded, adjusted for splits only) and adj_close (also adjusted"
    " for dividends): quote close for a price on a date, and chain bars whole"
    " (prev:<call_id>.bars) into the risk tools. For prices on past"
    " dates, give start_date (and end_date): every bar in that range is listed."
)


class EquityPricesRequest(BaseModel):
    """Input for fetching equity OHLCV history and technical measures."""

    # An argument the tool doesn't take is an error the model sees, not dropped.
    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(
        Ellipsis,
        min_length=1,
        max_length=TICKER_MAX_LEN,
        description="Equity ticker (e.g. NVDA).",
    )
    period: str = Field("1y", description=f"Window: one of {', '.join(_VALID_PERIODS)}.")
    interval: str = Field("1d", description=f"Bar interval: one of {', '.join(_VALID_INTERVALS)}.")
    start_date: str | None = Field(
        None,
        description=(
            "First date, YYYY-MM-DD. With it the window is start_date to end_date"
            " (period is ignored) and every bar is listed."
        ),
    )
    end_date: str | None = Field(
        None,
        description=(
            "Last date, YYYY-MM-DD (default today). Without start_date: the"
            " period ending on this date."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _drop_period_with_dates(cls, data):
        # With start_date the window is the dates and period is ignored (as the
        # field says), so a period given alongside them must not fail the call.
        if isinstance(data, dict) and data.get("start_date") and "period" in data:
            data = {k: v for k, v in data.items() if k != "period"}
        return data

    @field_validator("period")
    @classmethod
    def _vp(cls, v):
        if v not in _VALID_PERIODS:
            raise ValueError(f"period must be one of {_VALID_PERIODS}")
        return v

    @field_validator("interval")
    @classmethod
    def _vi(cls, v):
        if v not in _VALID_INTERVALS:
            raise ValueError(f"interval must be one of {_VALID_INTERVALS}")
        return v

    @field_validator("start_date", "end_date")
    @classmethod
    def _vd(cls, v):
        if v is not None:
            try:
                datetime.date.fromisoformat(v)
            except ValueError:
                raise ValueError(f"'{v}' is not a YYYY-MM-DD date") from None
        return v


def _sma_last(values, window):
    return sum(values[-window:]) / window if len(values) >= window else None


def _sma_series(values, window):
    out: list[float | None] = []
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= window:
            running -= values[i - window]
        out.append(running / window if i + 1 >= window else None)
    return out


def _realized_vol(closes, bars_per_year):
    if len(closes) < 2:
        return None, None
    rets = []
    for i in range(1, len(closes)):
        a, b = closes[i - 1], closes[i]
        if a <= 0 or b <= 0:
            return None, None
        rets.append(math.log(b / a))
    n = len(rets)
    mean = sum(rets) / n
    var = sum((x - mean) ** 2 for x in rets) / (n - 1) if n > 1 else 0.0
    per_bar = math.sqrt(var)
    return per_bar, per_bar * math.sqrt(bars_per_year)


def _last_cross(closes):
    """Most recent SMA50 vs SMA200 crossover: 'golden' (50 over 200) or 'death'."""
    s50, s200 = _sma_series(closes, 50), _sma_series(closes, 200)
    last: str | None = None
    for i in range(1, len(closes)):
        if None in (s50[i], s50[i - 1], s200[i], s200[i - 1]):
            continue
        if s50[i - 1] <= s200[i - 1] and s50[i] > s200[i]:
            last = "golden"
        elif s50[i - 1] >= s200[i - 1] and s50[i] < s200[i]:
            last = "death"
    return last


def _build(ticker, rows, interval, listed=None):
    closes = [r["close"] for r in rows]
    adj = [r["adj_close"] for r in rows]
    bars_per_year = _BARS_PER_YEAR.get(interval, 252)
    per_bar, annualized = _realized_vol(adj, bars_per_year)
    structured = {
        "ticker": ticker,
        "bars": rows,
        "current": closes[-1],
        "sma": {
            "20": _sma_last(adj, 20),
            "50": _sma_last(adj, 50),
            "200": _sma_last(adj, 200),
        },
        "last_cross": _last_cross(adj),
        "realized_vol": {
            "per_bar": per_bar,
            "annualized": annualized,
            "periods_per_year": bars_per_year,
        },
        "high": max(r["high"] for r in rows),
        "low": min(r["low"] for r in rows),
        "n_bars": len(rows),
    }
    sma = structured["sma"]
    shown = rows if listed else rows[-_RECENT_ROWS:]
    closes_md = "\n".join(
        f"  {r['date']}: {num(r['close'])} (adj {num(r['adj_close'])})" for r in shown
    )
    heading = (
        f"Every close {listed[0]} to {listed[1]} as traded (dividend-adjusted)"
        if listed
        else "Recent closes as traded (dividend-adjusted)"
    )
    cross = f", {structured['last_cross']} cross" if structured["last_cross"] else ""
    md = (
        f"**{ticker}**: {len(rows)} bars, current"
        f" {num(closes[-1])}\nSMA20/50/200:"
        f" {num(sma['20'])}/{num(sma['50'])}/{num(sma['200'])}{cross}\nRealized"
        f" vol: per-bar {num(per_bar, 4)}, annualized {num(annualized, 3)}"
        f" (×√{bars_per_year}), range"
        f" {num(structured['low'])}–{num(structured['high'])}\n{heading}:\n"
        f"{closes_md}"
    )
    return ToolResponse(markdown=md, structured=structured, meta={"provider": PROVIDER})


def _period_start(period, end_date):
    """First date of ``period`` (one of _VALID_PERIODS) ending on ``end_date``."""
    end = datetime.date.fromisoformat(end_date)
    if period == "ytd":
        return end.replace(month=1, day=1).isoformat()
    if period == "max":
        return "1970-01-01"
    n, unit = int(period[:-2] if period.endswith("mo") else period[:-1]), period[-2:]
    months = n if unit == "mo" else 12 * n
    y, m = divmod(end.year * 12 + end.month - 1 - months, 12)
    m += 1
    day = min(
        end.day,
        [
            31,
            29 if y % 4 == 0 and (y % 100 or y % 400 == 0) else 28,
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        ][m - 1],
    )
    return datetime.date(y, m, day).isoformat()


async def _handler(req):
    import yfinance as yf

    ticker = req.ticker.upper()
    listed = None
    end_only = None
    if req.end_date and not req.start_date:
        # An end_date alone asks for the period that ends on that date (the
        # recent closes up to it), not the period ending today.
        end_only = _period_start(req.period, req.end_date)
    if req.start_date or end_only:
        start = req.start_date or end_only
        end = req.end_date or datetime.date.today().isoformat()
        if start > end:
            raise ToolError("start_date is later than end_date")
        if req.start_date:
            listed = (start, end)
        # yfinance's end is exclusive; ask for the day after so end_date is in.
        window = {
            "start": start,
            "end": (datetime.date.fromisoformat(end) + datetime.timedelta(days=1)).isoformat(),
        }
    else:
        window = {"period": req.period}
    today = datetime.date.today().isoformat()
    window_period = (  # the dates asked for, to name the SEC filers that used the ticker then
        req.start_date or end_only or _period_start(req.period, today),
        req.end_date or today,
    )

    def _sync():
        # auto_adjust=False keeps Close as traded and adds Adj Close; yfinance's
        # default rewrites Close with dividend-adjusted values.
        h = yf.Ticker(ticker).history(**window, interval=req.interval, auto_adjust=False)
        rows: list[dict[str, Any]] = []
        for idx, row in h.iterrows():
            # yfinance emits NaN-filled bars (halts, sparse intervals); skip them so
            # int(NaN) can't crash and NaN can't poison technicals / the payload.
            if not all(
                is_num(row[c]) for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume")
            ):
                continue
            rows.append(
                {
                    "date": idx.strftime("%Y-%m-%d"),
                    "open": round(float(row["Open"]), 4),
                    "high": round(float(row["High"]), 4),
                    "low": round(float(row["Low"]), 4),
                    "close": round(float(row["Close"]), 4),
                    "adj_close": round(float(row["Adj Close"]), 4),
                    "volume": int(row["Volume"]),
                }
            )
        return rows

    rows = await yf_call(lambda: asyncio.to_thread(_sync))
    repaired = None
    if not rows:
        # "BRK.B" and "NYSE:KHC" are the price source's "BRK-B" and "KHC": the
        # same US listing in another notation. Only notation is repaired; no other
        # symbol or company is tried.
        alt = await _us_notation(ticker)
        if alt:
            ticker = alt
            repaired = (
                f"{req.ticker.upper()} read as {alt} (the price source's notation for"
                " that US listing)"
            )
            rows = await yf_call(lambda: asyncio.to_thread(_sync))
    if not rows and not await _has_any_history(yf, ticker):
        # No bars at all, not just none in this window: report what the symbol is
        # (an index, a non-US listing, or the SEC filers that used it) as facts.
        from financeharness.tools.data.equity.no_history import no_history_note

        raise ToolError(await no_history_note(ticker, window_period))
    if not rows:
        raise ToolError(f"no price data for '{ticker}': check the ticker / period / dates")
    resp = _build(ticker, rows, req.interval, listed)
    if end_only:
        resp.markdown = (
            f"end_date {req.end_date} without start_date: the {req.period} ending"
            f' {req.end_date} ({end_only} to {req.end_date}); "current" is the last'
            f" close on or before {req.end_date}.\n\n" + resp.markdown
        )
        resp.meta = {
            **resp.meta,
            "clear_intent_repairs": [
                f"end_date without start_date read as the {req.period} ending then"
            ],
        }
    if repaired:
        resp.markdown = f"{repaired}.\n\n" + resp.markdown
        resp.meta = {
            **resp.meta,
            "clear_intent_repairs": [*resp.meta.get("clear_intent_repairs", []), repaired],
        }
    return resp


async def _has_any_history(yf, ticker):
    """Whether the price source has any recent bars for ``ticker`` (a window with
    no trading days returns none for a listed company too)."""

    def _sync():
        return not yf.Ticker(ticker).history(period="1mo", interval="1d").empty

    try:
        return await yf_call(lambda: asyncio.to_thread(_sync))
    except Exception:  # noqa: BLE001 — unsure: treat as listed, report no data
        return True


async def _us_notation(ticker):
    """The price source's notation for a US listing written another way —
    "BRK-B" for "BRK.B", "KHC" for "NYSE:KHC" — when the SEC's current ticker
    list has it; else None."""
    try:
        from financeharness.tools.research import identity

        tickers = await identity.current_tickers()
        sym = identity.classify(ticker, tickers)
    except Exception:  # noqa: BLE001 — best-effort; the caller reports no data
        return None
    if sym.kind == "us" and sym.key != ticker.upper() and sym.key in tickers:
        return sym.key
    return None


SPEC = ToolSpec(
    name="data_equity_prices",
    display_name="data.equity.prices",
    tier="core",  # closing prices on given dates are asked for often; keep it in view
    description=_DESCRIPTION,
    request_schema=EquityPricesRequest,
    handler=_handler,
    tags=("equity", "prices", "technical", "data"),
)
