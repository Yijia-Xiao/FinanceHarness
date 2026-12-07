"""What the price source and the SEC's records say about a symbol the price
source has no history for.

The price source drops a symbol's whole history when it stops trading, and it
has none for index or non-US symbols written in another notation. Told only "no
data", a model guesses why. So this reports facts with their sources and gives
no reason. It always says the price source has no data. From
``identity.resolve`` it adds, for a US ticker, the SEC filers that used it in
the dates asked about, and for a non-US listing, the exchange and the price
source's notation for it. An index, a CIK or a symbol of another kind gets only
the "no data" line.
"""

from __future__ import annotations

import asyncio

_TIMEOUT_S = 60.0


async def _facts(symbol, period):
    from financeharness.tools.research import identity

    head = f"No data for {symbol} in the price source."
    res = await identity.resolve(symbol, period)
    kind = res.symbol.kind
    if kind in ("index", "other", "cik"):
        return head
    if kind == "non_us":
        sym = res.symbol
        text = f"{head} {res.error[0].upper()}{res.error[1:]}"
        if sym.price_symbol and sym.price_symbol.upper() != symbol.upper():
            text += f" The price source writes that listing as {sym.price_symbol}."
        return text
    if not res.candidates:
        err = res.error.split(" — ")[0]
        return f"{head} {err[0].upper()}{err[1:]}."
    key = res.symbol.key
    lines = [
        head,
        f"SEC filers for the ticker {key} (sources: the SEC's current ticker"
        f" list; EDGAR full-text search of reports for 'symbol {key}'; EDGAR"
        " filing records):",
    ]
    lines += [f"- {c.describe(key)}" for c in res.candidates]
    return "\n".join(lines)


async def no_history_note(symbol, period=None):
    """Markdown for a symbol with no price history. ``period`` is the (start, end)
    of the dates asked for. Best effort: when EDGAR is down or slow, says only
    that the price source has no data and the SEC lookup failed."""
    try:
        return await asyncio.wait_for(_facts(symbol, period), _TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 — EDGAR down or slow
        return (
            f"No data for {symbol} in the price source. (The SEC lookup for this"
            f" symbol failed: {type(exc).__name__}.)"
        )
