"""The `sec_filing_search` core tool — find SEC filings by text, form, company and date.

Web search ranks pages, not filings: asked for a company's 10-K for one year, it
can keep surfacing another period's 10-Q, other companies' filings, or EDGAR's
own search pages (which need JavaScript and read as empty). This tool asks the
SEC's full-text search instead (efts.sec.gov, the backend of EDGAR full-text
search: free, no key, filings since 2001) and returns each matching document's
address, ready to `visit`. Companies are named by ticker (looked up in the
SEC's own ticker list) or by CIK.
"""

from __future__ import annotations

import datetime
import re
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.arg_coercion import CLAMP_TO_BOUNDS
from financeharness.runtime.as_of import run_question, run_question_as_of
from financeharness.runtime.retry import RetryableError, is_default_retryable, with_retry
from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research.visit_fetch import _headers_for, runtime_sec_user_agent

_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"
_PAGE_SIZE = 100  # efts returns 100 hits a page; `from` is the offset
_FIRST_DATE = "2001-01-01"  # full-text search covers filings from 2001
_TIMEOUT_S = 30.0
_RETRY_STATUS = frozenset({403, 408, 425, 429, 500, 502, 503, 504})
# The SEC's current list, ticker -> CIK: fetched once per process (identity.current_tickers).
_TICKER_CIKS: dict[str, str] = {}

_DESCRIPTION = (
    "Search SEC EDGAR filings (10-K, 10-Q, 8-K, DEF 14A, S-1, ...) by text, form"
    " type, company (ticker or CIK), and filing date, through the SEC's full-text search"
    " (filings since 2001). Returns each matching document — company, form,"
    " filing date, period, main document or exhibit — with its URL; `visit` the"
    " URL to read it. Use it to find a specific filing. Without a query only"
    " each filing's main document is listed; add words the document contains"
    " (e.g. 'Adjusted EBITDA') to reach exhibits such as an 8-K's press release"
    " (EX-99.1). An 8-K's main document is a cover page: `visit` it to get the"
    " URLs of the documents filed with it, its press release among them."
)
_VISIT_NUDGE = "`visit` a document's URL to read it."


class SecFilingSearchRequest(BaseModel):
    """Input for an SEC full-text filing search."""

    query: str | None = Field(
        None,
        description=(
            'Words the filing contains, e.g. a company name or a "quoted'
            ' phrase"; supports OR, NOT and * wildcards, terms joined by AND.'
            " Optional when tickers or ciks are given."
        ),
    )
    form_types: list[str] | None = Field(
        None,
        description="Form types to keep, e.g. ['10-K'] or ['10-Q', '8-K']. Default: all.",
    )
    tickers: list[str] | None = Field(
        None,
        description=(
            "Companies to keep, by stock ticker, e.g. ['AAPL']. Current SEC"
            " registrants only; for a delisted company, put its name in query."
        ),
    )
    ciks: list[str] | None = Field(
        None,
        description=(
            "Companies to keep, by SEC CIK number, if known (leading zeros"
            " optional). Tickers are easier. Default: all companies."
        ),
    )
    start_date: str | None = Field(None, description="Earliest filing date, YYYY-MM-DD.")
    end_date: str | None = Field(None, description="Latest filing date, YYYY-MM-DD.")
    page: Annotated[int, CLAMP_TO_BOUNDS] = Field(
        1, ge=1, description="Page of results, 100 documents a page (default 1)."
    )

    @field_validator("form_types", "tickers", "ciks", mode="before")
    @classmethod
    def _wrap_single(cls, v):
        # A lone string or number is a common model shape for a list field.
        if isinstance(v, str | int):
            return [str(v)]
        return [str(x) for x in v] if isinstance(v, list) else v


def _date(name, value):
    try:
        return datetime.date.fromisoformat(value).isoformat()
    except ValueError:
        raise ToolError(f"{name} '{value}' is not a YYYY-MM-DD date") from None


async def _resolve_tickers(tickers, period=None):
    """CIKs for ``tickers``, and notes naming the filers they resolved to when a
    ticker is not simply its current holder's (see ``identity.resolve``): a
    ticker no longer in the SEC's list, or one several filers have used. A
    non-US listing, an index or an unknown ticker is a tool error that says so."""
    from financeharness.tools.research import identity

    ciks, notes, errors = [], [], []
    for t in tickers:
        res = await identity.resolve(t, period)
        if res.error:
            errors.append(res.error)
            continue
        ciks += res.ciks
        if res.note:
            notes.append(res.note)
    if errors:
        raise ToolError("\n".join(errors))
    return list(dict.fromkeys(ciks)), notes


async def _ticker_cik(ticker, period=None):
    """``(cik, note)`` for one ticker, for tools that read one filer: several
    filers that may be meant is a tool error listing them (see ``identity.resolve``)."""
    from financeharness.tools.research import identity

    res = await identity.resolve(ticker, period, single=True)
    if res.error:
        raise ToolError(res.error)
    return res.ciks[0], res.note


def _clean_query(q):
    """``q`` without a free-standing "&" outside quoted phrases.

    The full-text search matches nothing for one ("Smith & Jones" finds no filing,
    "Smith Jones" and '"Smith & Jones"' do), while "&" inside a word (SG&A) works.
    """
    parts = re.split(r'("[^"]*")', q)
    for i in range(0, len(parts), 2):  # even parts are outside quotes
        parts[i] = re.sub(r"(?:(?<=\s)|^)&+(?=\s|$)", " ", parts[i])
    return re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()


def _params(req, ticker_ciks=()):
    """The efts query string for ``req``, with the CIKs its tickers resolved to."""
    if not (req.query and req.query.strip()) and not req.ciks and not ticker_ciks:
        raise ToolError("give a query (e.g. the company name), tickers, or ciks")
    params = {"from": str((req.page - 1) * _PAGE_SIZE)}
    if req.query and req.query.strip():
        params["q"] = _clean_query(req.query.strip()) or req.query.strip()
    if req.form_types:
        params["forms"] = ",".join(f.strip().upper() for f in req.form_types)
    if req.ciks or ticker_ciks:
        ciks = [c.strip().upper().removeprefix("CIK") for c in req.ciks or []]
        if not all(c.isdigit() for c in ciks):
            raise ToolError(f"ciks must be numbers, got {req.ciks}")
        ciks = list(dict.fromkeys(c.zfill(10) for c in [*ciks, *ticker_ciks]))
        params["ciks"] = ",".join(ciks)
    if req.start_date or req.end_date:
        params["dateRange"] = "custom"
        params["startdt"] = _date("start_date", req.start_date or _FIRST_DATE)
        params["enddt"] = _date("end_date", req.end_date or datetime.date.today().isoformat())
        if params["startdt"] > params["enddt"]:
            raise ToolError("start_date is later than end_date")
    return params


def _document(hit):
    """One search hit as a filing document with its archive URL."""
    src = hit.get("_source", {})
    accession, _, filename = hit.get("_id", "").partition(":")
    ciks = src.get("ciks") or []
    url = None
    if accession and filename and ciks:
        url = f"{_ARCHIVES_URL}/{int(ciks[0])}/{accession.replace('-', '')}/{filename}"
    form = src.get("form") or ""
    doc_type = src.get("file_type") or ""
    return {
        "company": "; ".join(" ".join(n.split()) for n in src.get("display_names") or []),
        "form": form,
        "filed": src.get("file_date"),
        "period": src.get("period_ending"),
        "document": doc_type,
        "main_document": doc_type == form,
        "description": src.get("file_description"),
        "items": src.get("items") or [],
        "accession": accession,
        "url": url,
    }


def _render(docs, total, exact, offset):
    shown = f"{offset + 1}–{offset + len(docs)}"
    more = "" if exact and offset + len(docs) >= total else " (more on the next page)"
    lines = [
        f"{total}{'' if exact else '+'} matching document(s); showing {shown}{more}:",
        "",
    ]
    for i, d in enumerate(docs, offset + 1):
        period = f", period {d['period']}" if d["period"] else ""
        kind = "main document" if d["main_document"] else (d["document"] or "document")
        if d["description"] and not d["main_document"] and d["description"] != d["document"]:
            kind += f" ({d['description']})"
        items = f" · items {', '.join(d['items'])}" if d["items"] else ""
        lines.append(
            f"{i}. {d['company']} — {d['form']} filed {d['filed']}{period} ·"
            f" {kind}{items} — {d['url']}"
        )
    lines += ["", _VISIT_NUDGE]
    return "\n".join(lines)


def _retry_again(err):
    """Retry a transient failure, except throttling ``sec_http`` has already waited out."""
    return is_default_retryable(err) and not getattr(err, "throttled", False)


async def _get_json(url, params):
    """GET ``url`` from sec.gov with the declared agent, through ``sec_http``
    (shared cache, node-wide rate limit, waiting out throttling), retrying other
    transient failures."""
    from financeharness.tools.research import sec_http

    async def attempt():
        resp = await sec_http.get(
            url,
            params,
            headers=_headers_for(url, runtime_sec_user_agent()),
            timeout=_TIMEOUT_S,
            cacheable=sec_http.looks_like_json,
        )
        if resp.status_code in _RETRY_STATUS:
            err = RetryableError(f"sec.gov answered HTTP {resp.status_code}")
            err.throttled = sec_http.throttled(resp)
            raise err
        if resp.status_code != 200:
            raise ToolError(f"sec.gov answered HTTP {resp.status_code}")
        return resp.json()

    try:
        return await with_retry(attempt, retryable=_retry_again)
    except ToolError:
        raise
    except Exception as exc:  # noqa: BLE001 — any transport failure becomes a tool error
        raise ToolError(f"SEC filing search is unavailable ({type(exc).__name__}: {exc})") from None


_ALSO_FORMS = {"10-K": ["20-F", "40-F"], "10-K/A": ["20-F/A", "40-F/A"], "10-Q": ["6-K"]}
_LATE_FILING_DAYS = 120  # a period's 10-K/10-Q is filed weeks to months after it ends


def _relaxations(req):
    """Looser versions of ``req`` to try, in order, when it finds nothing: each
    (what changed, new request)."""
    steps = []
    cur = req
    if cur.query and cur.query.strip() and (cur.tickers or cur.ciks):
        cur = cur.model_copy(update={"query": None})
        steps.append(("without the text query (it matched no document)", cur))
    if cur.end_date:
        try:
            end = datetime.date.fromisoformat(cur.end_date) + datetime.timedelta(
                days=_LATE_FILING_DAYS
            )
            end = min(end, datetime.date.today())
            cur = cur.model_copy(update={"end_date": end.isoformat()})
            steps.append(
                (f"end date extended to {cur.end_date} (filings come after the period ends)", cur)
            )
        except ValueError:
            pass
    if cur.form_types:
        extra = [f for ft in cur.form_types for f in _ALSO_FORMS.get(ft.strip().upper(), [])]
        extra = [f for f in extra if f not in [x.upper() for x in cur.form_types]]
        if extra:
            cur = cur.model_copy(update={"form_types": [*cur.form_types, *extra]})
            steps.append(
                (f"also form types {extra} (a foreign filer's annual/interim reports)", cur)
            )
    return steps


_ANNUAL_FORMS = ("10-K", "20-F", "40-F")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)|'\d{2}(?!\d)")  # "2024", "'24A"


def _newer_window(req, params):
    """``(start, end)`` filing dates in which a newer annual report would have been
    hidden by the model's own ``end_date``, or None when not to look.

    Looks only when the search can return annual reports (no form filter, or one
    that includes them) and the question names no year (no date, year or fiscal
    period, such as "2025-09-20", "2021-2024" or "FY2023"). "Newer" ends today."""
    if req.page != 1 or not req.end_date or "enddt" not in params or "ciks" not in params:
        return None
    if req.form_types and not any(
        f.strip().upper().split("/")[0] in _ANNUAL_FORMS for f in req.form_types
    ):
        return None
    if run_question_as_of() is not None or _YEAR.search(run_question() or ""):
        return None
    cutoff = datetime.date.today()
    start = datetime.date.fromisoformat(params["enddt"]) + datetime.timedelta(days=1)
    if start > cutoff:
        return None
    return start.isoformat(), cutoff.isoformat()


async def _newer_annual_notes(req, params):
    """One line per company naming the newest annual report filed after the
    search's end date (see ``_newer_window``); [] when there is none."""
    window = _newer_window(req, params)
    if not window:
        return []
    look = {
        "from": "0",
        "forms": ",".join(_ANNUAL_FORMS),
        "ciks": params["ciks"],
        "dateRange": "custom",
        "startdt": window[0],
        "enddt": window[1],
    }
    try:
        hits = (await _get_json(_SEARCH_URL, look)).get("hits") or {}
    except Exception:  # noqa: BLE001 — the note is optional; never fail the search for it
        return []
    newest = {}
    for d in (_document(h) for h in hits.get("hits") or []):
        if not d["main_document"] or d["form"].upper() not in _ANNUAL_FORMS or not d["filed"]:
            continue
        if d["company"] not in newest or d["filed"] > newest[d["company"]]["filed"]:
            newest[d["company"]] = d
    notes = []
    for d in sorted(newest.values(), key=lambda d: d["company"]):
        period = f", covering the period ended {d['period']}" if d["period"] else ""
        notes.append(
            f"Note: a later annual report exists (filed after your end_date {req.end_date}):"
            f" {d['company']}, {d['form']}, filed {d['filed']}{period} — {d['url']}."
        )
    return notes


async def _search(req, ticker_ciks):
    params = _params(req, ticker_ciks)
    hits = (await _get_json(_SEARCH_URL, params)).get("hits") or {}
    return params, hits


async def _handler(req):
    ticker_ciks, identity_notes = [], []
    if req.tickers:
        period = (
            (
                _date("start_date", req.start_date) if req.start_date else None,
                _date("end_date", req.end_date) if req.end_date else None,
            )
            if req.start_date or req.end_date
            else None
        )
        ticker_ciks, identity_notes = await _resolve_tickers(req.tickers, period)
    params, hits = await _search(req, ticker_ciks)
    relaxed = []
    if not (hits.get("hits") or []) and req.page == 1:
        for what, looser in _relaxations(req):
            relaxed.append(what)
            params, hits = await _search(looser, ticker_ciks)
            if hits.get("hits"):
                break
    total = (hits.get("total") or {}).get("value", 0)
    exact = (hits.get("total") or {}).get("relation", "eq") == "eq"
    # Main documents first (a search for a company's 10-K also matches its
    # exhibits, often ranked above it), otherwise in the search's order.
    docs = sorted(
        (_document(h) for h in hits.get("hits") or []),
        key=lambda d: not d["main_document"],
    )
    offset = int(params["from"])
    if not docs:
        raise ToolError(
            f"No SEC filings match{' on this page' if offset else ''}"
            + (f" (also tried: {'; '.join(relaxed)})" if relaxed else "")
            + " — loosen the query, form types, or dates (the company's ticker is"
            " often enough)." + ("\n\n" + "\n\n".join(identity_notes) if identity_notes else "")
        )
    markdown = _render(docs, total, exact, offset)
    newer = await _newer_annual_notes(req, params)
    if newer:
        markdown = "\n".join(newer) + "\n\n" + markdown
    if identity_notes:
        markdown = "\n\n".join(identity_notes) + "\n\n" + markdown
    if relaxed:
        markdown = (
            "Nothing matched the search as given, so it was relaxed: "
            + "; ".join(relaxed)
            + ".\n\n"
            + markdown
        )
    return ToolResponse(
        markdown=markdown,
        structured={"documents": docs, "total": total, "page": req.page},
        meta={
            "provider": "sec-efts",
            "params": params,
            "relaxed": relaxed,
            **({"newer_annual_reports": newer} if newer else {}),
            **({"ticker_resolution": identity_notes} if identity_notes else {}),
            **(
                {
                    "clear_intent_repairs": [
                        'query: free-standing "&" dropped (the search matches nothing with it)'
                    ]
                }
                if req.query and _clean_query(req.query.strip()) not in ("", req.query.strip())
                else {}
            ),
        },
    )


SPEC = ToolSpec(
    name="sec_filing_search",
    display_name="research.sec_filing_search",
    tier="core",
    description=_DESCRIPTION,
    request_schema=SecFilingSearchRequest,
    handler=_handler,
    tags=("sec", "filings", "research"),
)
