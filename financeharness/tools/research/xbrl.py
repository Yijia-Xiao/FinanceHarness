"""The `sec_reported_financials` core tool — a company's reported figures from its SEC filings.

Every 10-K and 10-Q carries its financial statements as XBRL facts, which the
SEC serves per company (data.sec.gov/api/xbrl/companyfacts; free, no key).
Third-party sites that republish these numbers often shift fiscal years onto
calendar years, and the SEC's ``fy`` and ``frame`` fields name the filing's
year rather than the period a value covers (a 10-K's comparative columns carry
that 10-K's fy). So each value here is labeled by its own period end date and
length, shown exactly as filed with the filing it came from, and given a fiscal-
year number only where the company's own annual report for that year states one
(the fy of the 10-K whose current year it is). Companies name the same end
dates differently (a year ended Jan 29, 2023 is fiscal 2023 for some companies
and fiscal 2022 for Home Depot), so no calendar rule is used. A year with no
annual report of its own (shown only as a comparative column) is numbered by
counting whole years from the company's own numbered years, and says so. A
number out of step with the company's other years (two years with one number, a
skipped number: XBRL typos happen) is shown as unclear.
"""

from __future__ import annotations

import ast
import datetime
import json
import re
from typing import NamedTuple

from pydantic import BaseModel, Field, field_validator

from financeharness.runtime.as_of import run_question_day_dates
from financeharness.runtime.tool_registry import ToolError, ToolResponse, ToolSpec
from financeharness.tools.research.filings import _get_json, _ticker_cik

_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_ARCHIVES = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/"
_FACTS: dict[str, dict] = {}  # CIK -> companyfacts payload, the most recently used last
_MAX_FACTS = 8  # companyfacts payloads kept per process (often tens of MB each)
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_MAX_CONCEPTS_PER_TERM = 3
_MAX_PERIODS = 10

# Plain-language names for the most asked-for line items -> XBRL tags, in order
# of preference. Anything else is matched against the company's own labels.
_SYNONYMS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "Revenue",
    ],
    "sales": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net income": [
        "NetIncomeLoss",
        "ProfitLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "ProfitLossAttributableToOwnersOfParent",
    ],
    "operating income": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    "ebitda": [
        "OperatingIncomeLoss",
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
    ],
    "ebit": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],
    "ebitdar": [
        "OperatingIncomeLoss",
        "DepreciationDepletionAndAmortization",
        "OperatingLeaseCost",
        "DepreciationAndAmortization",
    ],
    "gross profit": ["GrossProfit"],
    "cost of revenue": [
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
        "CostOfSales",
    ],
    "cost of sales": [
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
        "CostOfGoodsSold",
        "CostOfSales",
    ],
    "inventory": ["InventoryNet", "InventoryFinishedGoods", "Inventories"],
    "total assets": ["Assets"],
    "total liabilities": ["Liabilities"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "Equity",
    ],
    "liabilities and equity": ["LiabilitiesAndStockholdersEquity"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalents",
    ],
    "debt": [
        "LongTermDebt",
        "LongTermDebtNoncurrent",
        "LongTermDebtCurrent",
        "DebtCurrent",
        "ShortTermBorrowings",
        "DebtInstrumentCarryingAmount",
    ],
    "interest expense": [
        "InterestExpense",
        "InterestExpenseNonoperating",
        "InterestExpenseDebt",
        "InterestIncomeExpenseNonoperatingNet",
        "InterestExpenseNet",
    ],
    "depreciation": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
    "amortization": ["AmortizationOfIntangibleAssets", "DepreciationDepletionAndAmortization"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "capital expenditures": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
    "operating cash flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "free cash flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquirePropertyPlantAndEquipment",
    ],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
    "shares outstanding": [
        "EntityCommonStockSharesOutstanding",
        "CommonStockSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ],
    "weighted average shares": [
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ],
    "income tax": ["IncomeTaxExpenseBenefit"],
    "pretax income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
    "r&d": ["ResearchAndDevelopmentExpense"],
    "research and development": ["ResearchAndDevelopmentExpense"],
    "sg&a": ["SellingGeneralAndAdministrativeExpense"],
    "operating lease cost": ["OperatingLeaseCost", "OperatingLeaseExpense", "LeaseCost"],
    "rent expense": ["OperatingLeaseCost", "OperatingLeaseExpense", "LeaseCost"],
    "goodwill": ["Goodwill"],
    "intangible assets": ["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"],
    "dividends": [
        "PaymentsOfDividends",
        "PaymentsOfDividendsCommonStock",
        "CommonStockDividendsPerShareDeclared",
    ],
    "share repurchases": ["PaymentsForRepurchaseOfCommonStock"],
    "stock-based compensation": [
        "ShareBasedCompensation",
        "AllocatedShareBasedCompensationExpense",
    ],
    "restructuring": [
        "RestructuringCharges",
        "RestructuringAndRelatedCostIncurredCost",
        "RestructuringCosts",
    ],
    "accounts receivable": ["AccountsReceivableNetCurrent"],
    "accounts payable": ["AccountsPayableCurrent"],
    "current assets": ["AssetsCurrent"],
    "current liabilities": ["LiabilitiesCurrent"],
    "property and equipment": ["PropertyPlantAndEquipmentNet"],
}

# Measures companies do not report as a GAAP line item: built from the items above.
_BUILT_FROM = {
    "ebitda": (
        "EBITDA is not a reported line item. GAAP EBITDA = operating income +"
        " depreciation and amortization (D&A from the cash-flow statement), or net"
        " income + interest + income taxes + D&A. Components:"
    ),
    "ebit": "EBIT is not a reported line item; operating income is the usual GAAP measure:",
    "ebitdar": (
        "EBITDAR is not a reported line item: EBITDA (operating income + D&A) plus"
        " rent (operating lease cost). Components:"
    ),
}

_DESCRIPTION = (
    "A company's reported financial figures straight from its SEC filings (the"
    " XBRL data in every 10-K and 10-Q): revenue, net income, operating income,"
    " cost of revenue, inventory, debt, cash, interest expense, capex, shares,"
    " EPS, and any other tagged line item. Each value is exact as filed and"
    " labeled with the period it covers, end date first (e.g. 'year ended"
    " 2025-01-31 (company's fiscal 2025 as tagged in its 10-K filed …)'; the"
    " year's number only where the company's own annual report gives it), and"
    " the filing it came from. Prefer it to third-party"
    " sites for a US-listed company's reported numbers. Not here: non-GAAP"
    " measures (Adjusted EBITDA) and guidance — read the filing or press release."
)


_QUOTES = "\"'\u2018\u2019\u201c\u201d`"


def _clean_item(s):
    """One item name without the brackets and quotes of a list written as text."""
    return s.strip().strip("[]").strip().strip(_QUOTES).strip()


def _split_items(text):
    """The items in one string: a JSON or Python list, or a list of names.

    Names are separated by commas, semicolons or new lines, only outside quotes,
    so a quoted name that contains a comma stays whole.
    """
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        for parse in (json.loads, ast.literal_eval):
            try:
                parsed = parse(s)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                continue
            if isinstance(parsed, (list, tuple)):
                out = [_clean_item(str(x)) for x in parsed]
                return [x for x in out if x] or [s]
    parts, buf, quote = [], [], None
    for ch in s:
        if quote:
            if (
                ch == quote
                or (quote == "\u201c" and ch == "\u201d")
                or (quote == "\u2018" and ch == "\u2019")
            ):
                quote = None
            buf.append(ch)
        elif ch in "\"'\u201c\u2018" and not (ch == "'" and buf and buf[-1].isalnum()):
            quote = ch
            buf.append(ch)
        elif ch in ",;\n":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    out = [_clean_item(p) for p in parts]
    return [x for x in out if x] or [s]


class ReportedFinancialsRequest(BaseModel):
    """Input for reported XBRL figures."""

    ticker: str = Field(Ellipsis, description="Stock ticker, e.g. 'AAPL' (or a CIK number).")
    items: list[str] = Field(
        Ellipsis,
        description=(
            "Line items in plain words or XBRL tags, e.g. ['revenue', 'inventory',"
            " 'interest expense'] or ['RevenueFromContractWithCustomerExcludingAssessedTax']."
        ),
    )
    period: str = Field(
        "annual", description="'annual' (fiscal years, default), 'quarterly', or 'all'."
    )
    start_year: int | None = Field(
        None,
        description=(
            "Earliest fiscal year to show (as the company names it, e.g. 2024 for FY2024;"
            " periods whose number the company does not state are listed as candidates)."
        ),
    )
    end_year: int | None = Field(
        None, description="Latest fiscal year to show (as the company names it)."
    )

    @field_validator("items", mode="before")
    @classmethod
    def _wrap(cls, v):
        if isinstance(v, str):
            return _split_items(v)
        if isinstance(v, list):
            return [_clean_item(str(x)) for x in v if _clean_item(str(x))]
        return v


def _date(s):
    return datetime.date.fromisoformat(s)


_ANNUAL_FORMS = frozenset({"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"})
_INTERIM_FORMS = frozenset({"10-Q", "10-Q/A"})
# A report's own period ends on its latest date before it was filed; dates a few
# weeks earlier (a nominal "June 30" beside a 52/53-week "June 28") are the same
# period. Dates after the filing date are forward-looking, not reported periods.
_OWN_PERIOD_SLACK = datetime.timedelta(days=45)
# Where a company's year numbers break step, the numbering most of its latest
# _RECENT_REPORTS annual reports follow is used, if it covers at least
# _MIN_MAJORITY_YEARS years and twice as many as any other numbering; otherwise
# none is. Years numbered out of step with it are shown as unclear.
_RECENT_REPORTS = 10
_MIN_MAJORITY_YEARS = 3
# A year that no annual report covers as its own (before the company's first
# XBRL 10-K, before it listed) takes its number from that numbering when it ends
# a whole number of years (within this many days) from a numbered year.
_WHOLE_YEAR_SLACK_DAYS = 45
_SAME_YEAR_DAYS = 7  # a year end restated a few days off (nominal vs 52/53-week date)


class _YearLabel(NamedTuple):
    """The fiscal-year number a company's own report gives one period."""

    fy: int | None  # as the report's XBRL data states it (SEC ``fy``)
    form: str
    filed: str
    start: str | None  # the period's first day (annual periods)
    in_step: bool  # False when it is out of step with the company's other years
    by_numbering: str = ""  # set when no report of its own numbers it: "later" or "other"


def _own_periods(facts, forms, min_days, max_days):
    """Each report of ``forms``: (form, filed, fy, own period ends {end: start},
    every period end it covers {end: start}).

    A report's own period is its current-year (or current-quarter) column: the
    latest period of ``min_days``..``max_days`` it covers that ended before it was
    filed. Earlier columns are comparatives repeated from earlier reports."""
    reports: dict[str, dict] = {}
    for tags in (facts.get("facts") or {}).values():
        for body in tags.values():
            for unit_facts in (body.get("units") or {}).values():
                for f in unit_facts:
                    if f.get("form") not in forms or not f.get("start") or not f.get("end"):
                        continue
                    if not f.get("accn") or not f.get("filed") or f["end"] > f["filed"]:
                        continue
                    if not min_days <= (_date(f["end"]) - _date(f["start"])).days <= max_days:
                        continue
                    r = reports.setdefault(
                        f["accn"], {"form": f["form"], "filed": f["filed"], "fy": set(), "ends": {}}
                    )
                    if f.get("fy"):
                        r["fy"].add(int(f["fy"]))
                    r["ends"].setdefault(f["end"], f["start"])
    out = []
    for r in reports.values():
        latest = _date(max(r["ends"]))
        own = {e: s for e, s in r["ends"].items() if _date(e) >= latest - _OWN_PERIOD_SLACK}
        fy = next(iter(r["fy"])) if len(r["fy"]) == 1 else None
        out.append((r["form"], r["filed"], fy, own, r["ends"]))
    return out


def _declared(reports):
    """end date -> (fy, form, filed, start) from the first report whose own period ends then."""
    first: dict[str, tuple] = {}
    for form, filed, fy, own, _all in reports:
        for end, start in own.items():
            if end not in first or filed < first[end][2]:
                first[end] = (fy, form, filed, start)
    return first


class _FiscalYears:
    """The company's own fiscal-year numbers for its periods, from its own reports.

    An annual period's number is the fiscal year (XBRL ``fy``) of the annual report
    whose own period it is: the 10-K (20-F, 40-F) that first reported it as its
    current year, not a later report's comparative column. A company's reports
    should number its years one apart for years a year apart; reports that break
    that step (two years with one number, a skipped number) are shown as unclear,
    measured against the numbering most of its recent reports follow (see
    ``_RECENT_REPORTS``). A full year that only appears as a comparative column
    (before the company's first XBRL 10-K, or before it was the registrant) is
    numbered by counting whole years from that numbering, and its label says so.
    No calendar rule (which year a January year end belongs to) is used."""

    def __init__(self, facts):
        reports = _own_periods(facts, _ANNUAL_FORMS, 350, 380)
        annual = _declared(reports)
        interim = _declared(_own_periods(facts, _INTERIM_FORMS, 80, 380))
        # every full year an annual report presents, comparative columns included
        columns: dict[str, str] = {}
        for _form, _filed, _fy, _own, every in reports:
            for e, st in every.items():
                columns.setdefault(e, st)
        ends = sorted(e for e, v in annual.items() if v[0] is not None)
        # Each report's numbering, as the number it would give the latest year:
        # equal for reports that number their years in step.
        line = {}
        if ends:
            ref = _date(ends[-1])
            for e in ends:
                line[e] = annual[e][0] - round((_date(e) - ref).days / 365.25)
        years: dict[int, set] = {}
        for e in ends[-_RECENT_REPORTS:]:
            years.setdefault(line[e], set()).add(annual[e][0])
        sizes = sorted(((len(v), b) for b, v in years.items()), reverse=True) + [(0, None)]
        if sizes[0][1] is not None and (
            sizes[1][1] is None
            or (sizes[0][0] >= _MIN_MAJORITY_YEARS and sizes[0][0] >= 2 * sizes[1][0])
        ):
            ok = {e for e in ends if line[e] == sizes[0][1]}
        else:
            ok = set()
        # consecutive years whose numbers break step (for the output's note)
        self.breaks = [(a, b) for a, b in zip(ends, ends[1:], strict=False) if line[a] != line[b]]
        self.annual = {
            e: _YearLabel(fy, form, filed, start, e in ok)
            for e, (fy, form, filed, start) in annual.items()
        }
        # The number the company's own numbering gives a year ending ``d``: counted
        # in whole years from its nearest numbered year (None if not a whole number).
        numbered = sorted(_date(e) for e in ok)

        def by_count(d):
            if not numbered:
                return None
            t = min(numbered, key=lambda x: abs((x - d).days))
            k = round((d - t).days / 365.25)
            if abs((d - t).days - k * 365.25) > _WHOLE_YEAR_SLACK_DAYS:
                return None
            return annual[t.isoformat()][0] + k

        self._by_count = by_count
        own_ends = [_date(e) for e in annual]
        for e, start in columns.items():
            if e in annual and annual[e][0] is not None:
                continue  # its own report numbers it (in step or not)
            d = _date(e)
            fy = by_count(d)
            # A full year ending within weeks of a year the company reports as its own
            # is another cut of that year (a December sub-ledger, a lag): left
            # unnumbered, unless it is the same year under a date a few days off.
            near = [t for t in own_ends if abs((t - d).days) <= _WHOLE_YEAR_SLACK_DAYS]
            if near and not any(
                abs((t - d).days) <= _SAME_YEAR_DAYS
                and t.isoformat() in ok
                and annual[t.isoformat()][0] == fy
                for t in near
            ):
                continue
            if fy is not None:
                where = "later" if numbered and _date(e) < numbered[0] else "other"
                self.annual[e] = _YearLabel(fy, "", "", start, True, where)
        self.interim = {e: v[0] for e, v in interim.items()}
        self.known_years = frozenset(v.fy for v in self.annual.values() if v.in_step and v.fy)
        # the company's own fiscal years with a usable number: (first day, last day, fy)
        self.spans = sorted(
            (_date(v.start), _date(e), v.fy)
            for e, v in self.annual.items()
            if v.in_step and v.fy is not None and v.start
        )

    def annual_fy(self, end):
        """The company's own number for the year ending ``end`` (a date), or None."""
        lab = self.annual.get(end.isoformat())
        return lab.fy if lab is not None and lab.in_step else None

    def fy_of_date(self, d):
        """The fiscal year a date falls in, from the company's numbered years; for a
        date after its latest annual report, the year its interim report states if
        that is the next number. None when the company's reports do not say."""
        for start, end, fy in self.spans:
            if start <= d <= end:
                return fy
        if self.spans:
            _start, last_end, last_fy = self.spans[-1]
            if (
                last_end < d <= last_end + datetime.timedelta(days=380)
                and self.interim.get(d.isoformat()) == last_fy + 1
            ):
                return last_fy + 1
        return None

    def year_words(self, end):
        """Words for the fiscal year of the annual period ending ``end`` (a date)."""
        lab = self.annual.get(end.isoformat())
        if lab is None or lab.fy is None:
            return "fiscal-year label not stated"
        if lab.by_numbering:
            return f"company's fiscal {lab.fy}, by its numbering of {lab.by_numbering} years"
        form = lab.form.split("/")[0]
        if lab.in_step:
            return f"company's fiscal {lab.fy} as tagged in its {form} filed {lab.filed}"
        other = self._by_count(end)
        return (
            f"fiscal-year label unclear: its {form} filed {lab.filed} tags it {lab.fy},"
            " out of step with the company's other years"
            + (f" (their numbering would make it {other})" if other is not None else "")
        )

    def end_words(self, end):
        """Words for a balance-sheet date that ends a numbered fiscal year, or None."""
        lab = self.annual.get(end.isoformat())
        if lab is None or lab.fy is None or not lab.in_step:
            return None
        if lab.by_numbering:
            return f"end of company's fiscal {lab.fy}, by its numbering of {lab.by_numbering} years"
        return f"end of company's fiscal {lab.fy}"


_NAMED_MARK = " ◀ period end the question names"


def _named_ends():
    """Period-end dates the current question names in full (day, month, year)."""
    try:
        return run_question_day_dates()
    except Exception:  # noqa: BLE001 - outside a run: nothing to mark
        return set()


def _period_label(fact, fiscal=None):
    """Words for the period a fact covers, from its own dates; the fiscal-year
    number only where the company's own annual report states it."""
    end = _date(fact["end"])
    when = end.isoformat()
    if "start" not in fact:
        words = fiscal.end_words(end) if fiscal is not None else None
        if words is not None:
            return f"as of {when} ({words})", "instant"
        return f"as of {when}", "instant"
    days = (end - _date(fact["start"])).days + 1
    if 350 <= days <= 380:
        words = fiscal.year_words(end) if fiscal is not None else "fiscal-year label not stated"
        return f"year ended {when} ({words}; {days} days)", "annual"
    fy = fiscal.fy_of_date(end) if fiscal is not None else None
    within = f"; in company's fiscal {fy}" if fy is not None else ""
    if 80 <= days <= 100:
        return f"quarter ended {when} ({days} days{within})", "quarterly"
    if 170 <= days <= 190:
        return f"six months ended {when}" + (f" (in company's fiscal {fy})" if fy else ""), "ytd"
    if 260 <= days <= 285:
        return f"nine months ended {when}" + (f" (in company's fiscal {fy})" if fy else ""), "ytd"
    return f"{days} days ended {when}", "other"


def _in_years(end, kind, start_year, end_year, fiscal):
    """(in the requested fiscal years, only a candidate) for a period ending ``end``.

    A period is in year N when the company's own reports put it there. When they
    do not say (no number stated, or numbers out of step), the period is a
    candidate for each requested year N it could belong to that no period the
    company does number N already answers: a year ending in calendar year C is
    named C or C - 1; a quarter or a date in it can fall in a fiscal year named
    C - 1, C or C + 1. The output says these numbers are not known."""
    if fiscal is None:
        fy = None
    elif kind == "annual":
        fy = fiscal.annual_fy(end)
    else:
        fy = fiscal.fy_of_date(end)
    if fy is not None:
        return (not start_year or fy >= start_year) and (not end_year or fy <= end_year), False
    c = end.year
    readings = (c - 1, c) if kind == "annual" else (c - 1, c, c + 1)
    known = fiscal.known_years if fiscal is not None else frozenset()
    return any(
        (not start_year or r >= start_year) and (not end_year or r <= end_year) and r not in known
        for r in readings
    ), True


def _fmt(val, unit):
    sign = "-" if val < 0 else ""
    a = abs(val)
    if unit == "USD" and a >= 1000:
        return f"{sign}${a:,.0f} ({sign}${a / 1e6:,.1f} million)"
    if unit == "USD":
        return f"{sign}${a:,.2f}"
    if unit == "USD/shares":
        return f"{sign}${a:,.2f} per share"
    if unit == "shares":
        return f"{val:,.0f} shares"
    return f"{val:,} {unit}"


def _concepts(facts):
    """Every tagged concept of the company: (taxonomy, tag, label, units dict)."""
    out = []
    for tax, tags in (facts.get("facts") or {}).items():
        for tag, body in tags.items():
            out.append((tax, tag, body.get("label") or tag, body.get("units") or {}))
    return out


def _words(s):
    return set(re.findall(r"[a-z0-9&]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower()))


def _equity_key(item):
    """'equity' or 'liabilities and equity' for the usual wordings of either.

    Without this, 'total stockholders' equity' fell to loose label matching and
    ranked LiabilitiesAndStockholdersEquity (or EquityMethodInvestments) first."""
    words = re.findall(r"[a-z]+", item.lower().replace("\u2019", "'").replace("'s", "s"))
    ws = [w for w in words if w not in ("total", "the", "of", "s", "and")]
    if not ws or ws[-1] != "equity":
        return None
    rest = set(ws[:-1])
    if "liabilities" in rest or "liability" in rest:
        return (
            "liabilities and equity"
            if rest <= {"liabilities", "liability", "stockholders", "shareholders"}
            else None
        )
    if rest <= {"stockholders", "shareholders", "common", "book"}:
        return "equity"
    return None


def _match(item, concepts):
    """The company's concepts that best fit ``item``: exact tag, synonyms, then label words."""
    by_tag = {c[1]: c for c in concepts}
    if item in by_tag:
        return [by_tag[item]]
    key = _equity_key(item) or item.lower().strip()
    picked = [by_tag[t] for t in _SYNONYMS.get(key, []) if t in by_tag]
    if picked:  # a known line item: its standard tags, not loose word matches
        return picked[:_MAX_CONCEPTS_PER_TERM]
    want = _words(item) - {"total", "the", "of", "and", "net", "a", "for"}
    if not want:
        return picked
    need = min(2, len(want))
    scored = []
    for c in concepts:
        if c in picked:
            continue
        have = _words(c[2]) | _words(c[1])
        hit = len(want & have)
        if hit >= need and hit / len(want) >= 0.6:
            # favour concepts that cover more of the request and say little else
            scored.append((hit / len(want) - 0.02 * len(have - want), c))
    scored.sort(key=lambda x: -x[0])
    return (picked + [c for _s, c in scored])[:_MAX_CONCEPTS_PER_TERM]


def _rows(units, period, start_year, end_year, fiscal=None, named=frozenset(), candidates=None):
    """Latest-filed value per period, newest first, with any restatement noted.

    A period ending on a date the question names is kept whatever the year
    filter (the company may call that year by another number). Shown periods
    kept by the year filter only as candidates (their fiscal-year number is not
    known) are added to ``candidates``."""
    rows = []
    unsure_ends = set()
    for unit, facts in units.items():
        by_period: dict[tuple, list] = {}
        for f in facts:
            if not f.get("end") or f.get("form", "").upper().startswith(("S-", "8-K")):
                continue
            label, kind = _period_label(f, fiscal)
            if period == "annual" and kind not in ("annual", "instant"):
                continue
            if period == "quarterly" and kind not in ("quarterly", "instant"):
                continue
            if kind == "instant" and period == "annual" and f.get("fp") not in ("FY", None):
                continue
            end = _date(f["end"])
            # a balance sheet's opening value is the previous year's closing one
            lo_year = start_year - 1 if (start_year and kind == "instant") else start_year
            if end not in named and (start_year or end_year):
                keep, unsure = _in_years(end, kind, lo_year, end_year, fiscal)
                if not keep:
                    continue
                if unsure:
                    unsure_ends.add(f["end"])
            by_period.setdefault((f.get("start"), f["end"], unit), []).append((label, f))
        for (_s, end, unit_), group in by_period.items():
            group.sort(key=lambda x: x[1].get("filed") or "")
            label, first = group[0]
            latest = group[-1][1]
            rows.append(
                (end, label, first, latest if latest["val"] != first["val"] else None, unit_)
            )
    rows.sort(key=lambda r: r[0], reverse=True)
    keep = rows[:_MAX_PERIODS]
    keep += [r for r in rows[_MAX_PERIODS:] if _date(r[0]) in named]
    if candidates is not None:
        candidates.update(r[0] for r in keep if r[0] in unsure_ends)
    return [
        (e, lab + _NAMED_MARK if _date(e) in named else lab, f, la, u) for e, lab, f, la, u in keep
    ]


def _render_concept(tax, tag, label, rows, cik):
    lines = [f"**{label}** ({tax}:{tag})"]
    for _end, plabel, f, first, unit in rows:  # f: as first reported
        acc = (f.get("accn") or "").replace("-", "")
        src = f"{f.get('form', '')} filed {f.get('filed', '')}"
        url = _ARCHIVES.format(cik=int(cik), acc=acc) if acc else ""
        line = f"- {plabel}: {_fmt(f['val'], unit)} — {src} {url}".rstrip()
        if first is not None:  # here: the later filing's differing value
            line += (
                f" (a later {first.get('form', '')} filed {first.get('filed', '')} reports"
                f" {_fmt(first['val'], unit)}: restated, recast or rounded)"
            )
        lines.append(line)
    return "\n".join(lines)


async def _company_facts(cik):
    facts = _FACTS.pop(cik, None)
    if facts is None:
        facts = await _get_json(_FACTS_URL.format(cik=cik.zfill(10)), None)
    _FACTS[cik] = facts
    while len(_FACTS) > _MAX_FACTS:
        del _FACTS[next(iter(_FACTS))]
    return facts


async def _handler(req):
    t = req.ticker.strip()
    cik = (
        t.upper().removeprefix("CIK").lstrip("0")
        if t.upper().removeprefix("CIK").isdigit()
        else None
    )
    id_note = ""
    if cik is None:
        # Fiscal years' reports are filed from the first year to the year after the last.
        filed = (
            (
                f"{req.start_year}-01-01" if req.start_year else None,
                f"{req.end_year + 1}-12-31" if req.end_year else None,
            )
            if req.start_year or req.end_year
            else None
        )
        cik, id_note = await _ticker_cik(t, filed)
    facts = await _company_facts(cik)
    concepts = _concepts(facts)
    fiscal = _FiscalYears(facts)
    named = frozenset(_named_ends())
    if not concepts:
        raise ToolError(f"the SEC has no XBRL financial data for {req.ticker}")
    period = req.period.lower().strip()
    if period not in ("annual", "quarterly", "all"):
        period = "annual"
    parts = [
        (f"{id_note}\n\n" if id_note else "")
        + f"{facts.get('entityName', req.ticker)} (CIK {cik}) — reported in SEC filings (XBRL)."
        " Every value is a consolidated (company-wide) total: the SEC's XBRL company"
        " data has no segment, product or geographic breakdowns."
    ]
    unmatched = []
    shown = 0
    candidates: set[str] = set()
    for item in req.items:
        matched = _match(item, concepts)
        blocks = []
        for tax, tag, label, units in matched:
            rows = _rows(units, period, req.start_year, req.end_year, fiscal, named, candidates)
            if rows:
                blocks.append(_render_concept(tax, tag, label, rows, cik))
        if blocks:
            note = _BUILT_FROM.get(item.lower().strip(), "")
            parts.append(f"\n### {item}\n" + (note + "\n" if note else "") + "\n\n".join(blocks))
            shown += len(blocks)
        else:
            unmatched.append(item)
    if unmatched:
        parts.append(
            f"\nNo tagged {period} values found for: {unmatched}. Try another name"
            " (the statement's own wording), period='all', or read the filing"
            " (sec_filing_search, then visit)."
        )
    if not shown:
        raise ToolError("\n".join(parts[1:]).strip())
    if candidates:
        years = (
            f"{req.start_year}"
            if req.start_year == req.end_year
            else f"{req.start_year or '…'}–{req.end_year or '…'}"
        )
        parts.append(
            f"\nYear filter: the company's own reports do not give a usable fiscal-year"
            f" number for the periods ending {', '.join(sorted(candidates, reverse=True))},"
            f" so they are listed as candidates for fiscal {years} (a fiscal year named N"
            " ends in calendar year N or N+1). Tell them apart by end date; the"
            " 10-K's own text names its fiscal year."
        )
    parts.append(
        "\nEach period is named by its end date, then the company's own fiscal-year"
        " number: as tagged in its annual report for that year (XBRL data), or, for a"
        " year with no annual report of its own, counted in whole years from the years"
        " it numbers. That number may differ from the question's name for the year"
        " ending on that date. Each value is as first"
        " reported in the filing for that period (units as filed, USD unless noted)."
    )
    if any("fiscal-year label not stated" in p for p in parts):
        parts.append(
            "'Fiscal-year label not stated': the company's reports give that period no"
            " number (not one of its fiscal years, e.g. twelve months to a quarter end,"
            " or no consistent numbering to count from)."
        )
    if fiscal.breaks and any("fiscal-year label unclear" in p for p in parts):
        steps = "; ".join(
            f"{fiscal.annual[a].fy} for the year ended {a}, then {fiscal.annual[b].fy} for"
            f" the year ended {b}"
            for a, b in fiscal.breaks[-3:]
        )
        parts.append(
            "'Unclear': the fiscal-year numbers in the company's annual reports do not"
            f" advance by one a year ({steps}); a number that does not fit the numbering"
            " most of its recent reports use is not used to name the year."
        )
    return ToolResponse(
        markdown="\n".join(parts),
        structured={"cik": cik, "entity": facts.get("entityName"), "concepts": shown},
        meta={"provider": "sec-xbrl", "unmatched": unmatched},
    )


SPEC = ToolSpec(
    name="sec_reported_financials",
    display_name="research.sec_reported_financials",
    tier="core",
    description=_DESCRIPTION,
    request_schema=ReportedFinancialsRequest,
    handler=_handler,
    tags=("sec", "filings", "research", "fundamentals"),
)
