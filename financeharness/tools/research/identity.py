"""Which company or instrument a market symbol names — facts with their sources.

A symbol alone can name several things: "ASX:XYZ" is a company listed in
Sydney while the US ticker XYZ may be an unrelated US company; "^VIX" is an
index, not a company; one ticker can belong to more than one SEC filer over the
years. This
module reports what the SEC's own records say about a symbol and leaves the
choice to the model; it never swaps one company or instrument for another.

Sources, each named in what the tools print:
- the SEC's current ticker list (company_tickers.json): who holds a US ticker now;
- EDGAR full-text search for "symbol <X>" in the main document of 10-K, 10-Q,
  20-F and 40-F reports: filers whose own reports state the symbol, with the
  filing dates of those reports (a US filer states its ticker in its annual
  report, e.g. 'listed on the NYSE under the symbol "XYZ"');
- EDGAR company names and filing records (data.sec.gov submissions): other
  filers with the holder's name and address, and which candidates filed
  reports in the dates a request names;
- for a non-US listing, the price source's name for it, compared with the
  names in the SEC's ticker list.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import re

_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"
_SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
_STATED_FORMS = "10-K,10-K405,10-KSB,10-Q,10-QSB,20-F,40-F"
_REPORT_FORMS = frozenset({"10-K", "10-K405", "10-KSB", "10-KT", "10-Q", "10-QSB", "20-F", "40-F"})
_TOO_COMMON = 1000  # "symbol S" matches every "Trading Symbol(s)" cover page
_MAX_CANDIDATES = 6
_NAME_TIMEOUT_S = 10.0
_PRESENT_DAYS = 730  # with no dates, "now" is the last two years of reports

# Listings outside the US. Prefix notation ("ASX:XYZ") is Google Finance's and
# many questions'; suffix notation ("XYZ.AX") is the price source's (Yahoo).
_NON_US_PREFIXES = {
    "ASX": ("the Australian Securities Exchange (ASX)", ".AX"),
    "LSE": ("the London Stock Exchange (LSE)", ".L"),
    "LON": ("the London Stock Exchange (LSE)", ".L"),
    "IDX": ("the Indonesia Stock Exchange (IDX)", ".JK"),
    "JKSE": ("the Indonesia Stock Exchange (IDX)", ".JK"),
    "KLSE": ("Bursa Malaysia (KLSE)", ".KL"),
    "MYX": ("Bursa Malaysia (KLSE)", ".KL"),
    "BURSA": ("Bursa Malaysia (KLSE)", ".KL"),
    "SGX": ("the Singapore Exchange (SGX)", ".SI"),
    "SES": ("the Singapore Exchange (SGX)", ".SI"),
    "HKEX": ("the Hong Kong Stock Exchange (HKEX)", ".HK"),
    "HKG": ("the Hong Kong Stock Exchange (HKEX)", ".HK"),
    "SEHK": ("the Hong Kong Stock Exchange (HKEX)", ".HK"),
    "TSE": ("TSE (the Tokyo Stock Exchange; some sources use TSE for Toronto)", None),
    "TYO": ("the Tokyo Stock Exchange", ".T"),
    "JPX": ("the Tokyo Stock Exchange", ".T"),
    "TSX": ("the Toronto Stock Exchange (TSX)", ".TO"),
    "TSXV": ("the TSX Venture Exchange", ".V"),
    "CVE": ("the TSX Venture Exchange", ".V"),
    "NSE": ("the National Stock Exchange of India (NSE)", ".NS"),
    "BSE": ("BSE (the Bombay Stock Exchange)", ".BO"),
    "SHA": ("the Shanghai Stock Exchange", ".SS"),
    "SSE": ("the Shanghai Stock Exchange", ".SS"),
    "SHE": ("the Shenzhen Stock Exchange", ".SZ"),
    "SZSE": ("the Shenzhen Stock Exchange", ".SZ"),
    "KRX": ("the Korea Exchange (KRX)", ".KS"),
    "KOSDAQ": ("KOSDAQ (Korea Exchange)", ".KQ"),
    "TPE": ("the Taiwan Stock Exchange", ".TW"),
    "TWSE": ("the Taiwan Stock Exchange", ".TW"),
    "EPA": ("Euronext Paris", ".PA"),
    "AMS": ("Euronext Amsterdam", ".AS"),
    "EBR": ("Euronext Brussels", ".BR"),
    "ELI": ("Euronext Lisbon", ".LS"),
    "BIT": ("Borsa Italiana (Milan)", ".MI"),
    "ETR": ("Xetra (Deutsche Boerse)", ".DE"),
    "XETRA": ("Xetra (Deutsche Boerse)", ".DE"),
    "FRA": ("the Frankfurt Stock Exchange", ".F"),
    "SWX": ("SIX Swiss Exchange", ".SW"),
    "SIX": ("SIX Swiss Exchange", ".SW"),
    "VTX": ("SIX Swiss Exchange", ".SW"),
    "STO": ("Nasdaq Stockholm", ".ST"),
    "CPH": ("Nasdaq Copenhagen", ".CO"),
    "HEL": ("Nasdaq Helsinki", ".HE"),
    "OSL": ("Oslo Bors", ".OL"),
    "BME": ("Bolsa de Madrid", ".MC"),
    "VIE": ("the Vienna Stock Exchange", ".VI"),
    "WSE": ("the Warsaw Stock Exchange", ".WA"),
    "JSE": ("the Johannesburg Stock Exchange (JSE)", ".JO"),
    "NZX": ("NZX (New Zealand's Exchange)", ".NZ"),
    "NZE": ("NZX (New Zealand's Exchange)", ".NZ"),
    "SET": ("the Stock Exchange of Thailand", ".BK"),
    "TASE": ("the Tel Aviv Stock Exchange", ".TA"),
    "TADAWUL": ("the Saudi Exchange (Tadawul)", ".SR"),
    "BMV": ("the Mexican Stock Exchange (BMV)", ".MX"),
    "BVMF": ("B3 (Brazil)", ".SA"),
    "HOSE": ("the Ho Chi Minh City Stock Exchange", ".VN"),
}
_US_PREFIXES = frozenset(
    {
        "NYSE",
        "NASDAQ",
        "NASDAQGS",
        "NASDAQGM",
        "NASDAQCM",
        "NYSEARCA",
        "NYSEAMERICAN",
        "NYSEMKT",
        "AMEX",
        "ARCA",
        "BATS",
        "CBOE",
        "CBOEBZX",
        "OTC",
        "OTCMKTS",
        "OTCQX",
        "OTCQB",
        "PINK",
        "US",
        "NMS",
        "NYQ",
        "NGM",
        "NCM",
        "PCX",
        "ASE",
    }
)
_SUFFIXES = {suffix: name for name, suffix in _NON_US_PREFIXES.values() if suffix} | {
    ".IL": "the London Stock Exchange (international order book)",
    ".NE": "Cboe Canada",
    ".CN": "the Canadian Securities Exchange",
    ".BE": "the Berlin Stock Exchange",
    ".DU": "the Dusseldorf Stock Exchange",
    ".HM": "the Hamburg Stock Exchange",
    ".MU": "the Munich Stock Exchange",
    ".SG": "the Stuttgart Stock Exchange",
    ".IR": "Euronext Dublin",
    ".AT": "the Athens Stock Exchange",
    ".IS": "Borsa Istanbul",
    ".TWO": "the Taipei Exchange",
    ".PS": "the Philippine Stock Exchange",
    ".KW": "Boursa Kuwait",
    ".QA": "the Qatar Stock Exchange",
}
# Bloomberg's "XYZ AU Equity" notation: the code after the symbol is the market.
_BLOOMBERG_US = frozenset({"US", "UN", "UW", "UQ", "UA", "UR", "UP", "UF", "UV"})
_BLOOMBERG = {
    "AU": "the Australian Securities Exchange (ASX)",
    "LN": "the London Stock Exchange (LSE)",
    "SP": "the Singapore Exchange (SGX)",
    "MK": "Bursa Malaysia (KLSE)",
    "IJ": "the Indonesia Stock Exchange (IDX)",
    "HK": "the Hong Kong Stock Exchange (HKEX)",
    "JT": "the Tokyo Stock Exchange",
    "JP": "a Japanese exchange",
    "CN": "a Canadian exchange",
    "CT": "the Toronto Stock Exchange (TSX)",
    "GR": "a German exchange",
    "GY": "Xetra (Deutsche Boerse)",
    "FP": "Euronext Paris",
    "NA": "Euronext Amsterdam",
    "IM": "Borsa Italiana (Milan)",
    "SW": "SIX Swiss Exchange",
    "SE": "SIX Swiss Exchange",
    "SS": "Nasdaq Stockholm",
    "DC": "Nasdaq Copenhagen",
    "NO": "Oslo Bors",
    "FH": "Nasdaq Helsinki",
    "SM": "Bolsa de Madrid",
    "KS": "the Korea Exchange (KRX)",
    "TT": "the Taiwan Stock Exchange",
    "IN": "an Indian exchange",
    "IB": "BSE (Bombay)",
    "IS": "the National Stock Exchange of India",
    "CH": "a mainland China exchange",
    "TB": "the Stock Exchange of Thailand",
    "PM": "the Philippine Stock Exchange",
    "NZ": "NZX (New Zealand's Exchange)",
    "SJ": "the Johannesburg Stock Exchange (JSE)",
    "MM": "the Mexican Stock Exchange (BMV)",
    "BZ": "B3 (Brazil)",
}
# Index symbols: "^GSPC" (the price source's notation), "NDX.GI" (Wind's global
# indexes), and well-known index names when no US company holds that ticker.
_INDEX_SUFFIXES = (".GI", ".HI", ".CSI", ".SPI")
_INDEX_NAMES = frozenset(
    {
        "SPX",
        "GSPC",
        "NDX",
        "IXIC",
        "DJI",
        "DJIA",
        "INDU",
        "DJT",
        "DJU",
        "VIX",
        "VXN",
        "VVIX",
        "RUT",
        "RUA",
        "RUI",
        "OEX",
        "NYA",
        "SOX",
        "XAU",
        "HSI",
        "N225",
        "NKY",
        "FTSE",
        "UKX",
        "DAX",
        "GDAXI",
        "CAC",
        "FCHI",
        "SX5E",
        "STOXX50E",
        "STI",
        "KLCI",
        "JKSE",
        "AXJO",
        "XJO",
        "NIFTY",
        "NSEI",
        "SENSEX",
        "BSESN",
        "TNX",
        "TYX",
        "IRX",
        "FVX",
        "DXY",
        "MOVE",
        "SPBTC",
        "SPETH",
        "SPGSCI",
    }
)
_INDEX_NAME_RX = re.compile(
    r"\bINDEX\b|\bS&P\s?500\b|\bNASDAQ[- ]?(?:100|COMPOSITE)\b|\bDOW JONES\b|\bRUSSELL\s?\d{3,4}\b"
)
_OTHER_RX = re.compile(r"=[XF]$|^[A-Z0-9]{2,10}-(?:USD|USDT|USDC|EUR|GBP|JPY|BTC|ETH)$")
_CIK_RX = re.compile(r"CIK\s*0*(\d{1,10})")

# Words dropped when comparing company names: legal forms and their local
# equivalents (Indonesia's PT/Tbk/Persero, Malaysia's Berhad, ...).
_LEGAL_WORDS = frozenset(
    {
        "INC",
        "INCORPORATED",
        "CORP",
        "CORPORATION",
        "CO",
        "COMPANY",
        "LTD",
        "LIMITED",
        "PLC",
        "PUBLIC",
        "LLC",
        "LP",
        "L",
        "P",
        "THE",
        "TBK",
        "PT",
        "PERSERO",
        "BHD",
        "BERHAD",
        "SA",
        "AG",
        "NV",
        "SE",
        "ASA",
        "AB",
        "OYJ",
        "SPA",
        "KK",
        "DE",
        "NEW",
    }
)
_STEM_WORDS = _LEGAL_WORDS | {"HOLDINGS", "HOLDING", "GROUP"}


@dataclasses.dataclass
class Symbol:
    """A symbol as given, and what its shape says it is."""

    raw: str
    kind: str  # "us", "cik", "non_us", "index" or "other" (currency, futures, crypto)
    key: str  # the SEC-style ticker ("BRK-B"), the listing's local code, or the CIK
    exchange: str | None = None
    price_symbol: str | None = None  # the price source's notation for a non-US listing


@dataclasses.dataclass
class Candidate:
    """One SEC filer a symbol may name, with the evidence for it."""

    cik: str
    name: str
    holder: bool = False  # holds the ticker in the SEC's current list
    stated: tuple[int, str, str] | None = None  # (reports, first filed, last filed)
    same_name: str = ""  # how it relates to the holder by name, when it does
    tickers_now: tuple[str, ...] = ()
    in_period: list[str] | None = None  # reports filed in the dates checked; None: not checked
    near: bool | None = None  # filed reports within a year of the dates checked; None: unknown

    def describe(self, key):
        bits = []
        if self.holder:
            bits.append(f"holds {key} in the SEC's current ticker list")
        if self.stated:
            n, first, last = self.stated
            bits.append(
                f"{n} of its reports filed {first} to {last} state 'symbol {key}'"
                if n > 1
                else f"its report filed {first} states 'symbol {key}'"
            )
        if self.same_name:
            bits.append(self.same_name)
        if not self.holder:
            bits.append(
                f"its ticker(s) now: {', '.join(self.tickers_now)}"
                if self.tickers_now
                else "no ticker in the SEC's current list"
            )
        if self.in_period is not None:
            shown = ", ".join(self.in_period[:3]) + (", ..." if len(self.in_period) > 3 else "")
            bits.append(f"10-K/10-Q/20-F/40-F filed in the dates checked: {shown or 'none'}")
        return f"{self.name} (CIK {self.cik}): " + "; ".join(bits)


@dataclasses.dataclass
class Resolution:
    """What is known about one symbol, and the CIKs a tool should use."""

    symbol: Symbol
    candidates: list[Candidate] = dataclasses.field(default_factory=list)
    ciks: list[str] = dataclasses.field(default_factory=list)  # to use; [] = none
    error: str = ""  # set when no CIK should be used
    note: str = ""  # facts to show with the result


@dataclasses.dataclass
class Record:
    """A filer's EDGAR record (data.sec.gov submissions)."""

    cik: str
    name: str
    tickers: tuple[str, ...]
    address: tuple[str, str]
    filings: list[tuple[str, str, str, str]]  # (filed, form, accession, primary document)
    pages: list[dict]  # older filing pages not loaded yet


_MAX_RECORDS = 512  # filer records kept per process; the least recently used go first
_RECORDS: dict[str, Record | None] = {}
_STATED: dict[str, dict] = {}
_SAME_NAME: dict[str, list[Candidate]] = {}
_FOREIGN_NAMES: dict[str, str | None] = {}
_CIK_TITLES: dict[str, str] = {}
_CIK_TICKERS: dict[str, tuple[str, ...]] = {}


def _filings():
    from financeharness.tools.research import filings

    return filings


async def current_tickers():
    """The SEC's current ticker list as {ticker: CIK}, fetched once per process."""
    filings = _filings()
    if not filings._TICKER_CIKS or not _CIK_TITLES:
        data = await filings._get_json(filings._TICKERS_URL, None)
        by_cik: dict[str, list[str]] = {}
        for r in data.values():
            ticker, cik = str(r["ticker"]).upper(), str(r["cik_str"])
            filings._TICKER_CIKS[ticker] = cik
            _CIK_TITLES.setdefault(cik, " ".join(str(r.get("title") or "").split()))
            by_cik.setdefault(cik, []).append(ticker)
        _CIK_TICKERS.update({c: tuple(t) for c, t in by_cik.items()})
    return filings._TICKER_CIKS


def classify(raw, sec_tickers):
    """What the shape of ``raw`` says it is: a US ticker, a CIK, a non-US listing,
    an index, or a currency/futures/crypto symbol. ``sec_tickers`` is the SEC's
    current list, so "BRK.B" (BRK-B there) reads as a US share class."""
    s = " ".join(raw.strip().upper().split())
    m = _CIK_RX.fullmatch(s)
    if m:
        return Symbol(raw, "cik", str(int(m.group(1))))
    m = re.fullmatch(r"([A-Z0-9.\-/&^]+)\s+([A-Z]{2})(?:\s+EQUITY)?", s)
    if m and m.group(2) in _BLOOMBERG_US:
        s = m.group(1)
    elif m and m.group(2) in _BLOOMBERG:
        return Symbol(raw, "non_us", m.group(1), _BLOOMBERG[m.group(2)])
    if ":" in s:
        prefix, _, code = s.partition(":")
        prefix, code = re.sub(r"[\s\-_]", "", prefix), code.strip()
        if prefix in _US_PREFIXES or prefix.startswith(("NYSE", "NASDAQ", "OTC")):
            s = code
        elif prefix.startswith("INDEX"):  # Google Finance: "INDEXSP:.INX", "INDEXCBOE:VIX"
            return Symbol(raw, "index", code)
        elif prefix in _NON_US_PREFIXES:
            exchange, suffix = _NON_US_PREFIXES[prefix]
            return Symbol(raw, "non_us", code, exchange, f"{code}{suffix}" if suffix else None)
        else:
            return Symbol(raw, "non_us", code, f"the exchange '{prefix}'")
    if s.startswith("^") or s.endswith(_INDEX_SUFFIXES):
        return Symbol(raw, "index", s)
    if _OTHER_RX.search(s):
        return Symbol(raw, "other", s)
    if "." in s:
        base, suffix = s.rsplit(".", 1)
        if f"{base}-{suffix}" in sec_tickers:
            return Symbol(raw, "us", f"{base}-{suffix}")
        if f".{suffix}" in _SUFFIXES and base:
            return Symbol(raw, "non_us", base, _SUFFIXES[f".{suffix}"], s)
    key = re.sub(r"[./ ]", "-", s)
    if key not in sec_tickers and (key in _INDEX_NAMES or _INDEX_NAME_RX.search(s)):
        return Symbol(raw, "index", s)
    return Symbol(raw, "us", key)


def _words(name):
    return re.sub(r"[^A-Z0-9]+", " ", (name or "").upper()).split()


def _name_key(name, drop=_LEGAL_WORDS):
    return " ".join(w for w in _words(name) if w not in drop)


def _stem(name):
    """The name without legal forms, 'Holdings' or 'Group', and without spaces:
    'AcmeWidgets Holdings Corp' and 'ACME WIDGETS CORP' are both 'ACMEWIDGETS'."""
    return _name_key(name, _STEM_WORDS).replace(" ", "")


def _display_tickers(text):
    """'EXAMPLE HOLDINGS, INC.  (XYZ)  (CIK 0000123456)' -> ['XYZ']."""
    m = re.search(r"\(([A-Z0-9.,\- ]+)\)\s*\(CIK \d+\)\s*$", text or "")
    return [t.strip() for t in m.group(1).split(",")] if m else []


def _display_name(text):
    """'EXAMPLE HOLDINGS, INC.  (XYZ)  (CIK 0000123456)' -> the name."""
    text = re.sub(r"\s*\(CIK \d+\)\s*$", "", text or "")
    text = re.sub(r"\s*\([A-Z0-9.,\- ]+\)\s*$", "", text)
    return " ".join(text.split())


def _period_bounds(period):
    """(start, end) ISO dates from a (start, end) pair whose ends may be None."""
    start, end = period
    return start or "2001-01-01", end or datetime.date.today().isoformat()


async def _stated_users(key):
    """{CIK: (reports, first filed, last filed, name)} for filers whose own 10-K,
    10-Q, 20-F or 40-F states 'symbol <key>' (EDGAR full-text search): in its
    main document or annual-report exhibit (EX-13), or in any document EDGAR
    labels with that filer's ticker <key>. Other exhibits are left out: they
    often quote other companies' symbols."""
    if key in _STATED:
        return _STATED[key]
    filings = _filings()
    per: dict[str, tuple[int, str, str, str]] = {}
    params = {"q": f'"symbol {key}"', "forms": _STATED_FORMS}
    data = await filings._get_json(filings._SEARCH_URL, params)
    hits = data.get("hits") or {}
    total = (hits.get("total") or {}).get("value", 0)
    pages = [hits.get("hits") or []]
    if total >= _TOO_COMMON:
        pages = []
    elif total > filings._PAGE_SIZE:
        more = await filings._get_json(
            filings._SEARCH_URL, {**params, "from": str(filings._PAGE_SIZE)}
        )
        pages.append((more.get("hits") or {}).get("hits") or [])
    for hit in (h for page in pages for h in page):
        src = hit.get("_source") or {}
        form = (src.get("form") or "").upper()
        doc = (src.get("file_type") or "").upper()
        own_report = bool(form) and (doc == form or doc.startswith("EX-13"))
        filed = src.get("file_date") or ""
        for cik, shown in zip(src.get("ciks") or [], src.get("display_names") or [], strict=False):
            if not (own_report or key in _display_tickers(shown)):
                continue
            cik = str(int(cik))
            n, first, last, name = per.get(cik, (0, filed, filed, ""))
            if filed >= last or not name:  # the name it filed under most recently
                name = _display_name(shown)
            per[cik] = (n + 1, min(first, filed), max(last, filed), name)
    _STATED[key] = per
    return per


async def record(cik):
    """The filer's EDGAR record, or None when the SEC has none."""
    cik = str(int(cik))
    if cik in _RECORDS:
        _RECORDS[cik] = _RECORDS.pop(cik)  # most recently used last
        return _RECORDS[cik]
    filings = _filings()
    try:
        data = await filings._get_json(_SUBMISSIONS_URL.format(cik=cik), None)
    except Exception:  # noqa: BLE001 — a missing record is reported as unknown
        _keep_record(cik, None)
        return None
    biz = (data.get("addresses") or {}).get("business") or {}
    rec = Record(
        cik=cik,
        name=" ".join(str(data.get("name") or "").split()),
        tickers=tuple(data.get("tickers") or ()),
        address=(str(biz.get("city") or "").upper(), str(biz.get("stateOrCountry") or "").upper()),
        filings=_rows((data.get("filings") or {}).get("recent") or {}),
        pages=list((data.get("filings") or {}).get("files") or []),
    )
    _keep_record(cik, rec)
    return rec


def _keep_record(cik, rec):
    """Cache ``rec``, dropping the least recently used records past _MAX_RECORDS."""
    _RECORDS.pop(cik, None)
    _RECORDS[cik] = rec
    while len(_RECORDS) > _MAX_RECORDS:
        del _RECORDS[next(iter(_RECORDS))]


def _rows(block):
    forms = block.get("form") or []
    dates = block.get("filingDate") or []
    accs = block.get("accessionNumber") or []
    docs = block.get("primaryDocument") or [""] * len(forms)
    return [
        (dates[i], forms[i], accs[i], docs[i] if i < len(docs) else "")
        for i in range(min(len(forms), len(dates), len(accs)))
    ]


async def _filings_between(rec, start, end):
    """The record's filings dated ``start``..``end``, loading older pages as needed."""
    filings = _filings()
    for page in list(rec.pages):
        if page.get("filingFrom", "9999") <= end and page.get("filingTo", "0000") >= start:
            try:
                data = await filings._get_json(
                    _SUBMISSIONS_PAGE_URL.format(name=page["name"]), None
                )
                rec.filings.extend(_rows(data))
            except Exception:  # noqa: BLE001 — an older page that fails is left out
                pass
            rec.pages.remove(page)
    return [f for f in rec.filings if start <= f[0] <= end]


async def _same_name_filers(holder):
    """Other filers with the holder's name (legal forms and 'Holdings'/'Group'
    aside) and business address that filed annual or quarterly reports."""
    if holder.cik in _SAME_NAME:
        return _SAME_NAME[holder.cik]
    filings = _filings()
    stem = _stem(holder.name)
    out: list[Candidate] = []
    if len(stem) >= 3:
        query = " ".join(
            w for w in holder.name.replace(",", " ").split() if _name_key(w, _STEM_WORDS)
        )
        data = await filings._get_json(filings._SEARCH_URL, {"keysTyped": query or stem})
        same = []
        for hit in (data.get("hits") or {}).get("hits") or []:
            cik = str(int(hit.get("_id") or 0))
            name = _display_name((hit.get("_source") or {}).get("entity") or "")
            if cik not in ("0", holder.cik) and _stem(name) == stem:
                same.append(cik)
        if same:
            own = await record(holder.cik)
            for cik in same[:4]:
                rec = await record(cik)
                if not (rec and own and rec.address == own.address and rec.address[0]):
                    continue
                if not any(f[1] in _REPORT_FORMS for f in rec.filings):
                    continue
                out.append(
                    Candidate(
                        cik,
                        rec.name,
                        tickers_now=rec.tickers,
                        same_name="same name and business address as the current holder (legal"
                        " form, 'Holdings' and 'Group' aside); no report found stating the ticker",
                    )
                )
    _SAME_NAME[holder.cik] = out
    return out


async def _foreign_name(price_symbol):
    """The price source's name for a non-US listing (e.g. 'XYZ Limited')."""
    if price_symbol in _FOREIGN_NAMES:
        return _FOREIGN_NAMES[price_symbol]
    name = None
    try:
        import yfinance as yf

        info = await asyncio.wait_for(
            asyncio.to_thread(lambda: yf.Ticker(price_symbol).info), _NAME_TIMEOUT_S
        )
        name = (info or {}).get("longName") or (info or {}).get("shortName")
    except Exception:  # noqa: BLE001 — the name is optional
        name = None
    _FOREIGN_NAMES[price_symbol] = name
    return name


async def _non_us(sym):
    """The message for a non-US listing: no US SEC filer. When the price source's
    name for the listing matches exactly one name in the SEC's ticker list and
    that filer has filed annual reports (10-K, 20-F or 40-F), it is named as a
    candidate with its CIK."""
    text = f"no US SEC filer for '{sym.raw}'; it is listed on {sym.exchange}"
    foreign = await _foreign_name(sym.price_symbol) if sym.price_symbol else None
    if foreign and _name_key(foreign):
        matches = {c for c, t in _CIK_TITLES.items() if _name_key(t) == _name_key(foreign)}
        rec = await record(matches.pop()) if len(matches) == 1 else None
        annual = sorted(f for f in rec.filings if f[1] in ("10-K", "20-F", "40-F")) if rec else []
        if annual:
            tickers = ", ".join(_CIK_TICKERS.get(rec.cik, ())) or "none"
            text += (
                f". A company of the same name files annual reports with the SEC:"
                f" {_CIK_TITLES.get(rec.cik, rec.name)} (CIK {rec.cik}; US ticker(s)"
                f" {tickers}; latest {annual[-1][1]} filed {annual[-1][0]}) — the price"
                f" source names {sym.price_symbol} '{foreign}'. To use its filings, give"
                f" its CIK ({rec.cik})"
            )
    return text + "."


async def _mark_period(cands, start, end):
    for c in cands:
        rec = await record(c.cik)
        if rec is None:
            c.in_period = []
            continue
        rows = await _filings_between(rec, _shift(start, -365), _shift(end, 365))
        reports = sorted(r for r in rows if r[1] in _REPORT_FORMS)
        c.near = bool(reports)
        c.in_period = [
            f"{form} filed {filed}" for filed, form, _, _ in reports if start <= filed <= end
        ]


def _shift(day, days):
    return (datetime.date.fromisoformat(day) + datetime.timedelta(days=days)).isoformat()


def _in_window(c, cands, window):
    """Whether candidate ``c`` is tied to ``window`` (start, end), by the filing
    dates of the reports that state the ticker.

    An earlier user: from a year before its first such report to a year after its
    last one (or after the holder's first, if sooner). The holder: whenever it
    filed reports within a year of the window, unless an earlier user is tied to
    the window and the holder's use starts later — a year before its first such
    report, or before the last earlier user stopped, whichever is sooner. A
    same-name filer: when it filed reports in the window and the holder had not
    stated the ticker by the window's start."""
    start, end = window
    holder = next((d for d in cands if d.holder), None)
    holder_first = holder.stated[1] if holder and holder.stated else None

    def earlier_tied(d):
        last = min(d.stated[2], holder_first) if holder_first else d.stated[2]
        return _shift(d.stated[1], -365) <= end and _shift(last, 365) >= start

    if c.holder:
        if c.near is False:
            return False
        earlier = [d for d in cands if d.stated and not d.holder]
        if not any(earlier_tied(d) for d in earlier):
            return True
        begins = [max(d.stated[2] for d in earlier)] + ([holder_first] if holder_first else [])
        return _shift(min(begins), -365) <= end
    if c.stated:
        return earlier_tied(c)
    return bool(c.in_period) and bool(holder_first) and holder_first > start


async def resolve(raw, period=None, single=False):
    """What the SEC's records say ``raw`` names, and the CIK(s) a tool should use.

    ``period`` is the (start, end) of the dates the request names (either may be
    None), or None for the last two years. With several candidate filers, those
    tied to the period are used (see ``_in_window``; all of them when none is),
    and each is listed with the 10-K, 10-Q, 20-F and 40-F reports it filed in the
    period. ``single`` asks for exactly one CIK: several tied to the period is an
    error that lists them all.
    """
    tickers = await current_tickers()
    sym = classify(raw, tickers)
    res = Resolution(sym)
    if sym.kind == "cik":
        res.ciks = [sym.key]
        return res
    if sym.kind == "index":
        res.error = f"no SEC filer for '{raw}': it is an index symbol, not a company's ticker"
        return res
    if sym.kind == "other":
        res.error = (
            f"no SEC filer for '{raw}': it is a currency, futures or crypto symbol,"
            " not a company's ticker"
        )
        return res
    if sym.kind == "non_us":
        res.error = await _non_us(sym)
        return res

    key = sym.key
    cands: list[Candidate] = []
    holder_cik = tickers.get(key)
    stated = {} if key.isdigit() else await _stated_users(key)
    by_count = sorted(stated.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
    if holder_cik:
        s = stated.get(holder_cik)
        holder = Candidate(
            holder_cik,
            _CIK_TITLES.get(holder_cik, holder_cik),
            holder=True,
            stated=s[:3] if s else None,
            tickers_now=_CIK_TICKERS.get(holder_cik, ()),
        )
        cands.append(holder)
        since = s[1] if s else None
        for cik, (n, first, last, name) in by_count:
            if cik == holder_cik:
                continue
            if since is None or first < since:  # an earlier user: stated it before the holder
                cands.append(
                    Candidate(
                        cik, name, stated=(n, first, last), tickers_now=_CIK_TICKERS.get(cik, ())
                    )
                )
            elif _stem(name) == _stem(holder.name):  # files the holder's reports with it
                cands.append(
                    Candidate(
                        cik,
                        name,
                        tickers_now=_CIK_TICKERS.get(cik, ()),
                        same_name=f"same name as the current holder; co-files reports stating"
                        f" 'symbol {key}' with it from {first}",
                    )
                )
        known = {c.cik for c in cands}
        cands += [c for c in await _same_name_filers(holder) if c.cik not in known]
    else:
        for cik, (n, first, last, name) in by_count:
            cands.append(
                Candidate(cik, name, stated=(n, first, last), tickers_now=_CIK_TICKERS.get(cik, ()))
            )
    cands = cands[:_MAX_CANDIDATES]
    res.candidates = cands
    sources = (
        "sources: the SEC's current ticker list; EDGAR full-text search of 10-K,"
        f" 10-Q, 20-F and 40-F reports for 'symbol {key}'"
    )
    if not cands:
        res.error = (
            f"no SEC filer found for '{raw}' ({sources}) — for a delisted or renamed"
            " company, put its name in query instead"
        )
        return res
    if len(cands) == 1:
        res.ciks = [cands[0].cik]
        if not cands[0].holder:
            res.note = (
                f"Ticker {key} is not in the SEC's current ticker list; one SEC filer"
                f" states it in its reports ({sources}): {cands[0].describe(key)}."
                " Using that filer."
            )
        return res

    if period and (period[0] or period[1]):
        window, defaulted = _period_bounds(period), False
    else:  # no dates: the present decides which filer the ticker means
        today = datetime.date.today()
        window = ((today - datetime.timedelta(days=_PRESENT_DAYS)).isoformat(), today.isoformat())
        defaulted = True
    await _mark_period(cands, *window)
    relevant = [c for c in cands if _in_window(c, cands, window)] or cands
    if any(c.same_name for c in cands):
        sources += "; EDGAR company names and addresses"
    checked = f"dates checked: {window[0]} to {window[1]}"
    checked += ", the last two years, as no dates were given" if defaulted else ""
    if len(relevant) == 1 and relevant[0].holder:
        # The common case: only the current holder is tied to the dates. One line
        # names the others, so nothing is switched or hidden silently.
        def when(c):
            if not c.stated:
                return "same name"
            first, last = c.stated[1][:4], c.stated[2][:4]
            return f"stated it in reports filed {first}" + (f"-{last}" if last != first else "")

        others = "; ".join(f"{c.name} (CIK {c.cik}, {when(c)})" for c in cands if not c.holder)
        res.ciks = [relevant[0].cik]
        res.note = (
            f"Ticker {key}: using {relevant[0].name} (CIK {relevant[0].cik}), its holder"
            f" in the SEC's current ticker list. Other SEC filers tied to '{key}', not to"
            f" these dates ({checked}): {others} ({sources}). To use one of them, give"
            " its CIK."
        )
        return res
    lines = [
        f"Ticker {key} has more than one SEC filer ({sources}):",
        *(f"- {c.describe(key)}" for c in cands),
    ]
    if single and len(relevant) > 1:
        lines.append(
            f"More than one of them could be meant ({checked}); give the CIK of the one"
            f" you mean instead of the ticker (e.g. 'CIK{relevant[0].cik}')."
        )
        res.error = "\n".join(lines)
        return res
    res.ciks = [c.cik for c in relevant]
    if relevant is cands:
        why = f"all of them, as none is tied to the dates checked ({checked})"
    else:
        why = f"the one(s) whose reports tie them to the dates checked ({checked})"
    used = ", ".join(f"{c.name} (CIK {c.cik})" for c in relevant)
    lines.append(f"Using {used}: {why}. To use one filer only, give its CIK.")
    res.note = "\n".join(lines)
    return res
