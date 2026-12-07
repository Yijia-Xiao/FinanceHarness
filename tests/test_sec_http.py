"""Tests for ``sec_http``: the shared sec.gov response cache, the node-wide rate
limit and the retries when sec.gov throttles.

Most tests run against a local stub server: sec.gov requests are routed to it
through ``sec_http._transport``, so they take the real code paths
(``filings._get_json``, ``visit_fetch.http_fetch``) with sec.gov URLs. The
``test_live_*`` test makes a few slow requests to sec.gov itself. It is opt-in:
it runs only when ``FH_SEC_LIVE=1`` and ``FH_SEC_USER_AGENT`` names the client
(the SEC asks automated clients for a name and a contact email).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

from financeharness.tools.research import cache as fetch_cache
from financeharness.tools.research import (
    filings,
    find,
    identity,
    sec_http,
    visit_fetch,
    xbrl,
)

REPO = Path(__file__).resolve().parent.parent
_SEC_SETTINGS = ("FH_SEC_CACHE_DIR", "FH_SEC_MAX_RPS", "FH_SEC_RATE_FILE")

THROTTLE_PAGE = (
    b"<html><body><h1>Your Request Originates from an Undeclared Automated Tool</h1>"
    b"<p>Request Rate Threshold Exceeded</p></body></html>"
)
UNDECLARED_PAGE = (
    b"<html><body><h1>Your Request Originates from an Undeclared Automated Tool</h1></body></html>"
)
# A filing-like page in Windows-1252 with characters outside ASCII, so a cached
# copy must decode exactly as the network's does.
FILING_PAGE = (
    "<html><body><p>Café “Results” — Q3</p>"
    "<table><tr><td>Revenue</td><td>$</td><td>1,234</td><td>)</td></tr></table>"
    '<a href="ex99.htm">EX-99.1 press release</a></body></html>'
).encode("windows-1252")
FAST_WAITS = (0.05, 0.1, 0.2)


@pytest.fixture(autouse=True)
def _no_sec_settings(monkeypatch):
    """Each test sets the sec_http settings it needs; none come from the environment."""
    for name in _SEC_SETTINGS:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------- stub server #
class _Stub:
    """A local server standing in for sec.gov; records every request it answers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.hits: list[tuple[float, str, str]] = []  # (time, path, user agent)
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                now = time.time()
                path = urlsplit(self.path).path
                with stub.lock:
                    n = sum(1 for _, p, _ in stub.hits if p == path)
                    stub.hits.append((now, path, self.headers.get("User-Agent", "")))
                status, ctype, body, extra = stub.answer(path, n)
                if status is None:
                    return
                self.send_response(status)
                if ctype:
                    self.send_header("Content-Type", ctype)
                for k, v in extra.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass  # a client that timed out and left is expected here

        self.server = Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, path, n):
        """(status, content type, body, other headers) for the n-th hit (0-based) on ``path``."""
        json_ok = (
            "application/json",
            json.dumps({"hits": {"hits": [], "path": path}}).encode(),
            {},
        )
        kind = path.strip("/").split("/")[0]
        if kind in ("json", "LATEST"):
            return (200, *json_ok)
        if kind == "throttle-twice":
            return (403, "text/html", THROTTLE_PAGE, {}) if n < 2 else (200, *json_ok)
        if kind == "throttle-always":
            return 403, "text/html", THROTTLE_PAGE, {}
        if kind == "too-many":
            return (429, "text/plain", b"slow down", {}) if n < 1 else (200, *json_ok)
        if kind == "forbidden":
            return 403, "text/html", UNDECLARED_PAGE, {}
        if kind == "missing":
            return 404, "text/html", b"<html><body>Not found</body></html>", {}
        if kind == "error":
            return 500, "text/plain", b"internal error", {}
        if kind in ("slow-once", "slow-always"):
            if kind == "slow-always" or n == 0:
                time.sleep(1.0)
            return (200, *json_ok)
        if kind == "page":
            return 200, "text/html; charset=windows-1252", FILING_PAGE, {}
        if kind == "pdf":
            return 200, "application/pdf", bytes(range(256)) * 4, {}
        if kind == "plain":
            return 200, None, "no content type é".encode(), {}
        if kind == "html-for-json":
            return 200, "text/html", b"<html><body>Maintenance</body></html>", {}
        if kind == "redirect":
            return 301, "text/html", b"", {"Location": "/page/" + path.rsplit("/", 1)[-1]}
        return 404, "text/plain", b"unknown stub path", {}

    def count(self, path):
        with self.lock:
            return sum(1 for _, p, _ in self.hits if p == path)

    def times(self, prefix):
        with self.lock:
            return sorted(t for t, p, _ in self.hits if p.startswith(prefix))

    def agents(self):
        with self.lock:
            return {ua for _, _, ua in self.hits}


class _ToStub(httpx.AsyncBaseTransport):
    """Sends each request to the stub; the response keeps the sec.gov request
    (and so its URL), as the network's would."""

    def __init__(self, port):
        self.port = port
        self.inner = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        url = request.url.copy_with(scheme="http", host="127.0.0.1", port=self.port)
        inner = httpx.Request(
            request.method, url, headers=request.headers, extensions=request.extensions
        )  # the timeouts ride here
        resp = await self.inner.handle_async_request(inner)
        return httpx.Response(
            resp.status_code, headers=resp.headers, stream=resp.stream, extensions=resp.extensions
        )


_STUB: _Stub | None = None


def _stub():
    global _STUB
    if _STUB is None:
        _STUB = _Stub()
    return _STUB


@contextlib.contextmanager
def _setting(env=None, waits=FAST_WAITS, stub=True, **attrs):
    """Environment variables, throttle waits and module attributes for one test;
    all restored after. ``attrs``: ``module__name=value``."""
    env = {"FH_SEC_MAX_RPS": "0", "FH_SEC_CACHE_DIR": None, **(env or {})}
    mods = {"sec_http": sec_http, "filings": filings, "visit_fetch": visit_fetch}
    saved_env = {k: os.environ.get(k) for k in env}
    saved = [
        (sec_http, "THROTTLE_WAITS_S", sec_http.THROTTLE_WAITS_S),
        (sec_http, "_transport", sec_http._transport),
    ]
    for spec in attrs:
        mod, name = spec.split("__", 1)
        saved.append((mods[mod], name, getattr(mods[mod], name)))
    try:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        sec_http.THROTTLE_WAITS_S = waits
        if stub:
            sec_http._transport = _ToStub(_stub().port)
        for spec, value in attrs.items():
            mod, name = spec.split("__", 1)
            setattr(mods[mod], name, value)
        yield
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for mod, name, value in saved:
            setattr(mod, name, value)


def _run(coro):
    return asyncio.run(coro)


async def _outcome(coro):
    """The awaited value, or ('error', type, message) for an exception."""
    try:
        return await coro
    except Exception as exc:  # noqa: BLE001
        return ("error", type(exc).__name__, str(exc))


def _entries(folder):
    """Cache entry files under ``folder`` (temporary files left out)."""
    return [p for p in Path(folder).rglob("*") if p.is_file() and not p.name.startswith(".tmp-")]


def _response_facts(resp):
    return (
        resp.status_code,
        resp.headers.get("content-type"),
        resp.content,
        resp.text,
        str(resp.url),
    )


# ------------------------------------------------------- same answer, cached #
def test_cached_response_matches_network():
    """For JSON, a Windows-1252 page, a PDF, a body without a content type and a
    redirect, a cache hit gives the same status, content type, bytes, text and URL."""
    stub = _stub()
    cases = [
        ("https://efts.sec.gov/LATEST/search-index", {"q": '"net sales"', "forms": "10-K"}, False),
        ("https://www.sec.gov/page/a.htm", None, True),
        ("https://www.sec.gov/pdf/a.pdf", None, True),
        ("https://data.sec.gov/plain/a", None, False),
        ("https://www.sec.gov/redirect/b.htm", None, True),
    ]
    with tempfile.TemporaryDirectory() as cache, _setting():
        for url, params, follow in cases:
            kw = {
                "headers": visit_fetch._headers_for(url),
                "timeout": 5.0,
                "follow_redirects": follow,
            }
            plain = _run(sec_http.get(url, params, **kw))
            os.environ["FH_SEC_CACHE_DIR"] = cache
            cold = _run(sec_http.get(url, params, **kw))
            before = len(stub.hits)
            warm = _run(sec_http.get(url, params, **kw))
            os.environ.pop("FH_SEC_CACHE_DIR")
            assert len(stub.hits) == before, f"warm hit went to the network: {url}"
            assert _response_facts(plain) == _response_facts(cold) == _response_facts(warm), url
        # One entry per request address (the redirect's holds where it led).
        assert len(_entries(cache)) == len(cases)


def test_tool_output_same_with_and_without_cache_stub():
    """filings._get_json and visit_fetch.http_fetch give identical results with no
    cache, a cold cache and a warm one (which makes no requests)."""
    stub = _stub()
    calls = [
        lambda: filings._get_json(
            "https://efts.sec.gov/LATEST/search-index", {"q": "x", "from": "0"}
        ),
        lambda: filings._get_json("https://data.sec.gov/json/CIK0000320193.json", None),
        lambda: visit_fetch.http_fetch("https://www.sec.gov/page/filing.htm"),
        lambda: visit_fetch.http_fetch("https://www.sec.gov/redirect/moved.htm"),
        # A redirect stored for visit is no answer for _get_json, which does not follow it.
        lambda: _outcome(filings._get_json("https://www.sec.gov/redirect/moved.htm", None)),
    ]
    with tempfile.TemporaryDirectory() as cache, _setting():
        plain = [_run(c()) for c in calls]
        os.environ["FH_SEC_CACHE_DIR"] = cache
        cold = [_run(c()) for c in calls]
        before = stub.count("/redirect/moved.htm")
        n = len(stub.hits)
        warm = [_run(c()) for c in calls]
        assert plain == cold == warm
        assert plain[2].ok and "Café “Results”" in plain[2].text
        assert plain[4] == ("error", "ToolError", "sec.gov answered HTTP 301")
        # Only the non-following redirect went out again.
        assert len(stub.hits) - n == 1 and stub.count("/redirect/moved.htm") == before + 1


# ------------------------------------------------------------------ the limit #
def _rate_child(port, n, tag, slots_file):
    """One of the rate-limit test's processes: ``n`` uncached requests at once,
    through filings._get_json. Writes the send slots the limiter gave them."""
    sec_http._transport = _ToStub(port)
    slots = []
    reserve = sec_http._reserve

    def logged(interval):
        slot = reserve(interval)
        slots.append(slot)
        return slot

    async def main():
        # Warm-up (not sec.gov, so not paced): the first request in a process loads
        # httpx's connection modules, which would make its paced request late.
        await sec_http.get(f"http://127.0.0.1:{port}/json/warm-{tag}", headers={}, timeout=5.0)
        sec_http._reserve = logged
        await asyncio.gather(
            *(
                filings._get_json("https://efts.sec.gov/LATEST/search-index", {"q": f"{tag}-{i}"})
                for i in range(n)
            )
        )

    asyncio.run(main())
    Path(slots_file).write_text(json.dumps(slots))


def test_rate_limit_holds_across_processes():
    """4 processes x 20 uncached requests stay at or under FH_SEC_MAX_RPS (8)."""
    stub = _stub()
    rps, procs, each = 8, 4, 20
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "FH_SEC_MAX_RPS": str(rps),
            "FH_SEC_RATE_FILE": f"{tmp}/rate",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
        }
        start = time.time()
        children = [
            subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--rate-child",
                    str(stub.port),
                    str(each),
                    f"p{k}",
                    f"{tmp}/slots{k}",
                ],
                env=env,
            )
            for k in range(procs)
        ]
        assert all(c.wait(timeout=120) == 0 for c in children), "a child process failed"
        slots = sorted(
            s for k in range(procs) for s in json.loads(Path(f"{tmp}/slots{k}").read_text())
        )
    t = [x for x in stub.times("/LATEST/search-index") if x >= start]
    assert len(t) == len(slots) == procs * each, (len(t), len(slots))
    # The limiter: the slots it handed the 4 processes are at least 1/rps apart.
    closest = min(b - a for a, b in zip(slots, slots[1:], strict=False))
    # At the server: each request arrives a few ms after its slot (sending takes
    # time, and on a loaded machine a task can wake 100+ ms late), so arrivals are
    # allowed 5% over the rate overall and two extra requests in a second. Without
    # the limit, the 80 requests would all arrive within about a second.
    overall = (len(t) - 1) / (t[-1] - t[0])
    busiest = max(sum(1 for y in t if x <= y < x + 1.0) for x in t)
    late = sorted(a - s for a, s in zip(t, slots, strict=False))
    print(
        f"    {len(t)} requests from {procs} processes in {t[-1] - t[0]:.2f}s;"
        f" slots >= {closest * 1000:.1f} ms apart; arrivals {overall:.3f}/s overall,"
        f" at most {busiest} in any 1 s; arrival after slot: median"
        f" {late[len(late) // 2] * 1000:.1f} ms, max {late[-1] * 1000:.1f} ms"
    )
    assert closest >= 1.0 / rps - 1e-6, closest
    assert overall <= rps * 1.05, overall
    assert busiest <= rps + 2, busiest


def test_limiter_wait_does_not_block_event_loop():
    """While requests wait for slots (2 a second), other tasks keep running."""

    async def main():
        gaps, stop = [], asyncio.Event()

        async def ticker():
            last = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(0.02)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        tick = asyncio.create_task(ticker())
        t0 = time.perf_counter()
        await asyncio.gather(
            *(filings._get_json(f"https://data.sec.gov/json/loop-{i}.json", None) for i in range(4))
        )
        took = time.perf_counter() - t0
        stop.set()
        await tick
        return took, max(gaps)

    with (
        tempfile.TemporaryDirectory() as tmp,
        _setting(env={"FH_SEC_MAX_RPS": "2", "FH_SEC_RATE_FILE": f"{tmp}/rate"}),
    ):
        took, worst = _run(main())
    assert took >= 1.4, took  # 4 requests at 2 a second: slots at 0, 0.5, 1.0, 1.5 s
    assert worst < 0.25, worst


# ---------------------------------------------------------------- the retries #
def test_throttled_403_is_retried_then_succeeds():
    stub = _stub()
    with _setting():
        data = _run(filings._get_json("https://efts.sec.gov/throttle-twice/a", None))
        assert data["hits"]["path"] == "/throttle-twice/a"
        assert stub.count("/throttle-twice/a") == 3
        page = _run(visit_fetch.http_fetch("https://www.sec.gov/throttle-twice/b"))
        assert page.ok and stub.count("/throttle-twice/b") == 3
        data = _run(filings._get_json("https://data.sec.gov/too-many/c", None))  # 429 once
        assert stub.count("/too-many/c") == 2


def test_throttle_waits_are_5_15_45_seconds():
    assert sec_http.THROTTLE_WAITS_S == (5.0, 15.0, 45.0)


def test_permanent_404_is_not_retried():
    stub = _stub()
    url = "https://www.sec.gov/missing/a.htm"
    with _setting():
        out = _run(_outcome(filings._get_json(url, None)))
        assert out == ("error", "ToolError", "sec.gov answered HTTP 404")
        assert stub.count("/missing/a.htm") == 1
        page = _run(visit_fetch.http_fetch(url))
        assert not page.ok and page.error == visit_fetch._not_found(url, 404)
        assert stub.count("/missing/a.htm") == 2


def test_throttling_that_never_ends_gives_todays_error():
    """1 try + 3 retries (not 3 x 4), then the error each tool gave before."""
    stub = _stub()
    with _setting():
        out = _run(_outcome(filings._get_json("https://efts.sec.gov/throttle-always/a", None)))
        assert out == (
            "error",
            "ToolError",
            "SEC filing search is unavailable (RetryableError: sec.gov answered HTTP 403)",
        )
        assert stub.count("/throttle-always/a") == 4
        page = _run(visit_fetch.http_fetch("https://www.sec.gov/throttle-always/b"))
        assert not page.ok and page.error == "HTTP 403"
        assert stub.count("/throttle-always/b") == 4
        # The search pre-check stays a single attempt.
        page = _run(visit_fetch.quick_fetch("https://www.sec.gov/throttle-always/c"))
        assert not page.ok and page.error == "HTTP 403"
        assert stub.count("/throttle-always/c") == 1


def test_other_403_keeps_the_old_retries():
    """A 403 that is not rate throttling is not waited out; _get_json still tries 3 times."""
    stub = _stub()
    with _setting():
        out = _run(_outcome(filings._get_json("https://www.sec.gov/forbidden/a", None)))
        assert out == (
            "error",
            "ToolError",
            "SEC filing search is unavailable (RetryableError: sec.gov answered HTTP 403)",
        )
        assert stub.count("/forbidden/a") == 3


def test_timeouts_are_retried():
    stub = _stub()
    with _setting(filings___TIMEOUT_S=0.3):
        data = _run(filings._get_json("https://efts.sec.gov/slow-once/a", None))
        assert data["hits"]["path"] == "/slow-once/a" and stub.count("/slow-once/a") == 2
        page = _run(visit_fetch.http_fetch("https://www.sec.gov/slow-once/b", timeout=0.3))
        assert page.ok and stub.count("/slow-once/b") == 2
        out = _run(_outcome(filings._get_json("https://efts.sec.gov/slow-always/c", None)))
        assert out[:2] == ("error", "ToolError")
        assert out[2].startswith("SEC filing search is unavailable (ReadTimeout"), out
        assert stub.count("/slow-always/c") == 4


# ------------------------------------------------------------- what is stored #
def test_errors_and_other_sites_are_not_cached():
    stub = _stub()
    with tempfile.TemporaryDirectory() as cache, _setting(env={"FH_SEC_CACHE_DIR": cache}):
        for _ in range(2):
            _run(_outcome(filings._get_json("https://www.sec.gov/missing/x", None)))
            _run(_outcome(filings._get_json("https://www.sec.gov/error/x", None)))
            _run(_outcome(filings._get_json("https://efts.sec.gov/throttle-always/x", None)))
            _run(_outcome(filings._get_json("https://www.sec.gov/html-for-json/x", None)))
            _run(visit_fetch.http_fetch("https://www.sec.gov/missing/y"))
            # Not sec.gov: fetched as is, never stored.
            _run(sec_http.get(f"http://127.0.0.1:{stub.port}/json/z", headers={}, timeout=5.0))
        assert _entries(cache) == []
        assert stub.count("/missing/x") == 2 and stub.count("/error/x") == 6
        assert stub.count("/throttle-always/x") == 8 and stub.count("/html-for-json/x") == 2
        assert stub.count("/missing/y") == 2 and stub.count("/json/z") == 2


def test_no_cache_dir_reads_and_writes_nothing():
    def boom(*args):
        raise AssertionError("cache touched with FH_SEC_CACHE_DIR unset")

    with _setting(sec_http___load=boom, sec_http___store=boom):
        _run(filings._get_json("https://data.sec.gov/json/nocache.json", None))
        assert _run(visit_fetch.http_fetch("https://www.sec.gov/page/nocache.htm")).ok


def test_user_agent_is_sent_but_never_stored():
    stub = _stub()
    # filings._get_json sends the runtime config's agent; http_fetch called
    # without one sends the default.
    agents = {visit_fetch.runtime_sec_user_agent(), visit_fetch._SEC_USER_AGENT}
    with tempfile.TemporaryDirectory() as cache, _setting(env={"FH_SEC_CACHE_DIR": cache}):
        _run(filings._get_json("https://data.sec.gov/json/agent.json", None))
        _run(visit_fetch.http_fetch("https://www.sec.gov/page/agent.htm"))
        assert agents <= set(stub.agents())
        files = _entries(cache)
        assert files and all(
            agent.encode() not in p.read_bytes() for p in files for agent in agents
        )


# ----------------------------------------------------------------- live sec.gov #
LIVE_INDEX = (
    "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/"
    "0000320193-23-000106-index.htm"
)


def _reset_process_caches():
    filings._TICKER_CIKS.clear()
    xbrl._FACTS.clear()
    for d in (
        identity._RECORDS,
        identity._STATED,
        identity._SAME_NAME,
        identity._CIK_TITLES,
        identity._CIK_TICKERS,
    ):
        d.clear()


def _live_calls():
    """(name, call) for tool calls that read company_tickers.json and an EFTS search,
    a companyfacts JSON, and an Archives filing index page."""
    return [
        (
            "sec_filing_search(tickers=[CIK320193], 10-K)",
            lambda: filings.SPEC.handler(
                filings.SecFilingSearchRequest(tickers=["CIK320193"], form_types=["10-K"])
            ),
        ),
        (
            "sec_reported_financials(CIK320193, revenue)",
            lambda: xbrl.SPEC.handler(
                xbrl.ReportedFinancialsRequest(ticker="CIK320193", items=["revenue"])
            ),
        ),
        (
            "find_in_page(filing index page)",
            lambda: find.build_find_spec(fetch_cache.FetchCache()).handler(
                find.FindInPageRequest(url=LIVE_INDEX, terms=["10-K"])
            ),
        ),
    ]


class _CountRequests:
    """Counts every HTTP request any httpx client sends (default transports)."""

    def __enter__(self):
        self.n = 0
        self.saved = (
            httpx.AsyncHTTPTransport.handle_async_request,
            httpx.HTTPTransport.handle_request,
        )
        counter = self

        async def counted_async(transport, request):
            counter.n += 1
            return await counter.saved[0](transport, request)

        def counted(transport, request):
            counter.n += 1
            return counter.saved[1](transport, request)

        httpx.AsyncHTTPTransport.handle_async_request = counted_async
        httpx.HTTPTransport.handle_request = counted
        return self

    def __exit__(self, *exc):
        httpx.AsyncHTTPTransport.handle_async_request, httpx.HTTPTransport.handle_request = (
            self.saved
        )


_LIVE = os.environ.get("FH_SEC_LIVE") == "1" and bool(os.environ.get("FH_SEC_USER_AGENT"))


@pytest.mark.skipif(not _LIVE, reason="calls sec.gov: set FH_SEC_LIVE=1 and FH_SEC_USER_AGENT")
def test_live_tool_output_same_with_and_without_cache():
    """Each tool's whole response (text, structured, meta) is identical with no
    cache, a cold cache and a warm one; the warm run makes no request at all."""
    with (
        tempfile.TemporaryDirectory() as cache,
        _setting(env={"FH_SEC_MAX_RPS": "2"}, waits=(5.0, 15.0, 45.0), stub=False),
    ):
        results, timing, requests = {}, {}, {}
        for mode in ("no cache", "cold", "warm"):
            if mode == "no cache":
                os.environ.pop("FH_SEC_CACHE_DIR", None)
            else:
                os.environ["FH_SEC_CACHE_DIR"] = cache
            for name, call in _live_calls():
                _reset_process_caches()
                with _CountRequests() as counted:
                    t0 = time.perf_counter()
                    results[mode, name] = _run(call()).model_dump()
                    timing[mode, name] = time.perf_counter() - t0
                requests[mode, name] = counted.n
        for name, _ in _live_calls():
            modes = ("no cache", "cold", "warm")
            print(
                f"    {name}: "
                + ", ".join(f"{m} {timing[m, name]:.2f}s/{requests[m, name]} req" for m in modes)
            )
            assert results["no cache", name] == results["cold", name] == results["warm", name], name
            assert requests["cold", name] >= 1 and requests["warm", name] == 0, name
        # company_tickers.json, the EFTS search, companyfacts and the index page.
        stored = {json.loads(p.read_bytes().split(b"\n", 1)[0])["key"] for p in _entries(cache)}
        assert any(k.endswith("/files/company_tickers.json") for k in stored), stored
        assert any(k.startswith("https://efts.sec.gov/LATEST/search-index?") for k in stored)
        assert any("/api/xbrl/companyfacts/CIK0000320193.json" in k for k in stored)
        assert LIVE_INDEX in stored


# -------------------------------------------- a process of the rate-limit test #
if __name__ == "__main__" and sys.argv[1:2] == ["--rate-child"]:
    _rate_child(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
