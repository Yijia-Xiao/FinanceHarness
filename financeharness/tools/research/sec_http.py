"""Every GET to sec.gov (www, data and efts): a shared response cache, a node-wide
rate limit, and waiting out throttling.

sec.gov allows about 10 requests a second per client and answers a client over
that with 403 "Request Rate Threshold Exceeded" (or 429/503). An evaluation
starts many harness processes on the same few nodes, so this module paces them
together and lets them share what they already downloaded:

- Cache, only when FH_SEC_CACHE_DIR is set (unset: nothing is read or
  written). Keyed by the full URL with its query parameters sorted; holds the
  status, content type and body of 200 responses from sec.gov only, written
  atomically (temporary file, then rename) since many processes share the
  folder. A hit is rebuilt as the response the network gave, so callers read
  the same text, JSON and URL. Entries never expire.
- Rate limit: at most FH_SEC_MAX_RPS requests a second (default 8; 0 or less
  turns it off) across every process of this user on the node, through one
  lock-and-timestamp file in /tmp (node-local: flock on network disks is
  unreliable; FH_SEC_RATE_FILE moves it). Each request, retries and redirect
  hops included, claims the next free slot under the lock and then sleeps until
  it without blocking the event loop. Cache hits skip it.
- Throttling: 403 with "Request Rate Threshold Exceeded" in the body, 429, 503,
  and connect/read timeouts are retried after 5, 15 and 45 seconds; then the
  last response is returned (or the last timeout raised) for the caller to
  handle as before. Other statuses are returned at once.

Nothing here prints or logs request headers: the declared User-Agent stays out
of every log line and error message.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import tempfile
import threading
import time
from urllib.parse import parse_qsl, urlencode, urlsplit

CACHE_DIR_ENV = "FH_SEC_CACHE_DIR"
MAX_RPS_ENV = "FH_SEC_MAX_RPS"
RATE_FILE_ENV = "FH_SEC_RATE_FILE"
DEFAULT_MAX_RPS = 8.0
THROTTLE_WAITS_S = (5.0, 15.0, 45.0)  # one wait before each retry
_THROTTLE_STATUS = frozenset({429, 503})
_THROTTLE_TEXT = b"request rate threshold exceeded"
_MAX_AHEAD_S = 3600.0  # a reserved slot further ahead than this is a stale file
_SLOT_WIDTH = 32  # bytes of the rate file's one field (fixed, so no truncation)

# Tests route requests to a local stub through this transport; None in use.
_transport = None

_local_lock = threading.Lock()
_local_next = 0.0  # the next free slot when the node-wide file cannot be used


def is_sec(url):
    """True for sec.gov and its subdomains (www, data, efts)."""
    host = (urlsplit(str(url)).hostname or "").lower()
    return host == "sec.gov" or host.endswith(".sec.gov")


def throttled(resp):
    """True when ``resp`` is sec.gov refusing for the request rate."""
    if resp.status_code in _THROTTLE_STATUS:
        return True
    return resp.status_code == 403 and _THROTTLE_TEXT in resp.content.lower()


def is_timeout(exc):
    """True for the connect/read (and write/pool) timeouts that are retried here."""
    import httpx

    return isinstance(exc, httpx.TimeoutException)


def looks_like_json(resp):
    """True when the body starts as JSON does (an object or array), so an HTML
    error page served with 200 is never stored for a JSON endpoint."""
    return resp.content.lstrip()[:1] in (b"{", b"[")


# ----------------------------------------------------------------- rate limit #
def _max_rps():
    try:
        return float(os.environ.get(MAX_RPS_ENV) or DEFAULT_MAX_RPS)
    except ValueError:
        return DEFAULT_MAX_RPS


def _rate_file():
    # Per user: /tmp is sticky and protected, so one user cannot open another's file.
    return os.environ.get(RATE_FILE_ENV) or f"/tmp/fh-sec-rate-{os.getuid()}"


def _claim(next_free, now, interval):
    """(slot, next free slot): the earliest slot at or after ``now``."""
    if not now - _MAX_AHEAD_S < next_free < now + _MAX_AHEAD_S:
        next_free = now
    slot = max(now, next_free)
    return slot, slot + interval


def _reserve(interval):
    """Claim this node's next free request slot; its time (``time.time()``).
    Blocking (flock): run it in a thread."""
    try:
        fd = os.open(_rate_file(), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        return _reserve_local(interval)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            next_free = float(os.pread(fd, _SLOT_WIDTH, 0).decode().strip() or 0)
        except ValueError:
            next_free = 0.0
        now = time.time()
        slot, next_free = _claim(next_free, now, interval)
        os.pwrite(fd, f"{next_free:.6f}".ljust(_SLOT_WIDTH).encode(), 0)
        return slot
    except OSError:
        return _reserve_local(interval)
    finally:
        os.close(fd)  # releases the lock


def _reserve_local(interval):
    """``_reserve`` for this process alone, when the node-wide file is unusable."""
    global _local_next
    with _local_lock:
        now = time.time()
        slot, _local_next = _claim(_local_next, now, interval)
        return slot


async def _pace(request):
    """httpx request hook: wait for a free slot before each request to sec.gov."""
    rps = _max_rps()
    if rps <= 0 or not is_sec(request.url):
        return
    slot = await asyncio.to_thread(_reserve, 1.0 / rps)
    wait = slot - time.time()  # measured here, after the thread hand-off
    if wait > 0:
        await asyncio.sleep(wait)


# ---------------------------------------------------------------------- cache #
def cache_key(url, params=None):
    """The full request URL with its query parameters sorted."""
    import httpx

    u = httpx.Request("GET", url, params=params).url
    query = urlencode(sorted(parse_qsl(u.query.decode(), keep_blank_values=True)))
    key = str(u.copy_with(query=None, fragment=None))
    return key + (f"?{query}" if query else "") + (f"#{u.fragment}" if u.fragment else "")


def _path(cache_dir, key):
    digest = hashlib.sha256(key.encode()).hexdigest()
    return os.path.join(cache_dir, digest[:2], digest)


def _load(path, key):
    """(header, body) stored for ``key``, or None (missing, unreadable or partial)."""
    try:
        with open(path, "rb") as f:
            head = json.loads(f.readline())
            body = f.read()
    except (OSError, ValueError):
        return None
    if head.get("key") != key or head.get("status") != 200 or head.get("length") != len(body):
        return None
    return head, body


def _store(path, head, body):
    """Write one entry atomically; a failed write is a miss next time, not an error."""
    folder = os.path.dirname(path)
    try:
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".tmp-")
    except OSError:
        return
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(json.dumps(head).encode() + b"\n")
            f.write(body)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def _cached_response(head, body, request_url):
    """The stored response as httpx's own: same status, content type, body and URL."""
    import httpx

    # Without a redirect the response URL is the request's own (as the network
    # gives it); after one it is where the redirect led.
    url = head["final_url"] if head["redirected"] else request_url
    ctype = head["content_type"]
    headers = [("content-type", ctype)] if ctype is not None else []
    return httpx.Response(200, headers=headers, content=body, request=httpx.Request("GET", url))


# ------------------------------------------------------------------------ GET #
async def _send(url, params, headers, timeout, follow_redirects):
    import httpx

    async with httpx.AsyncClient(
        follow_redirects=follow_redirects,
        timeout=timeout,
        headers=headers,
        event_hooks={"request": [_pace]},
        transport=_transport,
    ) as client:
        return await client.get(url, params=params)


async def get(
    url,
    params=None,
    *,
    headers,
    timeout,
    follow_redirects=False,
    retry=True,
    cacheable=None,
):
    """GET ``url`` (with query ``params``) as ``httpx.AsyncClient(headers=...,
    timeout=..., follow_redirects=...).get(url, params=params)`` would, through
    the cache, the rate limit and the throttling retries (``retry=False``: one
    attempt). ``cacheable(resp)`` may veto storing a 200 response. A URL outside
    sec.gov is fetched once, neither paced nor cached."""
    import httpx

    sec = is_sec(url)
    cache_dir = os.environ.get(CACHE_DIR_ENV) if sec else None
    if cache_dir:
        key = cache_key(url, params)
        path = _path(cache_dir, key)
        hit = await asyncio.to_thread(_load, path, key)
        # A stored redirect is only an answer for a caller that follows redirects.
        if hit and (follow_redirects or not hit[0]["redirected"]):
            request_url = str(httpx.Request("GET", url, params=params).url)
            return _cached_response(*hit, request_url)

    waits = THROTTLE_WAITS_S if retry and sec else ()
    for attempt in range(len(waits) + 1):
        try:
            resp = await _send(url, params, headers, timeout, follow_redirects)
        except httpx.TimeoutException:
            if attempt == len(waits):
                raise
        else:
            if attempt == len(waits) or not throttled(resp):
                break
        await asyncio.sleep(waits[attempt])

    if (
        cache_dir
        and resp.status_code == 200
        and is_sec(resp.url)
        and (cacheable is None or cacheable(resp))
    ):
        head = {
            "key": key,
            "status": 200,
            "content_type": resp.headers.get("content-type"),
            "final_url": str(resp.url),
            "redirected": bool(resp.history),
            "length": len(resp.content),
            "stored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        await asyncio.to_thread(_store, path, head, resp.content)
    return resp
