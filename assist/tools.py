"""Tools the agent exposes: a self-hosted SearXNG metasearch, a per-host
throttled URL fetch, and a self-hosted MOTIS-backed ``travel`` tool (real-world
time/distance by car/bike/walk/transit — see the travel() section below;
geocoding goes through an optional self-hosted Nominatim via ``ASSIST_GEOCODER_URL``).

Search goes through a self-hosted SearXNG instance (``ASSIST_SEARCH_URL``) —
private, on hardware we control, multi-engine, no API key.  There is NO
fallback: if SearXNG is unset, unreachable, errors, or returns zero results
while reporting any engine failures, ``search_internet`` RETURNS an explicit
``_SEARCH_UNAVAILABLE_MESSAGE`` (logged at ERROR) that the agent relays — it
does NOT raise into the agent loop (a raised exception would crash the research
turn).  A broken search backend still fails LOUDLY (logged + surfaced to the
user), it just doesn't silently degrade to a flaky scraper that hides the
outage behind worse results.

``read_url`` is throttled per-host (1s between calls to the same host) rather
than globally, so a burst of fetches to different sites isn't artificially
serialised, but a tight loop against one bot-protected site is rate-limited
locally before that site's edge does the same to us (the 2026-05-31
casio-runaway shape: ~9,000 fetches across many distinct URLs in two hours).
"""

import logging
import math
import os
import re
import subprocess
import sys
import time
import threading
from contextvars import ContextVar
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import requests
from langgraph.config import get_config
from assist import url_fetch

from assist.location import CURRENT_LOCATION, LocationUnavailable, resolve_location_handle

logger = logging.getLogger(__name__)
_private_routing_request = ContextVar("private_routing_request", default=False)


class _RoutingLogFilter(logging.Filter):
    """Hide private routing URLs without changing unrelated request logging."""

    def filter(self, record):
        return not _private_routing_request.get()


# urllib3 diagnostics include complete URLs, even for malformed response headers.
# Only the synchronous routing request's context is private; levels stay intact.
for _transport_logger in ("urllib3.connectionpool", "urllib3.connection"):
    logging.getLogger(_transport_logger).addFilter(_RoutingLogFilter())

# Self-hosted SearXNG metasearch endpoint (see scripts/searxng.sh /
# `make searxng-up`).  search_internet REQUIRES this — there is no fallback.
_SEARXNG_TIMEOUT_S = 10.0

# Returned (not raised) when the search backend is broken/unreachable.  This is
# "fail loud" done right: the agent RECEIVES this as the tool result, the
# research prompts relay it ("couldn't look this up — search is unavailable"),
# and the user is told plainly — instead of an exception crashing the research
# turn.  The operator still gets a logger.error with the specific cause.  No
# wait-time framing: a broken backend is an outage to fix, not a rate-limit to
# wait out.
_SEARCH_UNAVAILABLE_MESSAGE = (
    "Web search is unavailable — the search backend could not be reached or "
    "returned an unusable response. Do not search again (it will keep failing "
    "the same way), and never answer from your own knowledge. What to do next "
    "depends on what you already have: if an EARLIER search this turn already "
    "returned real results, do NOT discard them — write your answer from those "
    "results and add that some searches couldn't complete, so coverage may be "
    "incomplete. Only if you have gathered NOTHING usable at all should your "
    "final message say you couldn't look this up right now."
)


def _search_unavailable(reason: str) -> str:
    """Log the specific cause for the operator and return the uniform
    model-facing unavailable message (loud, not raised)."""
    logger.error("Web search unavailable: %s", reason)
    return _SEARCH_UNAVAILABLE_MESSAGE


# What a HEALTHY-but-empty search returns (was a bare ``"[]"``, which the small
# model read as "keep trying" and re-ran the same dead query dozens of times —
# the 2026-07-18 coding-toy runaway: 3 obscure product queries each searched
# ~80x, all empty).  A prose steer instead of ``"[]"`` tells the model an empty
# is terminal for THIS query.  ``SearchRunawayBreakerMiddleware`` imports this
# exact string as the single source of truth to detect an empty in the turn
# history (same discipline as ``_SEARCH_UNAVAILABLE_MESSAGE``), so it must stay
# byte-identical wherever an empty is produced (the tool here, and the
# middleware's short-circuit of a repeated empty query).
_SEARCH_EMPTY_GUIDANCE = (
    "This search returned no results. Do NOT repeat this query or a lightly "
    "reworded version — it will return nothing again. Try a distinctly "
    "different angle: broaden it, drop a constraint, or use adjacent terms. If "
    "a specific item isn't findable after a couple of different angles, treat "
    "it as not findable and move on — say so and answer from what you have."
)

# --- Per-host fetch throttle ---
_host_lock = threading.Lock()
_host_last_call: dict[str, float] = {}
_HOST_MIN_DELAY = 1.0
# When the per-host dict crosses this size, drop entries we haven't touched in
# `_HOST_DICT_PRUNE_KEEP_S` seconds.  Bounds memory in a long-running process
# that fetches many distinct hosts (PR #118 Copilot review #1).  Cheap when
# small; the prune scan runs only on threshold-cross.
_HOST_DICT_PRUNE_THRESHOLD = 256
_HOST_DICT_PRUNE_KEEP_S = 60.0


def _host_throttle(host: str) -> None:
    """Block until at least ``_HOST_MIN_DELAY`` has passed since the last
    fetch to this specific ``host``.  No-op for empty/None host.

    Opportunistically prunes ``_host_last_call`` when it crosses
    ``_HOST_DICT_PRUNE_THRESHOLD`` entries — see the constant for the
    rationale (long-running process + many distinct hosts)."""
    if not host:
        return
    with _host_lock:
        now = time.time()
        last = _host_last_call.get(host, 0.0)
        elapsed = now - last
        if elapsed < _HOST_MIN_DELAY:
            time.sleep(_HOST_MIN_DELAY - elapsed)
            now = time.time()  # refresh after sleep so the recorded call-time is accurate
        _host_last_call[host] = now
        if len(_host_last_call) > _HOST_DICT_PRUNE_THRESHOLD:
            cutoff = now - _HOST_DICT_PRUNE_KEEP_S
            for h in list(_host_last_call):
                if _host_last_call[h] < cutoff:
                    del _host_last_call[h]


# Tags whose TEXT is never readable content. Kept minimal and matched to the
# prior whole-page strip (script/style only) so the no-article path cannot
# regress. We deliberately KEEP <noscript>: read_url runs no JS, so a page's
# no-JS fallback content is exactly what we want (a real fetch of a JS-gated
# forum returned only its <noscript> text — dropping it returned nothing).
_NOISE_TAGS = {"script", "style"}
# Page regions that mark the main article body when present.
_MAIN_TAGS = {"article", "main"}


class _MainContentExtractor(HTMLParser):
    """One-pass HTML → text that prefers the marked main article.

    Collects two text streams while parsing: ``main`` (text inside
    ``<article>``/``<main>``, kept WITH that region's own heading/byline/footer)
    and ``body`` (all page text minus ``_NOISE_TAGS``). ``text()`` returns the
    main stream when the page marked one, else the body stream — so a page with
    no ``<article>`` degrades to the same whole-page strip as before, never less.

    Using the stdlib parser (not regex) handles nesting, quoted attributes
    containing ``>``, comments, and entities by construction — the failure
    classes a regex tag-stripper gets wrong."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._noise = 0
        self._main = 0
        self._main_text: list[str] = []
        self._body_text: list[str] = []
        # <a href> capture: read_url strips text-only, which is useless for
        # NAVIGATING a site (you learn a "Manual" link exists but not its
        # URL). Collect (href, anchor-text) in document order so read_url can
        # surface them — the difference between "find with read_url" working
        # and the agent falling back to curl-crawling raw HTML for hrefs.
        self._links: list[tuple[str, list[str]]] = []
        self._in_a = 0

    def handle_starttag(self, tag, attrs):
        if tag in _NOISE_TAGS:
            self._noise += 1
        elif tag in _MAIN_TAGS:
            self._main += 1
        elif tag == "a" and not self._noise:
            href = next((v for k, v in attrs if k == "href"), None)
            # keep only real navigable links: http(s) or relative. Drop
            # in-page anchors and non-fetchable schemes (mailto/javascript/
            # data/tel/…), scheme-parsed + case-insensitive so ` JavaScript:`
            # and `data:text/html` don't slip in as noise.
            if href and not href.lstrip().startswith("#"):
                scheme = urlparse(href.strip()).scheme.lower()
                if scheme in ("", "http", "https"):
                    self._links.append((href, []))
                    self._in_a += 1
        self._boundary()

    def handle_endtag(self, tag):
        if tag in _NOISE_TAGS and self._noise:
            self._noise -= 1
        elif tag in _MAIN_TAGS and self._main:
            self._main -= 1
        elif tag == "a" and self._in_a:
            self._in_a -= 1
        self._boundary()

    def _boundary(self):
        # A tag transition is a word boundary: adjacent elements' text must not
        # fuse ("<p>one</p><p>two</p>" -> "one two", not "onetwo"). Mirrors the
        # old strip's "every tag -> space"; the final whitespace-collapse in
        # text() absorbs the extra spaces.
        if self._noise:
            return
        self._body_text.append(" ")
        if self._main:
            self._main_text.append(" ")

    def handle_data(self, data):
        if self._noise:
            return
        self._body_text.append(data)
        if self._main:
            self._main_text.append(data)
        if self._in_a and self._links:
            self._links[-1][1].append(data)

    def text(self) -> str:
        chosen = (self._main_text if any(s.strip() for s in self._main_text)
                  else self._body_text)
        return re.sub(r"\s+", " ", "".join(chosen)).strip()

    def links(self) -> list[tuple[str, str]]:
        """(href, anchor-text) for every real link, in document order, deduped
        by href (first anchor text wins)."""
        seen, out = set(), []
        for href, words in self._links:
            if href in seen:
                continue
            seen.add(href)
            out.append((href, re.sub(r"\s+", " ", "".join(words)).strip()))
        return out


# Cap the surfaced link list: enough to navigate a page, not enough to flood
# context on a link-farm. A page needing more than this is one to read a
# narrower section of, not to dump wholesale.
_MAX_SURFACED_LINKS = 40


def _extract_main_content(html: str, base_url: str = "") -> str:
    """Readable text (article region where marked, else whole-page minus
    scripts/styles) followed by a compact ``Links on this page:`` list with
    absolute URLs — so read_url can be used to NAVIGATE a site (find the page
    or file to fetch) instead of curl-crawling raw HTML. ``base_url`` resolves
    relative hrefs; omit it and links are listed as-written."""
    parser = _MainContentExtractor()
    parser.feed(html)
    parser.close()  # flush any token left dangling at end-of-document
    text = parser.text()
    links = parser.links()
    if not links:
        return text
    shown = links[:_MAX_SURFACED_LINKS]
    lines = [f"- {urljoin(base_url, href) if base_url else href}"
             + (f"  ({label})" if label else "") for href, label in shown]
    more = (f"\n… and {len(links) - len(shown)} more links"
            if len(links) > len(shown) else "")
    return f"{text}\n\nLinks on this page:\n" + "\n".join(lines) + more


def _read_pdf_url(url: str) -> str:
    """Fetch and parse an untrusted PDF within one process wall limit."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "assist.pdf_text"], input=url.encode("utf-8"),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise TimeoutError("PDF fetch and text extraction exceeded 30 seconds") from e
    if result.returncode != 0:
        if result.returncode == 3:
            raise ValueError("PDF URL returned an HTTP error")
        if result.returncode == 4:
            raise TimeoutError("PDF URL request timed out")
        if result.returncode == 5:
            raise ConnectionError("PDF URL request failed")
        raise ValueError("PDF text unavailable (encrypted, scanned, or malformed)")
    return result.stdout.decode("utf-8", errors="replace")


def read_url(url: str) -> str:
    """Extract the readable content from the given url.

    Returns the page's main article text where the page marks one
    (``<article>``/``<main>``) so the char budget holds signal, not nav/footer
    chrome; degrades to a whole-page text strip (scripts/styles removed) when
    the page marks no article. For HTML, a compact ``Links on this page:`` list (absolute
    URLs) follows the text, so this tool can NAVIGATE a site — find the page or
    downloadable file to fetch — without reading raw HTML. Returns the FULL
    extracted HTML text (not truncated); for PDFs, extracts up to 25 pages
    and 200,000 characters from URLs ending in ``.pdf`` in a bounded child process —
    the offload middleware saves a large returned extract to a file and hands the agent a
    preview + path to grep, so it stays reachable without flooding
    context. The error path returns a short ``Error fetching URL:`` string inline.

    Per-host throttled (~1s between calls to the same host) so a burst of
    fetches to different sites isn't artificially serialised, but a tight
    loop against one bot-protected site is rate-limited locally."""
    try:
        host = urlparse(url).hostname or ""
        _host_throttle(host)
        if urlparse(url).path.lower().endswith(".pdf"):
            return _read_pdf_url(url)
        resp = url_fetch.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"},
            timeout=15, stream=True,
        )
        try:
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "")
            if isinstance(content_type, str) and "application/pdf" in content_type.lower():
                raise ValueError("PDF response needs a direct .pdf URL for bounded text extraction")
            return _extract_main_content(resp.text, base_url=url)
        finally:
            resp.close()
    except Exception as e:
        return f"Error fetching URL: {e}"


# Engine-rotation order. We query ONE engine at a time (not SearXNG's default fan-out to
# all at once) for two reasons: (1) each engine gets SearXNG's FULL per-engine timeout
# budget, so a working-but-slower independent engine (mojeek) isn't starved by the shared
# fan-out timeout being spent waiting on CAPTCHA'd ones — verified 2026-07-09 that mojeek
# returned 10 results alone while the fan-out returned 0; (2) load spreads over time — the
# top engine drains until it 429s, then the next, so total searches-before-all-throttled is
# the SUM of each engine's quota used sequentially, not all tripping together. High-coverage
# engines first; the resilient independents (mojeek, wikipedia) are the reliable floor.
# Rate-limited engines 429 fast, so falling through dead ones stays quick, and re-probing
# them each call means we auto-recover the moment one comes back. Deterministic — fixed
# order, no state. Science/academic engines are a separate SEARCH TYPE (roadmap), not mixed
# in here (they pollute general queries — academic hits ranked top-3 for "coffee shops").
_ROTATION_ENGINES = ("google", "brave", "duckduckgo", "startpage", "mojeek", "wikipedia")


def search_internet(
        query: str,
        max_results: int = 5,
) -> str:
    """Search the web via the self-hosted SearXNG metasearch at
    ``ASSIST_SEARCH_URL`` (private, multi-engine, no key).

    Queries ONE engine at a time in ``_ROTATION_ENGINES`` order and returns the FIRST
    engine that yields results (deterministic). Returns ``_SEARCH_UNAVAILABLE_MESSAGE``
    (logged) only if every engine is unreachable/throttled/malformed — a broken backend
    fails LOUDLY but as a relayable tool result, not an exception. Returns
    ``_SEARCH_EMPTY_GUIDANCE`` (a "no results — don't repeat this query" steer) when the
    engines are healthy but genuinely have no results for this query."""
    base_url = os.getenv("ASSIST_SEARCH_URL")
    if not base_url:
        return _search_unavailable(
            "ASSIST_SEARCH_URL is not set — a self-hosted SearXNG instance is "
            "required for web search (run `make searxng-up`)."
        )
    saw_down = False
    for engine in _ROTATION_ENGINES:
        results, down = _query_engine(base_url, query, engine)
        if results:
            logger.info("searxng: %s returned %d results", engine, len(results))
            return _normalize_results(results, max_results)
        logger.info("searxng: %s %s", engine,
                    "rate-limited/unavailable" if down else "no results")
        saw_down = saw_down or down
    # No engine returned results. If any engine was down/throttled/malformed, this is a
    # backend-availability failure — try the Tavily backup before relaying unavailable. If
    # every engine was healthy but empty, it's a genuine no-results answer.
    if saw_down:
        tavily = _tavily_search(query, max_results)
        if tavily is not None:
            logger.info("searxng: all engines exhausted -> tavily backup returned results")
            return tavily
        return _search_unavailable(
            f"SearXNG at {base_url}: every engine unreachable or throttled "
            f"(tried {', '.join(_ROTATION_ENGINES)}); Tavily backup unavailable/unset too"
        )
    return _SEARCH_EMPTY_GUIDANCE


def _query_engine(base_url: str, query: str, engine: str) -> tuple[list | None, bool]:
    """Query a SINGLE SearXNG engine. Returns ``(results_list_or_None, is_down)``.

    ``is_down`` is True when the engine failed — unreachable, HTTP error, malformed body,
    or reported in ``unresponsive_engines`` — vs up-but-genuinely-empty (False). A malformed
    response (non-dict, non-list results, non-list unresponsive) is treated as down so a
    single flaky engine just rotates to the next rather than failing the whole search."""
    try:
        resp = requests.get(
            base_url.rstrip("/") + "/search",
            params={"q": query, "format": "json", "engines": engine},
            timeout=_SEARXNG_TIMEOUT_S,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None, True
    if not isinstance(payload, dict):
        return None, True
    results = payload.get("results")
    if not isinstance(results, list):
        return None, True
    if results:
        return results, False
    unresponsive = payload.get("unresponsive_engines", [])
    if not isinstance(unresponsive, list):
        return None, True
    return None, len(unresponsive) > 0


def _normalize_results(results: list, max_results: int) -> str:
    """SearXNG results -> the model-facing `[{title,url,content}, ...]` string."""
    return str([
        {"title": r.get("title", ""), "url": r.get("url", ""),
         "content": r.get("content", "")}
        for r in results[:max_results]
    ])


_TAVILY_URL = "https://api.tavily.com/search"
_TAVILY_TIMEOUT_S = 15.0  # a remote API, so more generous than the local SearXNG timeout


def _tavily_search(query: str, max_results: int) -> str | None:
    """FINAL backup after the SearXNG engine rotation is exhausted: the Tavily search API,
    a managed backend that doesn't rate-limit like the scraped SearXNG engines, so it keeps
    search alive when the whole rotation is throttled. Returns normalized results, or None if
    unconfigured / unreachable / empty (caller then relays unavailable). The API key comes
    from ``TAVILY_API_KEY`` (env only — never committed); if unset, this is a no-op."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return None
    try:
        resp = requests.post(
            _TAVILY_URL,
            json={"api_key": key, "query": query, "max_results": max_results},
            timeout=_TAVILY_TIMEOUT_S,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or not results:
        return None
    # Tavily results are already {title, url, content, ...} — normalize to our shape.
    return _normalize_results(results, max_results)


def _science_fallback(base_url: str, query: str, max_results: int) -> str | None:
    """Retry `query` against the `science` category (keyless-API engines: pubmed,
    arxiv, crossref, ...). Returns normalized results, or None if the fallback
    itself is empty/unreachable (so the caller reports the original unavailability).
    These engines don't rate-limit like the scraped general engines, so this keeps
    factual/scientific research alive when the general engines are throttled."""
    try:
        resp = requests.get(
            base_url.rstrip("/") + "/search",
            params={"q": query, "format": "json", "categories": "science"},
            timeout=_SEARXNG_TIMEOUT_S,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return None
    return _normalize_results(results, max_results)


# --- Local travel: real-world time/distance via the self-hosted MOTIS engine ---
#
# ONE service (ASSIST_ROUTING_URL) does geocoding + multimodal routing.  Same
# shape as search_internet: read the URL from env, call it, normalize to a
# model-facing string, FAIL LOUD-BUT-RETURNED (never raise into the agent loop).
# Fully private (self-hosted); coverage = the regions loaded into MOTIS, so an
# out-of-region place comes back as no route, never a guess.  See
# docs/2026-06-28-local-travel-skill.org.
# Per-call timeout to the (local) MOTIS service.  Kept tight: travel() makes up
# to 6 sequential calls, but if MOTIS is down the FIRST geocode call raises here
# and travel() aborts to "unavailable" (~one timeout), so the realistic worst
# case is bounded; a full slow-but-up MOTIS is the only path to several timeouts.
_TRAVEL_TIMEOUT_S = 8.0
# MOTIS direct (street) modes -> user label.  Transit is queried separately.
_TRAVEL_DIRECT_MODES = (("Car", "CAR"), ("Bike", "BIKE"), ("Walk", "WALK"))
# Generous cap on a single direct leg so a long intra-metro walk/bike still
# returns (MOTIS's default maxDirectTime drops them).
_TRAVEL_MAX_DIRECT_S = 4 * 3600

_TRAVEL_UNAVAILABLE_MESSAGE = (
    "Travel routing is unavailable -- the routing service could not be reached. "
    "Tell the user you couldn't look up travel times right now. Do NOT estimate "
    "the distance or time from your own knowledge -- give no numbers."
)


def _travel_unavailable(reason: str) -> str:
    logger.error("Travel unavailable: %s", reason)
    return _TRAVEL_UNAVAILABLE_MESSAGE


def _fmt_duration(seconds: float) -> str:
    m = int(round(seconds / 60.0))
    if m < 60:
        return f"{m} min"
    return f"{m // 60} h {m % 60:02d} min"


def _fmt_clock(iso: str | None) -> str | None:
    """A MOTIS leg/itinerary time (ISO-8601, UTC 'Z') → a local wall-clock like
    "6:24 AM", or None if missing/unparseable. astimezone() (no arg) converts to the
    system-local zone — the metro's tz on this single-region deploy — so the time
    reads as it does on the platform. Returns None (not raises) on bad input, per the
    never-raise-into-the-agent-loop contract."""
    if not isinstance(iso, str):
        return None
    try:  # normalize a trailing 'Z' explicitly (works on any Python, not just 3.11+)
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
    except (ValueError, TypeError):
        return None
    hour12 = dt.hour % 12 or 12  # avoid the glibc-only %-I
    return f"{hour12}:{dt.minute:02d} {dt:%p}"


def _fmt_distance_m(meters: float) -> str:
    miles = meters / 1609.344  # US units throughout (travel + directions)
    return f"{miles:.1f} mi" if miles >= 0.1 else f"{int(round(meters * 3.28084))} ft"


class _TravelBackendError(Exception):
    """The routing service is unset / unreachable / errored — distinct from a
    successful response that simply has no match or no route, so travel() can say
    "unavailable" rather than misleadingly "couldn't find that place"."""


def _routing_json_get(url: str, params: dict):
    """Use the native invocation's cancellable transport when one is bound."""
    try:
        configurable = get_config().get("configurable") or {}
    except RuntimeError:
        configurable = {}
    getter = configurable.get("routing_json_get")
    if getter is not None:
        return getter(url, params)
    token = _private_routing_request.set(True)
    try:
        response = requests.get(url, params=params, timeout=_TRAVEL_TIMEOUT_S,
                                allow_redirects=False)
        if 300 <= response.status_code < 400:
            response.close()
            raise requests.HTTPError("Routing service redirected; request was not followed")
        response.raise_for_status()
        return response.json()
    finally:
        _private_routing_request.reset(token)


def _motis_get(path: str, params: dict) -> dict | list:
    """GET a MOTIS API path -> parsed JSON (a list for /geocode, a dict for
    /plan).  Raises _TravelBackendError when the
    service is unset/unreachable/errors (callers turn that into the unavailable
    message); a successful-but-empty response is the caller's "no result"."""
    base = os.getenv("ASSIST_ROUTING_URL")
    if not base:
        raise _TravelBackendError("ASSIST_ROUTING_URL is not set")
    try:
        return _routing_json_get(base.rstrip("/") + path, params)
    except Exception as e:
        raise _TravelBackendError(f"MOTIS {path} failed ({type(e).__name__})") from e


def _first_usable_hit(hits, place: str) -> dict | None:
    """First geocoder hit with parseable coords -> {lat, lon, name}; skip a
    malformed one (no false not-found); None if none usable.  A non-list `hits`
    is a wrong-shape 200 = backend problem, so raise _TravelBackendError (the
    caller turns that into "unavailable", not "couldn't find").  Works for both
    backends: MOTIS hits carry `name`; Nominatim carries `name`/`display_name`."""
    if not isinstance(hits, list):
        raise _TravelBackendError(f"unexpected geocoder response: {type(hits).__name__}")
    for h in hits:
        try:
            lat, lon = float(h["lat"]), float(h["lon"])
            name = h.get("name") or h.get("display_name") or place
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:  # also rejects NaN/inf
            return {"lat": lat, "lon": lon, "name": name}
        # out-of-range/NaN/inf coords would poison /plan as "nan,nan" -> skip the hit
    return None


def _geocode_variants(place: str) -> list[str]:
    """The query plus a fallback for an over-specified "Name, Street Number, City" string:
    its first comma-separated segment (the most identifying part — the POI name or street).
    Nominatim often returns NOTHING for the verbose combined string while the region-scoped
    geocoder resolves that fragment fine — e.g. "Moxy Berlin Ostbahnhof, Andreasstrasse
    76-78, Berlin" found nothing though "Moxy Berlin Ostbahnhof" does. Order-preserving,
    deduped; only adds the fragment when it actually differs."""
    variants = [place]
    head = place.split(",")[0].strip()
    if head and head != place.strip():
        variants.append(head)
    return variants


def _nominatim_geocode(place: str) -> dict | None:
    """Geocode a place NAME via the self-hosted Nominatim search API.  The loaded
    OSM extract IS the region, so no country/viewbox filter is needed.  Tries the full
    string, then a simpler fragment if the over-specified string finds nothing (see
    _geocode_variants).  Raises _TravelBackendError if Nominatim is unreachable/errors
    (callers -> unavailable)."""
    base = os.getenv("ASSIST_GEOCODER_URL")
    for q in _geocode_variants(place):
        try:
            hits = _routing_json_get(base.rstrip("/") + "/search",
                                     {"q": q, "format": "jsonv2", "limit": 5})
        except Exception as e:
            raise _TravelBackendError(f"Nominatim /search failed ({type(e).__name__})") from e
        hit = _first_usable_hit(hits, place)
        if hit:
            return hit
    return None


def _parse_coord_string(place: str) -> dict | None:
    """A bare ``"lat,lon"`` (exactly two in-range numbers) → a geocode hit
    {lat, lon, name}, preserving an explicit caller-provided coordinate without a
    forward geocode. Tolerates a legacy leading ``~`` + surrounding whitespace. A
    real place name (anything that isn't two numbers) → None, falling through to
    geocoding. The private current-location path uses ``CURRENT_LOCATION`` instead.
    """
    parts = str(place).split(",")
    if len(parts) != 2:
        return None
    try:
        lat = float(parts[0].strip().lstrip("~").strip())
        lon = float(parts[1].strip().lstrip("~").strip())
    except (ValueError, TypeError):
        return None
    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return {"lat": lat, "lon": lon, "name": "your location"}
    return None


def _geocode(place: str) -> dict | None:
    """Resolve a place NAME to {lat, lon, name} (top match, with the resolved name
    so the agent can say what it routed to), or None if nothing matched.  A bare
    user-supplied ``"lat,lon"`` is passed through directly (no geocode).  The
    private ``CURRENT_LOCATION`` handle is resolved before either path.  Uses the
    self-hosted Nominatim geocoder when
    ASSIST_GEOCODER_URL is set (far better at real addresses/POIs than MOTIS's
    built-in geocoder), else falls back to MOTIS /api/v1/geocode.  Raises
    _TravelBackendError if the chosen backend is down."""
    location = resolve_location_handle(place)
    if location:
        return location
    coords = _parse_coord_string(place)
    if coords:
        return coords
    if os.getenv("ASSIST_GEOCODER_URL"):
        return _nominatim_geocode(place)
    return _first_usable_hit(_motis_get("/api/v1/geocode", {"text": place}), place)


def _plan_direct(o: dict, d: dict, mode: str) -> dict | None:
    """A car/bike/walk (street) route via MOTIS /plan.  Returns
    {duration_s, distance_m} or None (service down / no route)."""
    try:
        data = _motis_get("/api/v1/plan", {
            "fromPlace": f"{o['lat']},{o['lon']}", "toPlace": f"{d['lat']},{d['lon']}",
            "directModes": mode, "maxDirectTime": _TRAVEL_MAX_DIRECT_S})
    except _TravelBackendError:
        return None  # a transient per-mode failure -> that mode shows "unavailable"
    # A non-dict 200 body (proxy/error page) would make .get raise -> contract says
    # never raise into the agent loop, so treat any non-dict as "no route".
    direct = data.get("direct") or [] if isinstance(data, dict) else []
    if not direct:
        return None
    try:  # never raise into the agent loop on a malformed itinerary (module contract)
        it = direct[0]
        dist = sum(leg.get("distance", 0) or 0 for leg in it.get("legs", []))
        return {"duration_s": float(it["duration"]), "distance_m": float(dist)}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def _plan_transit(o: dict, d: dict) -> dict | None:
    """The fastest public-transit journey via MOTIS /plan.  Returns {duration_s}
    or None (no transit coverage / no journey).  Distance is omitted -- multimodal
    legs don't give a clean single road-distance (see the design doc)."""
    try:
        data = _motis_get("/api/v1/plan", {
            "fromPlace": f"{o['lat']},{o['lon']}", "toPlace": f"{d['lat']},{d['lon']}",
            "transitModes": "TRANSIT"})
    except _TravelBackendError:
        return None
    its = data.get("itineraries") or [] if isinstance(data, dict) else []
    if not its:
        return None
    try:  # never raise into the agent loop on a malformed itinerary (module contract)
        return {"duration_s": float(min(it["duration"] for it in its))}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def _resolve_od(origin: str, destination: str):
    """Geocode origin + destination -> (o, d) dicts, or an error STRING the caller
    returns to the agent: service down -> the "unavailable" message; a name that
    doesn't resolve -> "couldn't find …".  Shared by travel() and directions()."""
    try:
        o = _geocode(origin)
        d = _geocode(destination)
    except LocationUnavailable:
        return ("No current or recent device location is available for this turn. "
                "Ask the user to send a new message from the device with location enabled.")
    except _TravelBackendError as e:
        return _travel_unavailable(str(e))  # service down -> "unavailable", not "not found"
    if o is None:
        return (f"I couldn't find a place matching '{origin}'. Ask the user to "
                "clarify or give a more specific location.")
    if d is None:
        return (f"I couldn't find a place matching '{destination}'. Ask the user "
                "to clarify or give a more specific location.")
    return o, d


def travel(origin: str, destination: str) -> str:
    """Real-world travel time and distance between two places, by car, bike,
    walking, and public transit.

    Use this for any "how long / how far from A to B" or "is it faster to bike or
    take the train" question.  It gives times + distances, NOT turn-by-turn
    directions.  Pass plain place
    NAMES/addresses as the user said them (e.g. "the Ferry Building", "123 Main
    St"); for a current location, first call ``get_location`` and pass its
    ``CURRENT_LOCATION`` handle. Returns a short per-mode summary computed by
    the routing service -- time and distance for car/bike/walk, time for transit
    (transit distance isn't reported); relay those numbers, never invent your own.
    Covers the loaded metro area(s); a place outside them comes back as no route,
    not a guess.
    """
    # Routing is required for the whole tool; without it, geocoding (now possibly
    # via Nominatim) would succeed and every mode would come back "unavailable" --
    # so fail fast with the standard message instead.
    if not os.getenv("ASSIST_ROUTING_URL"):
        return _travel_unavailable("ASSIST_ROUTING_URL is not set")
    od = _resolve_od(origin, destination)
    if isinstance(od, str):
        return od
    o, d = od

    lines = [f'Travel from "{o["name"]}" to "{d["name"]}":']
    for label, mode in _TRAVEL_DIRECT_MODES:
        r = _plan_direct(o, d, mode)
        lines.append(
            f"- {label}: {_fmt_duration(r['duration_s'])}, {_fmt_distance_m(r['distance_m'])}"
            if r else f"- {label}: unavailable")
    t = _plan_transit(o, d)
    lines.append(f"- Transit: {_fmt_duration(t['duration_s'])}" if t
                 else "- Transit: unavailable")
    return "\n".join(lines)


# --- directions (turn-by-turn) -------------------------------------------------
# `directions` is the step-by-step sibling of `travel`: same _geocode + MOTIS /plan
# + fail-loud-but-RETURNED contract, but it walks the per-leg/step detail travel
# discards.  MOTIS's own turn field (relativeDirection) is uniformly "CONTINUE", so
# street turns are derived from polyline geometry, CONFIDENCE-GATED: a left/right is
# emitted only when the heading change is unambiguous, else the neutral "Continue
# onto" -- so a confident WRONG turn is unreachable by construction.

_DIRECTIONS_STREET = {  # mode word -> (MOTIS directModes, label)
    "car": ("CAR", "Driving"), "drive": ("CAR", "Driving"), "driving": ("CAR", "Driving"),
    "bike": ("BIKE", "Biking"), "bicycle": ("BIKE", "Biking"), "cycling": ("BIKE", "Biking"),
    "cycle": ("BIKE", "Biking"),
    "walk": ("WALK", "Walking"), "walking": ("WALK", "Walking"), "foot": ("WALK", "Walking"),
    "on foot": ("WALK", "Walking"),
}
_DIRECTIONS_TRANSIT = {"transit", "bus", "train", "subway", "metro", "rail", "tram",
                       "light rail", "public transit"}
_TRANSIT_NOUN = {"BUS": "bus", "TRAM": "tram", "SUBWAY": "train", "RAIL": "train",
                 "FERRY": "ferry", "FUNICULAR": "funicular", "CABLE_CAR": "cable car",
                 "COACH": "coach"}
_TURN_STRAIGHT_DEG = 30.0   # |heading change| below this -> "Continue" (no turn)
_TURN_UTURN_DEG = 160.0     # above this -> U-turn
_MIN_RUN_M = 15             # drop negligible connector runs from the step list


def _normalize_mode(mode: str):
    """('street', MOTIS_directModes, label) | ('transit', None, 'Transit') | None."""
    m = str(mode or "").strip().lower()  # str() -> never raise on a non-string arg
    if m in _DIRECTIONS_STREET:
        directmode, label = _DIRECTIONS_STREET[m]
        return ("street", directmode, label)
    if m in _DIRECTIONS_TRANSIT:
        return ("transit", None, "Transit")
    return None


def _decode_polyline(points, precision) -> list:
    """Decode a Google-encoded polyline -> [(lat, lon), ...]; [] on any bad input
    (never raises -- module contract)."""
    if not isinstance(points, str):
        return []
    try:
        # Clamp the (untrusted backend) precision so factor is never 0 or absurd:
        # a very negative precision would underflow 10**p to 0.0 -> ZeroDivisionError.
        factor = 10 ** max(0, min(int(precision), 15))
        out = []
        lat = lon = 0
        i = 0
        n = len(points)
        while i < n:
            for axis in range(2):
                shift = result = 0
                while True:
                    b = ord(points[i]) - 63
                    i += 1
                    result |= (b & 0x1f) << shift
                    shift += 5
                    if b < 0x20:
                        break
                delta = ~(result >> 1) if (result & 1) else (result >> 1)
                if axis == 0:
                    lat += delta
                else:
                    lon += delta
            out.append((lat / factor, lon / factor))
        return out
    except (IndexError, TypeError, ValueError, OverflowError):
        return []  # OverflowError: int(Infinity) from a malformed precision field


def _bearing(a, b) -> float:
    """Initial compass bearing (0-360deg) from point a=(lat,lon) to b."""
    lat1, lat2 = math.radians(a[0]), math.radians(b[0])
    dlon = math.radians(b[1] - a[1])
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def _turn_phrase(prev_exit, this_entry) -> str:
    """Confidence-gated turn: commit to left/right ONLY when the heading change is
    unambiguous; otherwise 'Continue onto' (a confident wrong turn is unreachable)."""
    if prev_exit is None or this_entry is None:
        return "Continue onto"
    delta = ((this_entry - prev_exit + 180) % 360) - 180  # signed -180..180
    a = abs(delta)
    if a < _TURN_STRAIGHT_DEG:
        return "Continue onto"
    if a > _TURN_UTURN_DEG:
        return "Make a U-turn onto"
    return "Turn right onto" if delta > 0 else "Turn left onto"


def _consolidate_street_steps(steps) -> list:
    """Collapse consecutive same-streetName steps into runs with entry/exit bearings
    (from each run's decoded geometry).  -> [{name, distance_m, entry_bearing,
    exit_bearing}].  Never raises."""
    runs = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        name = (step.get("streetName") or "").strip()
        dist = step.get("distance")
        dist = dist if isinstance(dist, (int, float)) else 0  # never raise on a bad type
        pl = step.get("polyline") if isinstance(step.get("polyline"), dict) else {}
        pts = _decode_polyline(pl.get("points"), pl.get("precision", 7))
        if runs and runs[-1]["name"] == name:
            runs[-1]["distance_m"] += dist
            runs[-1]["_pts"].extend(pts)
        else:
            runs.append({"name": name, "distance_m": dist, "_pts": list(pts)})
    out = []
    for r in runs:
        if r["distance_m"] < _MIN_RUN_M:
            continue
        pts = r["_pts"]
        entry = _bearing(pts[0], pts[1]) if len(pts) >= 2 else None
        exit_ = _bearing(pts[-2], pts[-1]) if len(pts) >= 2 else None
        out.append({"name": r["name"], "distance_m": r["distance_m"],
                    "entry_bearing": entry, "exit_bearing": exit_})
    return out


def _street_narrative(o: dict, d: dict, directmode: str, label: str):
    """A car/bike/walk turn-by-turn list, or None (no route).  Raises
    _TravelBackendError only if MOTIS is down (caller -> 'unavailable')."""
    data = _motis_get("/api/v1/plan", {
        "fromPlace": f"{o['lat']},{o['lon']}", "toPlace": f"{d['lat']},{d['lon']}",
        "directModes": directmode, "maxDirectTime": _TRAVEL_MAX_DIRECT_S})
    try:
        direct = (data.get("direct") if isinstance(data, dict) else None) or []
        if not direct:
            return None
        legs = direct[0]["legs"]  # aggregate across legs, like travel._plan_direct sums them
        steps = [s for leg in legs for s in (leg.get("steps") or [])]
        total_dist = sum((leg.get("distance") or 0) for leg in legs)
        runs = _consolidate_street_steps(steps)
        if not runs:
            return None
        lines = [f'{label} directions from "{o["name"]}" to "{d["name"]}" '
                 f'(~{_fmt_duration(direct[0]["duration"])}, {_fmt_distance_m(total_dist)}):']
        prev_exit = None
        for n, r in enumerate(runs, start=1):
            phrase = "Head onto" if n == 1 else _turn_phrase(prev_exit, r["entry_bearing"])
            lines.append(f"{n}. {phrase} {r['name'] or 'an unnamed road'} "
                         f"({_fmt_distance_m(r['distance_m'])})")
            prev_exit = r["exit_bearing"]
        lines.append(f'{len(runs) + 1}. Arrive at "{d["name"]}"')
        return "\n".join(lines)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None  # malformed itinerary -> "no route", never raise into the agent loop


def _transit_narrative(o: dict, d: dict):
    """A walk/board/transfer/alight transit list, or None (no journey).  Raises
    _TravelBackendError only if MOTIS is down."""
    data = _motis_get("/api/v1/plan", {
        "fromPlace": f"{o['lat']},{o['lon']}", "toPlace": f"{d['lat']},{d['lon']}",
        "transitModes": "TRANSIT",
        # Anchor to now so the itinerary's departures are the upcoming ones.
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    try:
        its = (data.get("itineraries") if isinstance(data, dict) else None) or []
        if not its:
            return None
        it = min(its, key=lambda x: x["duration"])
        legs = [l for l in (it.get("legs") or [])  # drop degenerate zero-length legs
                if not (not l.get("duration") and
                        (l.get("from") or {}).get("name") == (l.get("to") or {}).get("name"))]
        if not legs:
            return None
        # Header: duration + the departs→arrives window (omit the window if times missing).
        window = ""
        depart, arrive = _fmt_clock(it.get("startTime")), _fmt_clock(it.get("endTime"))
        if depart and arrive:
            window = f", departs {depart} — arrives {arrive}"
        lines = [f'Transit directions from "{o["name"]}" to "{d["name"]}" '
                 f'(~{_fmt_duration(it["duration"])}{window}):']
        for n, l in enumerate(legs, start=1):
            to_name = (l.get("to") or {}).get("name") or "your destination"
            if l.get("mode") == "WALK":
                dest = f'"{d["name"]}"' if n == len(legs) else to_name
                lines.append(f"{n}. Walk to {dest} ({_fmt_duration(l.get('duration', 0))})")
            else:
                noun = _TRANSIT_NOUN.get(l.get("mode"), "line")
                route = l.get("routeShortName") or l.get("tripShortName") or noun
                toward = f" toward {l['headsign']}" if l.get("headsign") else ""
                stops = len(l.get("intermediateStops") or []) + 1  # stops ridden to the alighting stop
                # Board time (realtime startTime, else scheduled); omit if unparseable.
                board = _fmt_clock(l.get("startTime") or l.get("scheduledStartTime"))
                board_txt = f", board {board}" if board else ""
                lines.append(f"{n}. Take the {route} {noun}{toward} to {to_name} "
                             f"({stops} stop{'s' if stops != 1 else ''}{board_txt})")
        return "\n".join(lines)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None


def directions(origin: str, destination: str, mode: str) -> str:
    """Step-by-step route directions between two places for a SINGLE travel mode.

    Use this when the user wants DIRECTIONS / how to actually get somewhere -- "how
    do I get to X", "directions to Y", "which bus do I take", "walk me through it" --
    as opposed to "how long / how far" (use `travel` for that).  Pass plain place
    NAMES (the geocoder resolves them) -- for a current location, first call
    ``get_location`` and pass its ``CURRENT_LOCATION`` handle -- and a `mode`: "car", "bike", "walk", or
    "transit".  Returns a numbered list -- turns + streets for car/bike/walk
    (street turns are approximate), or walk/board/transfer/alight for transit -- in
    US units (miles).  Relay it; never invent streets or lines.  A place outside the
    covered area or with no route comes back as "couldn't find a route", not a guess.
    """
    if not os.getenv("ASSIST_ROUTING_URL"):
        return _travel_unavailable("ASSIST_ROUTING_URL is not set")
    m = _normalize_mode(mode)
    if m is None:
        return ("Tell me which travel mode you want directions for: car, bike, "
                "walk, or transit.")
    kind, directmode, label = m
    od = _resolve_od(origin, destination)
    if isinstance(od, str):
        return od
    o, d = od
    try:
        out = _transit_narrative(o, d) if kind == "transit" else _street_narrative(o, d, directmode, label)
    except _TravelBackendError as e:
        return _travel_unavailable(str(e))  # plan service down -> "unavailable"
    if out is None:
        route_kind = "transit" if kind == "transit" else label.lower()
        return (f'I couldn\'t find a {route_kind} route from "{o["name"]}" to '
                f'"{d["name"]}".')
    return out


def map_data(places: str = "", routes: str = "") -> str:
    """Look up map coordinates for real-world places and routes, so you can draw them on
    a map (a ``type: map`` render block — see the render skill).  Get the exact lat,lon of
    each place and the polyline of each route FIRST — never guess coordinates.

    ``places``: the place names/addresses to look up — several are fine in one call.
        They split on ';' when any ';' is present, else on ',', e.g.
        places="Four Barrel Coffee SF, Ritual Coffee SF, Haus Coffee SF".  Use ';' to
        separate places whose addresses contain commas, so the commas aren't read as
        separators: places="Four Barrel Coffee, 1915 Valencia St SF; Ritual, 1026 Valencia St SF".
    ``routes``: OPTIONAL semicolon-separated ``"ORIGIN -> DESTINATION"`` walking routes,
        e.g. routes="Fellow Barber SF -> Haus Coffee SF".

    Returns one ``"name: lat,lon"`` per place and one ``"route (...): <encoded polyline>"``
    per route — copy those into the ``pin:``/``path:`` lines of the map block.
    Fail-loud-but-returned (like ``travel``): an unplaceable spot is NAMED, never raised.
    """
    cache: dict = {}

    def geocode(spot: str) -> dict | None:
        # _geocode, but a backend-down (_TravelBackendError) yields None instead of raising
        # — map_data's contract is fail-loud-but-RETURNED (an unplaceable spot is NAMED).
        # Memoized per call (a place reused as a route endpoint geocodes once).
        # Current location remains opaque to the model; returning a map pin would
        # disclose its exact coordinates through this tool result.
        if spot.strip() == CURRENT_LOCATION:
            return None
        if spot not in cache:
            try:
                cache[spot] = _geocode(spot)
            except (LocationUnavailable, _TravelBackendError):
                cache[spot] = None
        return cache[spot]

    # The small model batches places into ONE string (it ignores a singular/list arg
    # shape) using EITHER separator, and the two co-vary: with semicolons it puts commas
    # INSIDE a place ("Four Barrel Coffee, Valencia St SF; Ritual..., Valencia St SF"),
    # and with commas as the separator the places are comma-free names ("Four Barrel
    # Coffee Valencia SF, Ritual Coffee SF"). So: split on ';' when present, else on ','.
    raw = places or ""
    sep = ";" if ";" in raw else ","
    place_list = [p.strip() for p in raw.split(sep) if p.strip()]
    route_list = [r.strip() for r in (routes or "").split(";") if r.strip()]
    if not place_list and not route_list:
        return "No places given — call map_data with places set to the place names."
    out = []
    for p in place_list:
        g = geocode(p)
        out.append(f"{p}: {g['lat']:.5f},{g['lon']:.5f}" if g else f"{p}: (could not locate)")
    for r in route_list:
        parts = re.split(r"\s*->\s*|\s+to\s+", r, maxsplit=1)
        o = geocode(parts[0]) if parts else None
        d = geocode(parts[1]) if len(parts) > 1 else None
        if not (o and d):
            out.append(f"route ({r}): (could not locate one endpoint)")
            continue
        try:
            data = _motis_get("/api/v1/plan", {
                "fromPlace": f"{o['lat']},{o['lon']}",
                "toPlace": f"{d['lat']},{d['lon']}", "directModes": "WALK"})
            legs = (data.get("direct") or [{}])[0].get("legs", []) if isinstance(data, dict) else []
            poly = legs[0].get("legGeometry", {}).get("points", "") if legs else ""
        except (_TravelBackendError, KeyError, TypeError, IndexError, AttributeError):
            poly = ""
        out.append(f"route ({r}): {poly}" if poly else f"route ({r}): (no walking route found)")
    return "\n".join(out)
