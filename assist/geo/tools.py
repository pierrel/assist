"""Normal web chat tools for loaded maps and downloadable regions.

The web service injects the stores when travel data is configured. Inbound
SMS triage receives none of these tools. A download proposal records a catalog
entry for approval. A removal proposal links to a fresh review of a loaded
region on the Geo page. Only human confirmation can start either job.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import requests
from langgraph.config import get_config

from assist.geo.catalog import Catalog
from assist.geo.model import Region, STATE_IMPORTING, STATE_READY
from assist.geo.proposals import Proposal, ProposalStore
from assist.geo.registry import RegionRegistry

logger = logging.getLogger(__name__)

_MAX_CANDIDATES = 8
_HEAD_TIMEOUT_S = 10
_ALLOWED_PBF_HOST = "download.geofabrik.de"   # matches the builder's T2 gate

# U2: the cost the user consents to isn't bytes — it's the geocoder rebuild. A fixed,
# code-supplied line (never agent prose) shown with every proposal; the web approval
# UI reuses it.
DEGRADATION_WARNING = ("Adding a region downloads map data and rebuilds the geocoder "
                       "(can take up to a few hours); address lookups for all regions "
                       "are degraded until it finishes.")


def _thread_id() -> str | None:
    try:
        tid = ((get_config() or {}).get("configurable") or {}).get("thread_id")
    except RuntimeError:   # outside a langgraph runtime (direct call in a test)
        return None
    # coerce to str: the config may carry a UUID object (AgentHarness), and origin_tid
    # is persisted as JSON + passed to the dispatch callback — both want a string.
    return str(tid) if tid is not None else None


def _fmt_size(n: int | None) -> str:
    if n is None:
        return "size unknown"
    mb = n / 1e6
    return f"~{mb / 1000:.1f} GB" if mb >= 1000 else f"~{mb:.0f} MB"


def _head_size(url: str) -> int | None:
    """The one deterministic download-size figure (T4): a single bounded HEAD on the
    catalog's PBF URL. Redirects are handled MANUALLY, at most one hop, with each target
    validated https-on-Geofabrik (T2) BEFORE the request to it is issued — so no HEAD is
    ever sent to an off-host redirect target (a request-following boundary, not an
    after-the-fact check). Geofabrik's -latest URLs 302 once to a dated file on the same
    host (else the size always comes back empty). A non-2xx (a 404/500 error-page length
    isn't the file size) or any failure → None (size unknown), never a raise."""
    def _validated(u: str) -> str | None:
        p = urlparse(u)
        if p.scheme != "https" or p.netloc != _ALLOWED_PBF_HOST:
            logger.warning("geo: refusing size HEAD to off-host url %s", u)
            return None
        return u
    if _validated(url) is None:
        return None
    try:
        resp = requests.head(url, timeout=_HEAD_TIMEOUT_S, allow_redirects=False)
        if resp.is_redirect:                     # the one legitimate -latest 302
            nxt = _validated(urljoin(url, resp.headers.get("Location", "")))
            if nxt is None:
                return None
            resp = requests.head(nxt, timeout=_HEAD_TIMEOUT_S, allow_redirects=False)
            if resp.is_redirect:                 # a second hop is not expected — refuse the chain
                return None
        if resp.status_code // 100 != 2:   # a 3xx/4xx/5xx Content-Length is not the file size
            return None
        n = int(resp.headers.get("Content-Length", ""))
        return n if n > 0 else None
    except (requests.RequestException, ValueError):
        return None


def removal_problem(regions: list[Region], slug: str, base_slug: str) -> str | None:
    """Check the current review target. Only the existing Geo form can submit a job."""
    if len(slug) > 64 or not re.fullmatch(r"[a-z0-9-]+(?:/[a-z0-9-]+)*", slug):
        return "Use an exact loaded region id from list_regions."
    region = next((r for r in regions if r.slug == slug), None)
    if region is None:
        return "That id isn't listed in the region registry. Check list_regions to clarify the map."
    if region.state == STATE_IMPORTING:
        return "A job for this region is queued or running. Check Geo regions for progress."
    if region.state != STATE_READY:
        return "The region is marked failed. Check Geo regions for recovery options."
    key = slug.replace("/", "-")
    if key == base_slug.replace("/", "-"):
        return "The base map is protected."
    if any(r.slug != slug and r.slug.replace("/", "-") == key for r in regions):
        return "Multiple regions share this map file. Removal is unavailable."
    if not any(r.slug != slug and r.state == STATE_READY for r in regions):
        return "This is the only ready map. At least one must remain."
    return None


def geo_tools(registry: RegionRegistry, catalog: Catalog,
              proposals: ProposalStore, *, base_slug: str = "norcal") -> list:
    """Build the web tools over the configured travel stores and protected map."""

    def list_regions() -> str:
        """List loaded maps with exact region ids and public transit coverage.
        Check this list before proposing removal of a downloaded map.

        Call this when the user asks what areas or places you cover, and when a place
        can't be found (to tell them what IS covered before offering to download more),
        and before telling the user transit is unavailable somewhere (so you can name
        the region). Takes no arguments.
        """
        try:
            ready = [r for r in registry.all() if r.state == STATE_READY]
        except OSError:
            return "Couldn't read the map registry. Loaded regions are unknown."
        if not ready:
            return "No regions are loaded according to the ready list. Check Geo regions for pending or failed jobs."
        lines = [f"- {r.display_name} ({'with transit' if r.has_transit else 'no transit'}) [id: {r.slug}]"
                 for r in sorted(ready, key=lambda r: r.display_name)]
        return "Loaded regions:\n" + "\n".join(lines)

    def find_regions(query: str) -> str:
        """Find DOWNLOADABLE geographic regions matching a place, so you can offer to add
        one. Pass a region/state/area NAME as the user said it, or — for a city or
        address you can't locate — the state, province, or region it is in that you
        infer (e.g. for "Seattle" pass "Washington"; for "a cafe in San Diego" pass
        "Southern California" or "California"). NEVER type a region id yourself — pass a
        name and use the exact id from the result.

        Returns candidate regions, each with its exact id (and whether it's already
        loaded), smallest area first (prefer the tightest region covering the need). If
        nothing matches, the place may be a typo or you named the wrong area — ask the
        user to clarify which state/region it's in.
        """
        hits = catalog.search(query)
        if not hits:
            return (f"No downloadable region matches \"{query}\". Ask the user which US "
                    "state or larger region the place is in, then search that.")
        # READY only — matches list_regions/is_loaded; a failed/importing region must
        # NOT read as "already loaded" (else the agent tells the user they're covered
        # when they're not, and won't re-offer the download).
        loaded = {r.slug for r in registry.all() if r.state == STATE_READY}
        lines = [f"- {e.display_name} [id: {e.slug}]"
                 f"{' — already loaded' if e.slug in loaded else ''}"
                 for e in hits[:_MAX_CANDIDATES]]
        more = "" if len(hits) <= _MAX_CANDIDATES else f"\n(+{len(hits) - _MAX_CANDIDATES} more; refine the name)"
        return ("Matching downloadable regions, SMALLEST AREA FIRST — prefer the TOP "
                "(smallest) one that covers the place (a city or state, not a whole "
                "country) unless the user asks for a wider area:\n" + "\n".join(lines) + more)

    def propose_region_download(region_id: str, user_request: str) -> str:
        """Record a proposal to download a new geographic region, for the user to
        approve. This does NOT download anything — the download and import only start
        after the user approves the proposal themselves.

        Call this only after the user confirms they want the region added.
        ``region_id`` must be the exact id from a ``find_regions`` result (e.g.
        "us/washington") — never one you typed yourself. ``user_request`` is the user's
        original ask, verbatim (e.g. "directions in Portland next week"), so it can be
        picked back up once the region is ready.
        """
        slug = str(region_id or "").strip()
        # The by-construction sink (B1): only a catalog id is proposable; a typed /
        # hallucinated / injected id dies here, before any record exists.
        entry = catalog.get(slug)
        if entry is None:
            return (f"\"{slug}\" is not a downloadable region id. Call find_regions "
                    "with the place's name and use the exact id it returns.")
        existing = registry.get(slug)
        if existing is not None and existing.state == STATE_READY:
            return f"{entry.display_name} is already loaded — no download needed."
        if existing is not None and existing.state == STATE_IMPORTING:
            # already approved + downloading — re-proposing would overwrite the pending
            # record's thread/request (a TOCTOU on the approval), and the "awaiting
            # approval" reply would be false.
            return f"{entry.display_name} is already downloading — no new proposal needed."
        tid = _thread_id()
        if not tid:
            return "Couldn't record the proposal: no active thread."
        size = _head_size(entry.url)
        with proposals.locked():
            current = registry.get(slug)
            if current is not None and current.state in {STATE_READY, STATE_IMPORTING}:
                return f"{entry.display_name} is already loaded or downloading — no new proposal needed."
            proposals.put(Proposal(
                slug=slug, display_name=entry.display_name, bbox=entry.bbox,
                size_bytes=size, origin_tid=tid,
                # collapse whitespace/newlines to a single line — it's later interpolated as a
                # quoted string into the completion turn; control chars would garble it
                user_request=" ".join(str(user_request or "").split())[:500],
                created_at=datetime.now(timezone.utc).isoformat()))
        return (f"Proposed downloading {entry.display_name} ({_fmt_size(size)}). "
                f"{DEGRADATION_WARNING} Nothing downloads until the user approves the "
                "proposal; tell them it's awaiting their approval.")

    def propose_region_removal(region_id: str) -> str:
        """Prepare a confirmation link for deleting a downloaded map.
        Use the exact id from list_regions. If the user's choice is unclear, ask first.
        Share the returned link unchanged. Only the user can confirm deletion.
        """
        try:
            regions = registry.all()
        except OSError:
            return "Couldn't read the map registry. No deletion was requested."
        problem = removal_problem(regions, region_id, base_slug)
        if problem:
            return problem
        return (f"[Review map deletion](/geo?remove={region_id}) in the browser. "
                "This link starts no job. Confirm there to remove the map and its transit data. "
                "Address lookups will be unavailable during the rebuild.")

    return [list_regions, find_regions, propose_region_download, propose_region_removal]
