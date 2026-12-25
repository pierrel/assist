"""The /geo management view — loaded regions (delete / add-transit) + pending download
proposals (approve / decline).

All mutations go through the off-loop Provisioner or the ProposalStore; the routes only
enqueue (non-blocking) or do a quick store read (``run_in_threadpool``), so nothing heavy
runs on the single-worker asyncio loop. The destructive routes (delete especially — it
triggers a Nominatim rebuild) carry an in-memory CSRF token embedded in the page's forms:
a cross-origin/DNS-rebind forge can't read the page to obtain it, so it can't fire a
rebuild off one blind POST (design doc T1). Absent the geo stores (TRAVEL_INFRA_DIR unset)
the view 404s.
"""
from __future__ import annotations

import html
import secrets
import re

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from assist.geo.model import STATE_FAILED, STATE_IMPORTING, STATE_READY
from manage.web.approval_tokens import review_token
from manage.web.app import app
from manage.web.state import GEO_BASE_SLUG, GEO_CSRF, GEO_PROPOSALS, GEO_REGISTRY
from manage.web.threads import _FAVICON_LINKS, _PROVISIONER, _PULL_TO_REFRESH_SCRIPT


def approval_previews(tid: str) -> list[dict]:
    """Read recorded proposals and actual job states, including while Runs are ready."""
    if GEO_PROPOSALS is None or GEO_REGISTRY is None:
        return []
    from assist.geo.tools import DEGRADATION_WARNING
    values = []
    for proposal in GEO_PROPOSALS.all():
        if proposal.origin_tid != tid:
            continue
        region = GEO_REGISTRY.get(proposal.slug)
        state = region.state if region is not None else "pending"
        if state == "failed" and region.approval_id != proposal.identity:
            state = "pending"
        values.append({"kind": "geo_download", "token": review_token("geo_download", proposal.to_dict()),
                       "slug": proposal.slug, "display_name": proposal.display_name,
                       "size_bytes": proposal.size_bytes, "state": state,
                       "warning": DEGRADATION_WARNING,
                       "decisions": ["approve", "reject"] if state == "pending" else []})
    return values


def approval_decision(tid: str, token: str, decision: str) -> dict:
    """Apply a reviewed download decision through the existing job owner."""
    _require_geo()
    if re.fullmatch(r"[0-9a-f]{64}", token) is None:
        raise HTTPException(status_code=409, detail="Download review is invalid; refresh and review")
    if decision not in {"approve", "reject"}:
        raise HTTPException(status_code=422, detail="Invalid download decision")
    proposal = next((p for p in GEO_PROPOSALS.all() if p.origin_tid == tid
                     and secrets.compare_digest(token, review_token("geo_download", p.to_dict()))), None)
    if proposal is None:
        raise HTTPException(status_code=409, detail="Download proposal changed; refresh and review")
    try:
        status, replayed = _PROVISIONER.decide(proposal, decision)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"thread_id": tid, "kind": "geo_download", "token": token,
            "status": status, "replayed": replayed}



def _require_geo():
    if GEO_REGISTRY is None or GEO_PROPOSALS is None or _PROVISIONER is None:
        raise HTTPException(status_code=404, detail="geo is not configured")


def _check_csrf(token: str | None):
    if not isinstance(token, str) or not token.isascii() or not secrets.compare_digest(token, GEO_CSRF):
        raise HTTPException(status_code=403, detail="bad or missing form token")


def _fmt_size(n: int | None) -> str:
    if not n:
        return "size unknown"   # HEAD couldn't determine it — say so, don't render blank
    mb = n / 1e6
    return f"~{mb / 1000:.1f} GB" if mb >= 1000 else f"~{mb:.0f} MB"


def _btn(action: str, label: str, cls: str = "btn-secondary", *, review: str = "") -> str:
    return (f'<form method="post" action="{action}" style="display:inline">'
            f'<input type="hidden" name="token" value="{GEO_CSRF}">'
            f'<input type="hidden" name="review" value="{review}">'
            f'<button class="btn {cls}" type="submit">{label}</button></form>')


def _can_remove(region) -> bool:
    return (region.slug.replace("/", "-") != GEO_BASE_SLUG.replace("/", "-")
            and (region.state == STATE_READY or region.removal and region.state == STATE_FAILED))


def _render(regions, proposals) -> str:
    prop_rows = ""
    held = {r.slug for r in regions if r.state in (STATE_READY, STATE_IMPORTING)}
    for p in sorted(proposals, key=lambda p: p.created_at):
        if p.slug in held:
            continue
        s = html.escape(p.slug)
        review = review_token("geo_download", p.to_dict())
        prop_rows += (
            f"<tr><td>{html.escape(p.display_name)} <code>{s}</code></td>"
            f"<td>{_fmt_size(p.size_bytes)}</td>"
            f"<td>{_btn(f'/geo/{s}/approve', 'Approve download', 'merge-btn', review=review)} "
            f"{_btn(f'/geo/{s}/decline', 'Decline', review=review)}</td></tr>")
    prop_tbl = (f"<h2>Pending downloads</h2><p class='muted'>Approving starts a download + "
                f"map-data rebuild (address lookups are degraded until it finishes).</p>"
                f"<table><tbody>{prop_rows}</tbody></table>" if prop_rows else "")

    reg_rows = ""
    for r in sorted(regions, key=lambda r: r.display_name):
        s = html.escape(r.slug)
        transit = "transit" if r.has_transit else "no transit"
        state = "" if r.state == STATE_READY else f' <span class="paused">({html.escape(r.state)})</span>'
        add_transit = "" if r.has_transit or r.state != STATE_READY else _btn(f"/geo/{s}/transit", "Add transit")
        if r.removal:
            message = {STATE_IMPORTING: "Removing. Refresh to check progress.",
                       STATE_READY: "Removal failed before the rebuild.",
                       STATE_FAILED: "Removal incomplete. Coverage unverified."}
            state = f' <span class="paused">{message[r.state]}</span>'
        delete = ""
        if _can_remove(r):
            review = review_token("geo_remove", r.to_dict())
            confirm = _btn(f"/geo/{s}/delete", "Confirm deletion", review=review)
            delete = (f"<details><summary>Delete</summary>Remove {s} and its transit data? "
                      "Address lookups will be unavailable during the rebuild. "
                      f"{confirm}</details>")
        reg_rows += (f"<tr><td>{html.escape(r.display_name)} <code>{s}</code>{state}</td>"
                     f"<td>{transit}</td><td>{add_transit} {delete}</td></tr>")
    reg_tbl = (f"<table><thead><tr><th>Region</th><th>Transit</th><th></th></tr></thead>"
               f"<tbody>{reg_rows}</tbody></table>" if reg_rows else "<p>No regions loaded.</p>")

    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Geo regions</title>"
        f"{_FAVICON_LINKS}"
        "<style>body{font-family:system-ui;margin:1rem;max-width:760px}"
        "table{width:100%;border-collapse:collapse;margin:.5rem 0}"
        "td,th{text-align:left;padding:.4rem;border-bottom:1px solid #ddd}"
        ".btn{padding:.3rem .6rem;border:1px solid #ccc;border-radius:6px;cursor:pointer;background:#f6f6f6}"
        ".merge-btn{background:#e7f0ff}.muted,.paused{color:#888}code{color:#666;font-size:.85em}</style>"
        "</head><body><h1>Geo regions</h1>"
        f"{prop_tbl}<h2>Loaded regions</h2>{reg_tbl}"
        f"{_PULL_TO_REFRESH_SCRIPT}</body></html>")


@app.get("/geo", response_class=HTMLResponse)
async def geo_view():
    _require_geo()
    regions = await run_in_threadpool(GEO_REGISTRY.all)
    proposals = await run_in_threadpool(GEO_PROPOSALS.all)
    return HTMLResponse(await run_in_threadpool(_render, regions, proposals))


def _next(form) -> str:
    """Where to redirect after the action — a same-site path from the form's `redirect`
    (so the in-thread approve/decline returns to the thread), else the /geo page. Honored
    only as a Location header, so it must be a bare local path: a single leading '/' (no
    '//' or '/\\' protocol-relative open redirect) and no control chars (no CR/LF header
    splitting). Anything else falls back to /geo — never an open/injected redirect."""
    dest = form.get("redirect") or ""
    ok = (dest.startswith("/") and not dest.startswith("//") and "\\" not in dest
          and not any(ord(c) < 0x20 for c in dest))
    return dest if ok else "/geo"


@app.post("/geo/{slug:path}/approve")
async def geo_approve(slug: str, request: Request):
    _require_geo()
    form = await request.form()
    _check_csrf(form.get("token"))
    # fire the RECORDED slug's add (submit refuses without a pending proposal)
    proposal = await run_in_threadpool(GEO_PROPOSALS.get, slug)
    if proposal is not None:
        await run_in_threadpool(approval_decision, proposal.origin_tid,
                               str(form.get("review") or ""), "approve")
    return RedirectResponse(_next(form), status_code=303)


@app.post("/geo/{slug:path}/decline")
async def geo_decline(slug: str, request: Request):
    _require_geo()
    form = await request.form()
    _check_csrf(form.get("token"))
    proposal = await run_in_threadpool(GEO_PROPOSALS.get, slug)
    if proposal is not None:
        await run_in_threadpool(approval_decision, proposal.origin_tid,
                               str(form.get("review") or ""), "reject")
    return RedirectResponse(_next(form), status_code=303)


@app.post("/geo/{slug:path}/delete")
async def geo_delete(slug: str, request: Request):
    _require_geo()
    form = await request.form()
    _check_csrf(form.get("token"))
    region = await run_in_threadpool(GEO_REGISTRY.get, slug)
    token = str(form.get("review") or "")
    if (region is None or not _can_remove(region) or not token.isascii()
            or not secrets.compare_digest(token, review_token("geo_remove", region.to_dict()))):
        raise HTTPException(status_code=409, detail="Refresh Geo regions and review the deletion")
    status = await run_in_threadpool(_PROVISIONER.submit, "remove", slug, expected=region)
    if status != "queued":
        raise HTTPException(status_code=409, detail=status)
    return RedirectResponse(_next(form), status_code=303)


@app.post("/geo/{slug:path}/transit")
async def geo_transit(slug: str, request: Request):
    _require_geo()
    form = await request.form()
    _check_csrf(form.get("token"))
    await run_in_threadpool(_PROVISIONER.submit, "transit", slug)
    return RedirectResponse(_next(form), status_code=303)
