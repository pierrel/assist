"""Exercise the chat link and Geo worker using temporary records and a stub map job."""
import re
import threading
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from assist.geo.catalog import Catalog
from assist.geo.model import Region, STATE_FAILED, STATE_IMPORTING, STATE_READY
from assist.geo.proposals import ProposalStore
from assist.geo.provisioner import Provisioner
from assist.geo.registry import RegionRegistry
from assist.geo.tools import geo_tools
from manage.web import geo, threads

OREGON = Region("us/oregon", "Oregon", (-125, 42, -116, 46), has_transit=True, state=STATE_READY)
BASE = Region("norcal", "Northern California", (-124, 36, -119, 42), state=STATE_READY)


@pytest.mark.parametrize("success", [True, False])
def test_chat_review_and_confirmation(tmp_path, monkeypatch, success):
    registry = RegionRegistry(str(tmp_path))
    proposals = ProposalStore(str(tmp_path))
    registry.put(BASE)
    registry.put(OREGON)
    jobs = []
    release = threading.Event()

    def run_job(op, slug):
        jobs.append((op, slug))
        assert release.wait(5)
        return success

    worker = Provisioner(registry, proposals, run_job, lambda *_: None, lambda: True)
    monkeypatch.setattr(geo, "GEO_REGISTRY", registry)
    monkeypatch.setattr(geo, "GEO_PROPOSALS", proposals)
    monkeypatch.setattr(geo, "_PROVISIONER", worker)
    client = TestClient(geo.app)
    tools = {t.__name__: t for t in geo_tools(registry, Catalog(str(tmp_path)), proposals)}
    try:
        assert "[id: us/oregon]" in tools["list_regions"]()
        reply = tools["propose_region_removal"]("us/oregon")
        assert "confirm" in reply.lower()
        html = threads._render_assistant_content("fixture", reply)
        link, = re.findall(r'href="([^"]+)"', html)
        page = client.get(link)
        assert page.status_code == 200
        assert "Oregon" in page.text and "norcal" not in page.text
        assert "transit" in page.text and "rebuild" in page.text
        (action, fields), = re.findall(r'action="([^"]+/delete)"[^>]*>(.*?)</form>', page.text)
        assert action == "/geo/us/oregon/delete"
        form = dict(re.findall(r'name="(\w+)" value="([^"]*)"', fields))
        assert client.post(action, data={}).status_code == 403
        assert jobs == [] and proposals.all() == [] and registry.get(OREGON.slug) == OREGON
        assert client.post(action, data=form, follow_redirects=False).status_code == 303
        assert registry.get(OREGON.slug).state == STATE_IMPORTING
        assert client.get(link).status_code == 409
        assert "/geo?" not in tools["propose_region_removal"](OREGON.slug)
    finally:
        release.set()
        worker._executor.shutdown()
    assert jobs == [("remove", OREGON.slug)]
    assert registry.get(BASE.slug) == BASE
    assert registry.is_loaded(OREGON.slug) is not success
    assert ("Oregon" in tools["list_regions"]()) is not success


def test_review_requires_one_exact_ready_nonbase_map(tmp_path, monkeypatch):
    registry = RegionRegistry(str(tmp_path))
    proposals = ProposalStore(str(tmp_path))
    registry.put(OREGON)
    monkeypatch.setattr(geo, "GEO_REGISTRY", registry)
    monkeypatch.setattr(geo, "GEO_PROPOSALS", proposals)
    monkeypatch.setattr(geo, "_PROVISIONER", object())
    client = TestClient(geo.app)
    review = geo_tools(registry, Catalog(str(tmp_path)), proposals)[-1]
    assert "only" in review(OREGON.slug)
    registry.put(BASE)
    for invalid in ("", "Oregon", "oregon", "us", "unknown", "norcal"):
        assert "/geo?" not in review(invalid)
        assert client.get("/geo", params={"remove": invalid}).status_code == 409
    assert client.get("/geo?remove=us/oregon&remove=norcal").status_code == 409
    registry.put(replace(OREGON, slug="us-oregon"))
    assert "share" in review(OREGON.slug)
    assert client.get("/geo?remove=us/oregon").status_code == 409
    registry.remove("us-oregon")
    registry.put(OREGON.with_state(STATE_FAILED))
    assert "failed" in review(OREGON.slug)
    assert client.get("/geo?remove=us/oregon").status_code == 409


def test_configured_base_and_unavailable_registry(tmp_path, monkeypatch):
    registry = RegionRegistry(str(tmp_path))
    registry.put(OREGON)
    registry.put(BASE)
    listing, _, _, review = geo_tools(registry, Catalog(str(tmp_path)), ProposalStore(str(tmp_path)),
                                      base_slug="us-oregon")
    assert "protected" in review(OREGON.slug)

    def unreadable():
        raise PermissionError("private path")

    monkeypatch.setattr(registry, "all", unreadable)
    assert "unknown" in listing()
    assert "Couldn't read" in review(BASE.slug)
