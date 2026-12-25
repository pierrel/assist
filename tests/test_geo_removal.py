"""Exercise the management page through the actual worker, shell and filesystem."""
import fcntl
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from assist.geo.catalog import Catalog
from assist.geo.model import Region, STATE_READY
from assist.geo.seed import seed_registry
from assist.geo.proposals import Proposal, ProposalStore
from assist.geo.provisioner import Provisioner
from assist.geo.registry import RegionRegistry
from manage.web import geo, threads


@pytest.fixture
def regions(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    inputs.mkdir()
    registry = RegionRegistry(str(tmp_path))
    proposals = ProposalStore(str(tmp_path))
    datasets = {}
    for slug in ("norcal", "us/oregon"):
        registry.put(Region(slug, slug.title(), (0, 0, 1, 1), has_transit=True, state=STATE_READY))
        key = slug.replace("/", "-")
        (inputs / f"{key}.osm.pbf").write_bytes(b"OSMHeader" + key.encode() + bytes(1000000))
        (inputs / f"{key}-gtfs.zip").write_text(key)
        datasets[key] = {"path": f"input/{key}-gtfs.zip"}
    (inputs / "combined.osm.pbf").write_bytes(b"prior map")
    (tmp_path / "config.yml").write_text(yaml.safe_dump({
        "osm": "input/combined.osm.pbf", "timetable": {"datasets": datasets}}))

    # Only the container engine and readiness endpoint are simulated. Record the
    # actual inputs presented to each import before the script commits or rolls back.
    docker = tmp_path / "docker"
    docker.write_text(r"""#!/bin/bash
set -eu
cd "$TRAVEL_INFRA_DIR"
case "$*" in
    *"osmium merge"*) while [[ "$1" != --entrypoint ]]; do shift; done
        shell=$2; shift 3; exec "$shell" "$@" ;;
    "volume ls -q") if [ ! -f fresh ]; then echo nominatim-geocoder-data; fi ;;
    "volume rm "*) [ ! -f volume-busy ] && [ ! -f fresh ] ;;
    *" import") cp config.yml motis.yml; cp input/combined.osm.pbf motis.map
        if [ -f interrupt ]; then kill -KILL "$PPID"; fi ;;
    "run -d "*) printf '%s\n' "$@" > nominatim.args
        cp input/combined.osm.pbf nominatim.map ;;
    "ps "*) [ ! -f import-failed ] && echo nominatim-geocoder ;;
esac
""")
    docker.chmod(0o755)
    # Run the actual container pipeline with a stand-in for each osmium command.
    osmium = tmp_path / "osmium"
    osmium.write_text(r"""#!/bin/bash
set -eu
case "$1" in
    merge) shift 3; cat "$@"; [ ! -f merge-failed ] ;;
    time-filter) while [[ "$1" != -o ]]; do shift; done
        LC_ALL=C sed '/^r41 v1$/d' > "$2" ;;
    *) exit 1 ;;
esac
""")
    osmium.chmod(0o755)
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/bash\necho 200\n")
    curl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin")
    monkeypatch.setenv("DOCKER_HOST", "unix:///nonexistent")
    monkeypatch.setattr(threads, "GEO_DIR", str(tmp_path))
    monkeypatch.setattr(threads, "GEO_REGISTRY", registry)
    monkeypatch.setattr(threads.MANAGER, "list", lambda: [])
    worker = Provisioner(registry, proposals, threads._run_region_job, None, lambda: False)
    monkeypatch.setattr(geo, "GEO_REGISTRY", registry)
    monkeypatch.setattr(geo, "GEO_PROPOSALS", proposals)
    monkeypatch.setattr(geo, "_PROVISIONER", worker)
    with worker._executor:
        yield TestClient(geo.app)


def _review(regions):
    page = regions.get("/geo").text
    assert "/geo/norcal/delete" not in page
    assert "Confirm deletion" in page
    form = page.split('action="/geo/us/oregon/delete"')[1].split("</form>")[0]
    return dict(re.findall(r'name="(.*?)" value="(.*?)"', form))


def _remove(regions):
    response = regions.post("/geo/us/oregon/delete", data=_review(regions),
                            follow_redirects=False)
    assert response.status_code == 303
    geo._PROVISIONER._executor.submit(lambda: None).result(timeout=10)
    return regions.get("/geo").text


@pytest.mark.parametrize("fresh", [False, True])
def test_remove_region(regions, tmp_path, fresh):
    if fresh:
        (tmp_path / "fresh").touch()
    page = _remove(regions)
    assert "us/oregon" not in page and "norcal" in page
    inputs = tmp_path / "input"
    assert not (inputs / "us-oregon.osm.pbf").exists()
    for name in ("input/combined.osm.pbf", "motis.map", "nominatim.map"):
        assert (tmp_path / name).read_bytes() == (inputs / "norcal.osm.pbf").read_bytes()
    args = (tmp_path / "nominatim.args").read_text().splitlines()
    assert {"--memory=7g", "--memory-swap=7g"} <= set(args)
    env = {value for flag, value in zip(args, args[1:]) if flag == "-e"}
    assert {"THREADS=2", "POSTGRES_SHARED_BUFFERS=512MB", "POSTGRES_WORK_MEM=16MB",
            "POSTGRES_MAINTENANCE_WORK_MEM=512MB", "POSTGRES_AUTOVACUUM_WORK_MEM=128MB",
            "POSTGRES_EFFECTIVE_CACHE_SIZE=4GB"} <= env
    assert (inputs / "norcal-gtfs.zip").read_text() == "norcal"
    for name in ("config.yml", "motis.yml"):
        datasets = yaml.safe_load((tmp_path / name).read_text())["timetable"]["datasets"]
        assert datasets == {"norcal": {"path": "input/norcal-gtfs.zip"}}
    assert not (inputs / "us-oregon-gtfs.zip").exists()


def test_delete_requires_current_review_and_csrf(regions, tmp_path):
    assert 'href="/geo"' in threads.render_index()
    form = _review(regions)
    url = "/geo/us/oregon/delete"
    assert regions.post(url, data={"review": form["review"]}).status_code == 403
    assert regions.post(url, data={"token": form["token"]}).status_code == 409
    assert regions.post("/geo/norcal/delete", data=form).status_code == 409
    geo.GEO_REGISTRY.update("us/oregon", lambda r: replace(r, added_at="new"))
    assert regions.post(url, data=form).status_code == 409
    assert not list(tmp_path.glob(".job-*"))


def test_lock_and_last_source_refusals(regions, tmp_path):
    with (tmp_path / ".travel-data.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "Removal failed" in _remove(regions)
    assert geo.GEO_REGISTRY.is_loaded("us/oregon")
    (tmp_path / "input/norcal.osm.pbf").unlink()
    assert "Removal failed" in _remove(regions)
    assert (tmp_path / "input/us-oregon.osm.pbf").exists()
    assert not (tmp_path / "motis.map").exists()


@pytest.mark.parametrize("failure", ["volume-busy", "import-failed"])
def test_partial_rebuild_restores_inputs_without_claiming_coverage(regions, tmp_path, failure):
    (tmp_path / failure).touch()
    inputs = tmp_path / "input"
    original = {f: f.read_bytes() for f in [*inputs.iterdir(), tmp_path / "config.yml"]}
    assert "Coverage unverified" in _remove(regions)
    assert all(f.read_bytes() == content for f, content in original.items())
    assert (tmp_path / "motis.map").read_bytes() == (inputs / "norcal.osm.pbf").read_bytes()
    # A web restart must not infer the engines' coverage from restored files.
    region = geo.GEO_REGISTRY.get("us/oregon")
    (tmp_path / "catalog.json").write_text(json.dumps([dict(region.to_dict(), url="example")]))
    seed_registry(geo.GEO_REGISTRY, Catalog(str(tmp_path)), str(inputs), "norcal", None)
    assert not geo.GEO_REGISTRY.is_loaded("us/oregon")
    assert geo.GEO_REGISTRY.is_loaded("norcal")
    (tmp_path / failure).unlink()
    assert "us/oregon" not in _remove(regions)


def test_no_transit_and_multiple_retained_sources(regions, tmp_path):
    inputs = tmp_path / "input"
    (inputs / "us-oregon-gtfs.zip").unlink()
    # Simulated osmium encodes two versions of the same relation on separate lines.
    with (inputs / "norcal.osm.pbf").open("ab") as f:
        f.write(b"\nr41 v2\n")
    (inputs / "second.osm.pbf").write_bytes(b"r41 v1\nsecond source")
    config = tmp_path / "config.yml"
    original = ("osm: input/combined.osm.pbf\n# only the base has transit\n"
                "timetable:\n  datasets:\n    base:\n      path: input/norcal-gtfs.zip\n")
    config.write_text(original)
    geo.GEO_REGISTRY.update("us/oregon", lambda r: replace(r, has_transit=False))
    assert "us/oregon" not in _remove(regions)
    assert config.read_text() == original
    assert (tmp_path / "motis.map").read_bytes() == (
        (inputs / "norcal.osm.pbf").read_bytes() + b"second source")


def test_failed_merge_with_valid_partial_output_aborts_before_swap(regions, tmp_path):
    inputs = tmp_path / "input"
    (inputs / "second.osm.pbf").write_bytes(b"second source")
    (tmp_path / "merge-failed").touch()
    assert "Removal failed" in _remove(regions)
    assert (inputs / "combined.osm.pbf").read_bytes() == b"prior map"
    assert (inputs / "us-oregon.osm.pbf").exists()
    assert not (tmp_path / "motis.map").exists()


def test_shared_transit_source_is_preserved(regions, tmp_path):
    config = tmp_path / "config.yml"
    cfg = yaml.safe_load(config.read_text())
    cfg["timetable"]["datasets"]["other"] = {"path": "./input/us-oregon-gtfs.zip"}
    config.write_text(yaml.safe_dump(cfg))
    assert "Removal failed" in _remove(regions)
    assert (tmp_path / "input/us-oregon-gtfs.zip").is_file()
    assert yaml.safe_load(config.read_text()) == cfg
    assert not (tmp_path / "motis.map").exists()


def test_retry_interrupted_removal(regions, tmp_path):
    (tmp_path / "interrupt").touch()
    assert "Coverage unverified" in _remove(regions)
    (tmp_path / "interrupt").unlink()
    assert (tmp_path / "input/us-oregon.osm.pbf").exists()
    # Another writer can change shared config after the dead job loses its lock.
    config = tmp_path / "config.yml"
    with config.open("a") as f:
        f.write("new_setting: true\n")
    assert "us/oregon" not in _remove(regions)
    assert yaml.safe_load(config.read_text())["new_setting"] is True
    assert not (tmp_path / "input/us-oregon-gtfs.zip").exists()
    assert (tmp_path / "input/norcal-gtfs.zip").read_text() == "norcal"
    assert not list(tmp_path.glob(".rm-*"))


@pytest.mark.parametrize("interrupted_recovery", [False, True])
def test_restart_during_removal_does_not_reoffer_held_download(regions, interrupted_recovery):
    proposal = Proposal("us/oregon", "Oregon", (0, 0, 1, 1), None, "t1", "Travel", "old")
    geo.GEO_PROPOSALS.put(proposal)
    geo.GEO_REGISTRY.update(proposal.slug, lambda r: replace(
        r, removal=True, state="importing", completion_delivered=False, approval_id=proposal.identity))
    if interrupted_recovery:
        # Stop after persisting failed, before retiring the held proposal.
        assert geo.GEO_REGISTRY.reconcile() == [proposal.slug]
    geo._PROVISIONER.reconcile()
    assert "Approve download" not in regions.get("/geo").text
    geo.GEO_PROPOSALS.put(replace(proposal, created_at="new"))
    geo._PROVISIONER.reconcile()
    assert "Approve download" in regions.get("/geo").text


def test_retry_after_imports_finish_before_registry_update(regions, tmp_path):
    # Simulate losing the web process after script success but before it
    # could publish the result. Disk contains the completed removal.
    old = geo.GEO_REGISTRY.get("us/oregon")
    assert "us/oregon" not in _remove(regions)
    geo.GEO_REGISTRY.put(replace(old, state="importing", removal=True))
    geo._PROVISIONER.reconcile()
    (tmp_path / "motis.map").unlink()
    assert "us/oregon" not in _remove(regions)
    assert (tmp_path / "motis.map").read_bytes() == (tmp_path / "input/norcal.osm.pbf").read_bytes()


@pytest.mark.parametrize("failure", ["log", "cleanup"])
def test_late_failure_does_not_restore_ready(regions, tmp_path, monkeypatch, failure):
    # Fail the final log or scratch cleanup after both imports and source unlink.
    env = tmp_path / "full-log"
    env.write_text("""echo() {
        if [[ "$*" == *"removed and the geocoder"* ]]; then
            builtin echo "$@" >/dev/full
        else
            builtin echo "$@"
        fi
    }
""")
    if failure == "cleanup":
        env.write_text("rmdir() { return 1; }\n")
    monkeypatch.setenv("BASH_ENV", str(env))
    page = _remove(regions)
    assert not (tmp_path / "input/us-oregon.osm.pbf").exists()
    assert "Coverage unverified" in page
    monkeypatch.delenv("BASH_ENV")
    assert "us/oregon" not in _remove(regions)


@pytest.mark.parametrize("restore_fails", [False, True])
def test_termination_after_transit_unlink(regions, tmp_path, monkeypatch, restore_fails):
    env = tmp_path / "stop-after-unlink"
    env.write_text("""rm() {
        command rm "$@"
        if [[ "$1" == */us-oregon-gtfs.zip ]]; then kill -TERM "$$"; fi
    }
""")
    if restore_fails:
        with env.open("a") as script:
            script.write("""ln() {
                if [[ "$1" == */transit ]]; then return 1; fi
                command ln "$@"
            }
""")
    monkeypatch.setenv("BASH_ENV", str(env))
    assert "Coverage unverified" in _remove(regions)
    datasets = yaml.safe_load((tmp_path / "config.yml").read_text())["timetable"]["datasets"]
    if restore_fails:
        assert "us-oregon" not in datasets
        assert next(tmp_path.glob(".rm-tmp.*/transit")).read_text() == "us-oregon"
    else:
        assert (tmp_path / datasets["us-oregon"]["path"]).read_text() == "us-oregon"
    monkeypatch.delenv("BASH_ENV")
    assert "us/oregon" not in _remove(regions)
