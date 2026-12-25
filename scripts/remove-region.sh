#!/usr/bin/env bash
#
# remove-region.sh <slug> drops one region's OSM and optional transit layer.
# Exit 0 after both imports, 2 if engine coverage is uncertain after a failure.
# The Provisioner owns regions.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=travel-lib.sh
source "$HERE/travel-lib.sh"

BASE_REGION_SLUG="${ASSIST_GEO_BASE_SLUG:-${BASE_REGION_SLUG:-norcal}}"
SLUG="${1:-}"

valid_slug "$SLUG" || die "invalid region slug: '${SLUG}'"
REGION_FILE="$(region_file "$SLUG")"
[ "$REGION_FILE" != "$(region_file "$BASE_REGION_SLUG")" ] || die "refusing to remove the base region"
[ "$REGION_FILE" != "$INPUT_DIR/$MERGED_OSM" ] || die "refusing to remove the merged map"

take_lock
[ -f "$REGION_FILE" ] || die "region '$SLUG' is not loaded"
# Check the actual sources under the writer lock, even for direct invocations.
remaining=()
for f in "$INPUT_DIR"/*.osm.pbf; do
    [ -f "$f" ] || continue
    [ "$f" = "$INPUT_DIR/$MERGED_OSM" ] || [ "$f" = "$REGION_FILE" ] || remaining+=("$f")
done
[ "${#remaining[@]}" -gt 0 ] || die "refusing to remove the only loaded region"

tmpdir="$(mktemp -d "$TRAVEL_INFRA_DIR/.rm-tmp.XXXXXX")"
gtfs="${REGION_FILE%.osm.pbf}-gtfs.zip"
rebuilding=0
committed=0
restore() {
    if [ "$committed" = 0 ]; then
        [ ! -f "$tmpdir/source" ] || mv -f "$tmpdir/source" "$REGION_FILE"
        [ ! -f "$tmpdir/transit" ] || mv -f "$tmpdir/transit" "$gtfs"
        [ ! -f "$tmpdir/config.bak" ] || mv -f "$tmpdir/config.bak" "$CONFIG"
        if [ -f "$tmpdir/map.bak" ]; then
            mv -f "$tmpdir/map.bak" "$INPUT_DIR/$MERGED_OSM"
        elif [ "$rebuilding" = 1 ]; then
            rm -f "$INPUT_DIR/$MERGED_OSM"
        fi
    fi
    rm -rf "$tmpdir"
    # Restoring the inputs cannot undo an in-place import or a database wipe.
    if [ "$committed" = 0 ] && [ "$rebuilding" = 1 ]; then exit 2; fi
}
trap restore EXIT

mv "$REGION_FILE" "$tmpdir/source"
if [ "${#remaining[@]}" = 1 ]; then
    cp "${remaining[0]}" "$tmpdir/$MERGED_OSM"
    validate_pbf "$tmpdir/$MERGED_OSM" || die "invalid remaining map"
else
    merge_regions "$tmpdir/$MERGED_OSM" || die "merge after removal failed"
fi

# Match add-transit.sh's generated key AND path. Never remove another dataset
# that happens to share a name, or a zip another dataset still references.
python3 - "$CONFIG" "$tmpdir/config.new" "$SLUG" "$MERGED_OSM" <<'PY'
import shutil
import sys
from pathlib import Path

import yaml

config, output, slug, merged = sys.argv[1:]
cfg = yaml.safe_load(Path(config).read_text())
datasets = cfg.get("timetable", {}).get("datasets", {})
key = slug.replace("/", "-")
path = f"input/{key}-gtfs.zip"
owned = key in datasets
if owned:
    if datasets[key].get("path") != path:
        sys.exit("Transit dataset does not match the region file")
    del datasets[key]
    root = Path(config).parent
    if any((root / d["path"]).resolve() == (root / path).resolve() for d in datasets.values()):
        sys.exit("Another transit dataset uses the region file")
    source = root / path
    if source.is_file():
        source.rename(Path(output).with_name("transit"))
if "osm" not in cfg:
    sys.exit("Missing osm in config.yml")
if owned or cfg["osm"] != f"input/{merged}":
    cfg["osm"] = f"input/{merged}"
    shutil.copy(config, output)
    Path(output).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

if [ -f "$tmpdir/config.new" ]; then
    mv "$CONFIG" "$tmpdir/config.bak"
    mv "$tmpdir/config.new" "$CONFIG"
fi
[ ! -f "$INPUT_DIR/$MERGED_OSM" ] || mv "$INPUT_DIR/$MERGED_OSM" "$tmpdir/map.bak"
mv "$tmpdir/$MERGED_OSM" "$INPUT_DIR/$MERGED_OSM"
rebuilding=1
reimport_motis || die "MOTIS reimport failed"
reimport_nominatim || die "Nominatim reimport failed"
wait_nominatim_ready || die "Nominatim import did not complete after removal"
committed=1
log "region '$SLUG' removed and the geocoder is live again."
