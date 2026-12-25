#!/usr/bin/env bash
#
# remove-region.sh <slug> [--retry] drops one region's OSM and optional transit layer.
# Exit 0 after both imports and cleanup. Exit 2 on incomplete rollback or
# any failure once rebuilding starts, including after the source is deleted.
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
# Only a reviewed retry can lack a source: the previous worker may have
# finished both imports and unlinked it before publishing the registry change.
# Rebuild from current retained inputs rather than assuming prior success.
if [ ! -f "$REGION_FILE" ]; then
    [ "${2:-}" = --retry ] && [ ! -e "$REGION_FILE" ] && [ ! -L "$REGION_FILE" ] \
        || die "region '$SLUG' is not loaded"
fi
# Check the actual sources under the writer lock, even for direct invocations.
remaining=()
for f in "$INPUT_DIR"/*.osm.pbf; do
    [ -f "$f" ] || continue
    [ "$f" = "$INPUT_DIR/$MERGED_OSM" ] || [ "$f" = "$REGION_FILE" ] || remaining+=("$f")
done
[ "${#remaining[@]}" -gt 0 ] || die "refusing to remove the only loaded region"

# Reuse only this slug's private staging area under the writer lock. A hard
# stop may leave prior outputs. Never restore old backups over newer data.
tmpdir="$TRAVEL_INFRA_DIR/.rm-tmp.${SLUG//\//_}"
[ ! -L "$tmpdir" ] || die "invalid removal directory"
mkdir -p -m 700 "$tmpdir"
clear_outputs() {
    rm -f "$tmpdir/config.new" "$tmpdir/config.bak" "$tmpdir/map.bak" "$tmpdir/$MERGED_OSM"
}
clear_outputs
interrupted=0
[ ! -f "$tmpdir/transit" ] || interrupted=1
gtfs="${REGION_FILE%.osm.pbf}-gtfs.zip"
rebuilding=0
removing_transit=0
committed=0
restore() {
    local status=$?
    # A cleanup error cannot certify the old inputs either. Include helpers.
    set -E
    trap 'exit 2' ERR
    if [ "$committed" = 0 ]; then
        # Restore the feed before its dataset. A failed link stops cleanup
        # here, preserving the recovery copy and the config without that feed.
        if [ "$removing_transit" = 1 ] && [ ! -e "$gtfs" ]; then
            ln "$tmpdir/transit" "$gtfs"
        fi
        if [ -f "$tmpdir/config.bak" ] && [ ! "$tmpdir/config.bak" -ef "$CONFIG" ]; then
            mv -f "$tmpdir/config.bak" "$CONFIG"
        fi
        if [ -f "$tmpdir/map.bak" ]; then
            [ "$tmpdir/map.bak" -ef "$INPUT_DIR/$MERGED_OSM" ] || mv -f "$tmpdir/map.bak" "$INPUT_DIR/$MERGED_OSM"
        elif [ "$rebuilding" = 1 ]; then
            rm -f "$INPUT_DIR/$MERGED_OSM"
        fi
    fi
    # Keep the transit ownership link across retries if the previous process
    # died after swapping config.yml and before committing the removal.
    if [ "$committed" = 1 ] || [ "$interrupted" = 0 ]; then
        rm -f "$tmpdir/transit"
    fi
    clear_outputs
    if [ ! -e "$tmpdir/transit" ]; then rmdir "$tmpdir"; fi
    # A late failure (even the final log write) must never restore READY.
    if [ "$status" != 0 ] && [ "$rebuilding" = 1 ]; then exit 2; fi
}
trap restore EXIT

if [ "${#remaining[@]}" = 1 ]; then
    cp "${remaining[0]}" "$tmpdir/$MERGED_OSM"
    validate_pbf "$tmpdir/$MERGED_OSM" || die "invalid remaining map"
else
    merge_regions "$tmpdir/$MERGED_OSM" "$REGION_FILE" || die "merge after removal failed"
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
source = root / path
link = Path(output).with_name("transit")
if owned or link.exists():
    if any((root / d["path"]).resolve() == source.resolve() for d in datasets.values()):
        sys.exit("Another transit dataset uses the region file")
    if owned and source.is_file():
        link.unlink(missing_ok=True)
        link.hardlink_to(source)
if "osm" not in cfg:
    sys.exit("Missing osm in config.yml")
if owned or cfg["osm"] != f"input/{merged}":
    cfg["osm"] = f"input/{merged}"
    shutil.copy(config, output)
    Path(output).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

if [ -f "$tmpdir/config.new" ]; then
    ln "$CONFIG" "$tmpdir/config.bak"
    mv "$tmpdir/config.new" "$CONFIG"
fi
[ ! -f "$INPUT_DIR/$MERGED_OSM" ] || ln "$INPUT_DIR/$MERGED_OSM" "$tmpdir/map.bak"
mv "$tmpdir/$MERGED_OSM" "$INPUT_DIR/$MERGED_OSM"
rebuilding=1
reimport_motis || die "MOTIS reimport failed"
reimport_nominatim || die "Nominatim reimport failed"
wait_nominatim_ready || die "Nominatim import did not complete after removal"
# Keep original sources in place until both imports have succeeded.
if [ "$tmpdir/transit" -ef "$gtfs" ]; then
    removing_transit=1
    rm "$gtfs"
fi
rm -f "$REGION_FILE"
committed=1
log "region '$SLUG' removed and the geocoder is live again."
