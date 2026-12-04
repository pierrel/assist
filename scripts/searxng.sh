#!/usr/bin/env bash
# Manage the self-hosted SearXNG metasearch container for assist.
#
# Runs the official searxng/searxng image on host loopback and the private
# default Docker bridge gateway, without a LAN/public bind, with assist's settings
# mounted.  `--restart unless-stopped` keeps it alive across reboots (as long
# as the docker daemon is enabled).  assist's search_internet talks to it via
# ASSIST_SEARCH_URL — there is NO fallback, so if this is down search fails
# loudly rather than silently degrading.
#
# Usage: scripts/searxng.sh {up|down|logs|status}
set -euo pipefail

NAME="assist-searxng"
# Image is pinnable for reproducible deploys (manifesto: "freeze a version
# that works"): set SEARXNG_IMAGE to a tag or digest.  The default below is
# NOT pinned (`:latest`) — set SEARXNG_IMAGE in .deploy.env to freeze it.
IMAGE="${SEARXNG_IMAGE:-searxng/searxng:latest}"
PORT="${SEARXNG_PORT:-8890}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF_SRC="$REPO_DIR/dockerfiles/searxng/settings.yml"
# Gitignored per-host runtime dir holds the generated secret + rendered config.
RUNTIME_DIR="${SEARXNG_RUNTIME_DIR:-$REPO_DIR/.searxng}"
SECRET_FILE="$RUNTIME_DIR/secret"

up() {
  # The egress proxy reaches the host gateway, not host loopback. Discover the
  # existing bridge before removing a running service; never widen the bind.
  local gateway
  if ! gateway=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}') ||
      [[ ! "$gateway" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] ||
      [[ "$gateway" == 0.* || "$gateway" == 127.* ]]; then
    echo "ERROR: Docker bridge IPv4 gateway unavailable; keeping existing SearXNG container." >&2
    exit 1
  fi
  mkdir -p "$RUNTIME_DIR"
  if [ ! -s "$SECRET_FILE" ]; then
    openssl rand -hex 32 > "$SECRET_FILE"
    chmod 600 "$SECRET_FILE"
  fi
  # Render a runtime settings.yml with the per-host secret injected; the
  # committed config keeps only the placeholder, so no secret lands in git.
  # Anchor on the whole secret_key line so only the value is replaced, never
  # an incidental "ultrasecretkey" elsewhere in the file.
  sed "s|secret_key: \"ultrasecretkey\"|secret_key: \"$(cat "$SECRET_FILE")\"|" \
    "$CONF_SRC" > "$RUNTIME_DIR/settings.yml"
  # Fail loud rather than run with the public placeholder secret: if the
  # placeholder is still present, the committed config drifted (the secret_key
  # line changed) and the sed silently no-op'd.  ($(cat) already strips the
  # secret file's trailing newline, so the value can't split the YAML line.)
  if grep -q "ultrasecretkey" "$RUNTIME_DIR/settings.yml"; then
    echo "ERROR: secret placeholder not substituted — refusing to start SearXNG with the public placeholder secret." >&2
    exit 1
  fi
  # The rendered file contains the secret — keep it owner-only regardless of umask.
  chmod 600 "$RUNTIME_DIR/settings.yml"
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --name "$NAME" --restart unless-stopped \
    -p "127.0.0.1:${PORT}:8080" \
    -p "${gateway}:${PORT}:8080" \
    -v "$RUNTIME_DIR/settings.yml:/etc/searxng/settings.yml:ro" \
    "$IMAGE" >/dev/null
  echo "SearXNG up on http://127.0.0.1:${PORT} (set ASSIST_SEARCH_URL to this)"
}

down() { docker rm -f "$NAME" >/dev/null 2>&1 || true; echo "SearXNG removed"; }
logs() { docker logs -f "$NAME"; }
status() { docker ps --filter "name=$NAME" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'; }

case "${1:-up}" in
  up) up ;;
  down) down ;;
  logs) logs ;;
  status) status ;;
  *) echo "usage: $0 {up|down|logs|status}" >&2; exit 1 ;;
esac
