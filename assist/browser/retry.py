"""Bounded host-only navigation failure memory, retained across browser generations."""
from __future__ import annotations

import json
import math
import os
import re
import time

from assist.browser.authority import _write

MAX_SITES = 32
COOLDOWN = 300


def _host(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9.-]{1,253}", value) is not None


class NavigationRetries:
    """Use exact IDNA hostnames across ports/paths, not guessed registrable domains.

    Calls run under the existing host thread gate. One initial navigation and
    one failed retry are allowed; successful navigation clears an open failure
    episode, never an active cooldown. A failed redirect chain charges its
    initiating hostname and observed failed final hostname once each. Human
    navigation is not recorded here. Overflow pauses untracked destinations
    rather than forgetting a failure or evicting an active episode.
    """
    def __init__(self, path):
        self.path = path
        try:
            with open(path, encoding="utf-8") as stream:
                raw = stream.read(16385)
            if len(raw) > 16384:
                raise ValueError("browser retry state exceeds limit")
            state = json.loads(raw)
        except FileNotFoundError:
            state = {"sites": {}, "overflow_until": 0}
        if (not isinstance(state, dict) or set(state) != {"sites", "overflow_until"}
                or type(state["overflow_until"]) not in {int, float}
                or not math.isfinite(state["overflow_until"]) or state["overflow_until"] < 0):
            raise ValueError("invalid browser retry state")
        self.sites = state["sites"]
        self.overflow_until = state["overflow_until"]
        if not isinstance(self.sites, dict) or len(self.sites) > MAX_SITES:
            raise ValueError("invalid browser retry state")
        for host, row in self.sites.items():
            if (not _host(host) or not isinstance(row, dict)
                    or set(row) != {"failures", "until", "expires"}
                    or type(row["failures"]) is not int or not 1 <= row["failures"] <= 2
                    or any(type(row[key]) not in {int, float} or not math.isfinite(row[key])
                           or row[key] < 0 for key in ("until", "expires"))):
                raise ValueError("invalid browser retry entry")
        now = time.time()
        self.sites = {host: row for host, row in self.sites.items() if row["expires"] > now}

    def blocked(self):
        now = time.time()
        return {host: row["until"] for host, row in self.sites.items() if row["until"] > now}

    def feedback(self, host):
        until = self.blocked().get(host)
        capacity = False
        if host not in self.sites:
            capacity_until = (min(row["expires"] for row in self.sites.values())
                              if len(self.sites) >= MAX_SITES else 0)
            until = max(self.overflow_until, capacity_until, until or 0)
            if until <= time.time():
                until = None
            else:
                capacity = True
        if until is None:
            return None
        return {"error": "browser_retry_memory_full" if capacity else "site_navigation_cooldown",
                "host": host,
                "reason": ("Bounded retry memory is full; untracked destinations must wait."
                           if capacity else "Further navigation is paused after repeated failure or server Retry-After."),
                "retry_at": until, "retry_after_seconds": math.ceil(until - time.time()),
                "options": ["Wait until retry_at before a new attempt", "Try another source",
                            "Ask the user or offer live browser control for a challenge"]}

    def record(self, outcomes):
        if not isinstance(outcomes, list) or len(outcomes) > 12:
            raise ValueError("invalid browser navigation results")
        now = time.time()
        # One command may report both HTTP headers and a later body failure.
        # Collapse those observations before spending one failed attempt per host.
        combined = {}
        for result in outcomes:
            hosts = result.get("hosts")
            failed, delay = result.get("failed"), result.get("retry_after", 0)
            if (not isinstance(hosts, list) or not 1 <= len(hosts) <= 2
                    or not all(_host(host) for host in hosts) or type(failed) is not bool
                    or type(delay) not in {int, float} or not math.isfinite(delay)
                    or delay < 0):
                raise ValueError("invalid browser navigation outcome")
            for host in dict.fromkeys(hosts):
                previous = combined.get(host, (False, 0))
                combined[host] = (previous[0] or failed, max(previous[1], delay))
        for host, (failed, delay) in combined.items():
            row = self.sites.get(host)
            if row and row["until"] > now:
                continue
            if not failed:
                self.sites.pop(host, None)
                continue
            if row is None and len(self.sites) >= MAX_SITES:
                self.overflow_until = max(self.overflow_until, now + max(COOLDOWN, delay))
                continue
            failures = min(2, (row or {}).get("failures", 0) + 1)
            until = now + max(delay, COOLDOWN if failures == 2 else 0)
            self.sites[host] = {"failures": failures, "until": until if until > now else 0,
                                "expires": max(until, now + COOLDOWN)}
        if outcomes:
            _write(self.path, {"sites": self.sites, "overflow_until": self.overflow_until})
