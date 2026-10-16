# -*- coding: utf-8 -*-
"""
browser_channel.py — the framework's lookup channel (first brick: Trusted Clock).

This is the "dedicated browser" from the original design: the framework itself
connects to the network to fetch trustworthy data (time now; later fetch/search
for KNOWLEDGE verify) — the model never goes anywhere on its own, it only
receives results via context.

Done:
    sync_time / TrustedClock — sync time from "official websites" via the HTTP
    Date header (no API key needed, probed 2026-09-26), local-time fallback,
    monotonic guard: if the machine clock is moved BACK, we keep ticking from
    the saved anchor (clock_state.json) — matching the project's trusted clock
    design.

Coming (pending Browser Channel design approval):
    fetch(url) / search(query) — for data analysis + M5 verify.
"""
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # app root (module lives in core/)
STATE_FILE = os.path.join(ROOT, "data", "clock_state.json")

# the "official websites" — tried in order, the first host to answer wins
TIME_HOSTS = ["https://www.google.com", "https://www.cloudflare.com",
              "https://www.microsoft.com"]
SYNC_TIMEOUT = 5          # seconds per attempt


def web_time():
    """Web time via the HTTP Date header. Returns epoch seconds (float) or None."""
    for host in TIME_HOSTS:
        try:
            req = urllib.request.Request(host, method="HEAD")
            with urllib.request.urlopen(req, timeout=SYNC_TIMEOUT) as r:
                date_hdr = r.headers.get("Date")
                if date_hdr:
                    return parsedate_to_datetime(date_hdr).timestamp()
        except Exception:
            continue
    return None


class TrustedClock:
    """
    Trusted clock: web sync at startup → tick using time.monotonic().
    Displayed source: "web" (synced) or "local" (offline / machine clock moved back).
    """

    def __init__(self):
        self.source = "local"
        self.epoch = time.time()          # fallback: local machine time
        self._mono = time.monotonic()
        self._load_guard()                # anti-rollback guard first, web sync after
        web = web_time()
        if web is not None:
            self.epoch = web
            self.source = "web"
            self._mono = time.monotonic()
        self.save()

    def _load_guard(self):
        """Machine clock is in the past relative to the saved anchor → start from the old anchor."""
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                last = json.load(f)["last_epoch"]
            if time.time() < last:
                self.epoch = last
                self._mono = time.monotonic()
        except (OSError, ValueError, KeyError):
            pass

    def save(self):
        try:
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump({"last_epoch": self.now()}, f)
        except OSError:
            pass

    def now(self):
        """Current trusted time (epoch seconds, float) — never runs backwards."""
        return self.epoch + (time.monotonic() - self._mono)

    def resync(self):
        """Try to re-fetch web time (called periodically). Returns the current source."""
        web = web_time()
        if web is not None:
            self.epoch = web
            self.source = "web"
            self._mono = time.monotonic()
        self.save()
        return self.source

    def info(self):
        """Payload for /api/time."""
        return {"epoch_ms": int(self.now() * 1000), "source": self.source}

    def short_time(self):
        """Current HH:MM — used as the [HH:MM] prefix for each user message."""
        return datetime.fromtimestamp(self.now()).strftime("%H:%M")

    def temporal_line(self):
        """Accurate time line for the temporal block of the system prompt."""
        now = self.now()
        local = datetime.fromtimestamp(now)
        utc = datetime.fromtimestamp(now, tz=timezone.utc).replace(tzinfo=None)
        off = local - utc
        sign = "+" if off.total_seconds() >= 0 else "-"
        total_min = int(abs(off).total_seconds()) // 60
        return ("Current time: %s (UTC%s%02d:%02d). This is the AUTHORITATIVE time, "
                "refreshed every turn — any time mentioned earlier in this conversation "
                "is outdated; always answer time questions from THIS line."
                % (local.strftime("%H:%M"), sign, total_min // 60, total_min % 60))
