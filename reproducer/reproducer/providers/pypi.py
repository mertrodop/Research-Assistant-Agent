"""PyPI release dates (our host code, network): the upload time of one released version.

Used to date-match resolution: the freeze date is the upload date of the repo's newest exact
pin (domain/env_rules.freeze_date). Read-only GET of the public JSON API, generic client name,
nothing about the user or the project in the request. Results are cached per process; a
failure returns None (the caller falls back to the commit date and records why)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache

PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"
USER_AGENT = "reproducer-env-resolver/1"


def release_url(name: str, version: str) -> str:
    return PYPI_JSON.format(name=urllib.parse.quote(name), version=urllib.parse.quote(version))


def first_upload(payload: dict) -> str | None:
    """The earliest file upload time of a release JSON (the release date), UTC ISO 8601."""
    times = []
    for f in payload.get("urls") or ():
        raw = f.get("upload_time_iso_8601") or f.get("upload_time")
        if not raw:
            continue
        try:
            when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        times.append(when.astimezone(timezone.utc))
    return min(times).strftime("%Y-%m-%dT%H:%M:%SZ") if times else None


@lru_cache(maxsize=512)
def release_upload_time(name: str, version: str, timeout_s: float = 10.0) -> str | None:
    """Upload time (UTC) of name==version on PyPI; None when PyPI cannot say."""
    req = urllib.request.Request(release_url(name, version), headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:  # noqa: S310 (fixed https host)
            payload = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None
    return first_upload(payload) if isinstance(payload, dict) else None
