"""Shared fixtures for the whole test suite."""

from __future__ import annotations

import os

import pytest

# Backend / tool configuration read from the shell (e.g. env.local.sh): it must not leak into
# tests, which set what they need explicitly (monkeypatch.setenv or an env mapping).
_CLEARED_PREFIXES = ("REPRODUCER_", "OLLAMA_", "OPENROUTER_")


@pytest.fixture(autouse=True)
def _no_pypi_in_unit_tests(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """plan_env reads exact pins' PyPI upload dates: unit tests never reach PyPI (the freeze
    date falls back to the commit date); network tests use the real fetcher."""
    if request.node.get_closest_marker("network") is not None:
        return
    from reproducer.graph.nodes import env as env_mod

    monkeypatch.setattr(env_mod, "RELEASE_DATE", lambda name, version: None)


@pytest.fixture(autouse=True)
def _clean_backend_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear REPRODUCER_*, OLLAMA_* and OPENROUTER_* for every test. llm_live tests are exempt:
    they run against the configured real backend (model spec, API key) on purpose."""
    if request.node.get_closest_marker("llm_live") is not None:
        return
    for var in [v for v in os.environ if v.startswith(_CLEARED_PREFIXES)]:
        monkeypatch.delenv(var)
