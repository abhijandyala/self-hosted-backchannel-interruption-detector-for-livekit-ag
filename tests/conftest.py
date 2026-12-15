"""All tests are hermetic, including accidental SDK inference calls."""

from __future__ import annotations

import os
import shutil
import socket
from collections.abc import Iterator

import aiohttp
import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.startswith("LIVEKIT_") or name.endswith("API_KEY"):
            monkeypatch.delenv(name, raising=False)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access is forbidden in unit tests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(aiohttp.ClientSession, "_request", forbidden)
    monkeypatch.setattr(aiohttp.ClientSession, "ws_connect", forbidden)


@pytest.fixture(scope="session", autouse=True)
def generated_fixtures() -> Iterator[None]:
    """Rebuild disposable legacy fixtures; only source WAVs are versioned."""
    from backchannel_eval.dataset import DATA, build

    build(DATA)
    try:
        yield
    finally:
        shutil.rmtree(DATA / "clips", ignore_errors=True)
